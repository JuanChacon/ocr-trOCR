import asyncio
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import Response
import tempfile
import shutil
import os
import time
import requests
import numpy as np

from image_enhance import enhance_image
from table_detect import detect_table_structure
from paddleocr import PaddleOCR
from fastapi.responses import JSONResponse
from detect_and_group_table import detect_group_table_structure, group_text_by_column
from ocr_manager import OCRManager
from detect_table_rows_enhanced import retrieve_table_rows

from table_splitter import segment_table, segment_columns
from endpoint_table_advanced import ocr_table_advanced_endpoint as table_advanced_handler
from endpoint_gfpgan import gfpgan_enhance_endpoint
from endpoint_ocr_enhanced import ocr_enhanced_endpoint, REALESRGAN_AVAILABLE, init_realesrgan

# Importaciones opcionales para el endpoint de tabla

ocr = OCRManager()
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    print("⚠️ OpenCV no disponible - endpoint table-ocr deshabilitado")
    CV2_AVAILABLE = False

# Configuración de Phi-3 y Llama via Ollama
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://ollama:11434")
PHI3_AVAILABLE = False
LLAMA_AVAILABLE = False

# Verificar disponibilidad de GFPGAN
GFPGAN_AVAILABLE = False
try:
    from gfpgan_enhancer import init_gfpgan, GFPGAN_AVAILABLE as GFPGAN_LOADED
    GFPGAN_AVAILABLE = GFPGAN_LOADED
    if GFPGAN_AVAILABLE:
        print("✅ GFPGAN disponible y cargado")
    else:
        print("⚠️ GFPGAN instalado pero no pudo cargar modelos")
except ImportError:
    print("⚠️ GFPGAN no instalado - endpoint image-enhance deshabilitado")

# Verificar disponibilidad de Ollama al iniciar
print(f"🔍 Verificando Ollama en {OLLAMA_HOST}...")
try:
    response = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=5)
    if response.status_code == 200:
        models = response.json().get("models", [])
        PHI3_AVAILABLE = any("phi3" in m.get("name", "").lower() for m in models)
        LLAMA_AVAILABLE = any("llama" in m.get("name", "").lower() for m in models)
        print(f"✅ Ollama disponible - Phi-3: {'SÍ' if PHI3_AVAILABLE else 'NO'} | Llama: {'SÍ' if LLAMA_AVAILABLE else 'NO'}")
        if models:
            print(f"📦 Modelos disponibles: {[m['name'] for m in models]}")
    else:
        print(f"⚠️ Ollama responde pero sin modelos: {response.status_code}")
except Exception as e:
    print(f"⚠️ Ollama no disponible: {e}")

def refine_text_with_phi3(text: str):
    """Refinar texto usando Phi-3 via Ollama"""
    if not PHI3_AVAILABLE:
        print("⚠️ Phi-3 no disponible en Ollama, devolviendo texto original")
        return text
    
    try:
        prompt = f"""Eres un asistente que corrige errores de OCR. 
Devuelve SOLO el texto corregido, sin explicaciones.

Texto OCR: {text}

Texto corregido:"""

        response = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": "phi3",
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": 512
                }
            },
            timeout=120  # Aumentado a 120 segundos para CPU
        )
        
        if response.status_code == 200:
            result = response.json()
            refined = result.get("response", "").strip()
            
            # Validar que la respuesta tiene sentido
            if not refined or len(refined) < len(text) * 0.3:
                print("⚠️ Respuesta de Phi-3 muy corta, usando texto original")
                return text
            
            print(f"✅ Texto refinado con Phi-3 ({len(text)} → {len(refined)} chars)")
            return refined
        else:
            print(f"❌ Error en Ollama: {response.status_code}")
            return text
            
    except requests.exceptions.Timeout:
        print(f"⏰ Timeout refinando con Phi-3 (>120s) - usando texto original")
        return text
    except Exception as e:
        print(f"❌ Error refinando con Phi-3: {e}")
        return text

def refine_text_with_llama(text: str, context: str = "tabla"):
    """Refinar texto usando Llama via Ollama - especializado para tablas"""
    if not LLAMA_AVAILABLE:
        print("⚠️ Llama no disponible en Ollama, devolviendo texto original")
        return text
    
    try:
        prompt = f"""Eres un asistente experto en corrección de texto OCR de tablas.
Corrige errores de OCR, mejora el formato y estructura el texto de forma clara.
Devuelve SOLO el texto corregido y formateado, sin explicaciones adicionales.

Contexto: Texto extraído de una {context}

Texto OCR: {text}

Texto corregido:"""

        response = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": "llama3",
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.2,
                    "num_predict": 1024
                }
            },
            timeout=180  # Timeout de 180 segundos para Llama
        )
        
        if response.status_code == 200:
            result = response.json()
            refined = result.get("response", "").strip()
            
            # Validar que la respuesta tiene sentido
            if not refined or len(refined) < len(text) * 0.2:
                print("⚠️ Respuesta de Llama muy corta, usando texto original")
                return text
            
            print(f"✅ Texto refinado con Llama ({len(text)} → {len(refined)} chars)")
            return refined
        else:
            print(f"❌ Error en Ollama: {response.status_code}")
            return text
            
    except requests.exceptions.Timeout:
        print(f"⏰ Timeout refinando con Llama (>180s) - usando texto original")
        return text
    except Exception as e:
        print(f"❌ Error refinando con Llama: {e}")
        return text

# Crear pipeline OCR híbrido
def ocr_hybrid(image_path: str, use_refinement: bool = True):
    """Pipeline OCR híbrido con refinamiento opcional usando Phi-3"""
    results = {
        "paddle_result": None,
        "trocr_result": None,
        "best_text": "",
        "refined_text": "",
        "confidence": 0.0
    }
    
    # Intentar PaddleOCR
    if PADDLE_AVAILABLE:
        try:
            paddle_result = extract_text_paddle(image_path)
            results["paddle_result"] = paddle_result
            if paddle_result.get("success"):
                results["best_text"] = paddle_result["text"]
                results["confidence"] = paddle_result.get("confidence", 0.0)
        except Exception as e:
            print(f"⚠️ Error PaddleOCR: {e}")
    
    # Intentar TrOCR si PaddleOCR falló o tiene baja confianza
    if TROCR_AVAILABLE and (not results["best_text"] or results["confidence"] < 0.7):
        try:
            print("🔄 Intentando TrOCR como respaldo...")
            trocr_result = extract_text_trocr(image_path)
            results["trocr_result"] = trocr_result
            
            # TrOCR devuelve {"text": ..., "confidence": ...} sin campo "success"
            if trocr_result.get("text") and len(trocr_result["text"]) > len(results["best_text"]):
                results["best_text"] = trocr_result["text"]
                results["confidence"] = max(results["confidence"], trocr_result.get("confidence", 0.8))
                print(f"✅ TrOCR extrajo: {len(trocr_result['text'])} caracteres")
        except Exception as e:
            print(f"⚠️ Error TrOCR: {e}")
    
    # Refinar con Phi-3 si está disponible
    print(f"🔍 Debug: use_refinement={use_refinement}, best_text_len={len(results['best_text'])}, PHI3_AVAILABLE={PHI3_AVAILABLE}")
    if use_refinement and results["best_text"]:
        print('🔄 Refinando texto con Phi-3...')
        results["refined_text"] = refine_text_with_phi3(results["best_text"])
    else:
        results["refined_text"] = results["best_text"]
    
    return results

# Importaciones opcionales para mayor robustez
try:
    from ocr_paddle import extract_text_paddle
    PADDLE_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  PaddleOCR no disponible: {e}")
    PADDLE_AVAILABLE = False

try:
    from ocr_paddle_multi import extract_text_hybrid
    PADDLE_MULTI_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  PaddleOCR Multi no disponible: {e}")
    PADDLE_MULTI_AVAILABLE = False

try:
    from ocr_trocr import extract_text_trocr
    TROCR_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  TrOCR no disponible: {e}")
    TROCR_AVAILABLE = False

try:
    from process import preprocess_image
    PREPROCESSING_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  Preprocesamiento no disponible: {e}")
    PREPROCESSING_AVAILABLE = False

# Thread pool para operaciones de OCR
executor = ThreadPoolExecutor(max_workers=2)

app = FastAPI(title="OCR Hybrid API", version="1.0")

def process_with_timeout(func, *args, timeout=60):
    """Ejecuta función con timeout"""
    import signal
    
    def timeout_handler(signum, frame):
        raise TimeoutError(f"Función {func.__name__} excedió {timeout} segundos")
    
    # Solo funciona en sistemas Unix
    if hasattr(signal, 'SIGALRM'):
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(timeout)
        try:
            result = func(*args)
            signal.alarm(0)  # Cancelar timeout
            return result
        except Exception as e:
            signal.alarm(0)
            raise e
    else:
        # Fallback sin timeout en Windows
        return func(*args)

@app.get("/")
async def root():
    return {"message": "OCR Hybrid API is running"}


# Agregar el endpoint table-advanced directamente
@app.post("/ocr/table-advanced")
async def ocr_table_advanced(
    file: UploadFile = File(...),
    auto_enhance: bool = True,
    apply_zoom: int = 2,
    use_phi3: bool = False,  # Desactivado por defecto (muy lento)
    min_cell_area: int = 400
):
    """
    Endpoint avanzado para OCR de tablas con análisis automático de calidad,
    mejora de imagen, detección por coordenadas y refinamiento con Phi-3.
    
    NOTA: use_phi3=False por defecto ya que es muy lento (puede tardar minutos).
    Actívalo solo si necesitas corrección de errores OCR con IA.
    """
    return await table_advanced_handler(
        file=file,
        auto_enhance=auto_enhance,
        apply_zoom=apply_zoom,
        use_phi3=use_phi3,
        min_cell_area=min_cell_area,
        OLLAMA_HOST=OLLAMA_HOST,
        PHI3_AVAILABLE=PHI3_AVAILABLE,
        PADDLE_AVAILABLE=PADDLE_AVAILABLE
    )


@app.post("/image/enhance")
async def image_enhance(
    file: UploadFile = File(...),
    upscale: int = 2,
    use_gfpgan: bool = True,
    weight: float = 0.5,
    denoise: bool = True,
    sharpen: bool = True
):
    """
    Endpoint para mejorar la calidad de imágenes usando GFPGAN o técnicas tradicionales.
    
    Args:
        file: Archivo de imagen a mejorar
        upscale: Factor de upscaling (1-4)
        use_gfpgan: Usar GFPGAN si está disponible (default: True)
        weight: Peso de mezcla con imagen original 0.0-1.0 (default: 0.5)
        denoise: Aplicar denoising (default: True)
        sharpen: Aplicar sharpening (default: True)
    
    Returns:
        Imagen mejorada en formato PNG
    """
    return await gfpgan_enhance_endpoint(
        file=file,
        upscale=upscale,
        use_gfpgan=use_gfpgan,
        weight=weight,
        denoise=denoise,
        sharpen=sharpen,
        gfpgan_available=GFPGAN_AVAILABLE
    )


@app.post("/ocr/table-segment")
async def ocr_table_segment(file: UploadFile = File(...)):
    """
    Extrae texto tabular usando segmentación por coordenadas:
    1️⃣ Mejora la imagen
    2️⃣ Detecta filas (por proyección horizontal)
    3️⃣ Divide cada fila en columnas (Percepciones / Deducciones)
    4️⃣ Extrae texto de cada bloque con OCR híbrido
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")

    tmp_path = f"/tmp/{file.filename}"
    with open(tmp_path, "wb") as f:
        f.write(await file.read())

    # 1️⃣ Mejora la imagen
    enhanced_path = enhance_image(tmp_path)

    # 2️⃣ Detectar filas por coordenadas
    rows = segment_table(enhanced_path)
    if not rows:
        os.remove(tmp_path)
        raise HTTPException(status_code=422, detail="No se detectaron filas en la imagen")

    results = []

    # 3️⃣ Procesar fila por fila
    for row in rows:
        row_img = cv2.imread(row["path"], cv2.IMREAD_GRAYSCALE)

        # 4️⃣ Segmentar en columnas
        cols = segment_columns(row["path"], TOTAL_COLUMNAS)
        percepciones_text = []
        deducciones_text = []

        for i, (x1, x2) in enumerate(cols):
            sub_img = row_img[:, x1:x2]
            sub_path = f"/tmp/row{row['index']}_col{i}.png"
            cv2.imwrite(sub_path, sub_img)

            # OCR híbrido
            text = ocr.ocr_hybrid(sub_path).strip()

            if i < NUM_PERCEPCIONES:
                percepciones_text.append(text)
            else:
                deducciones_text.append(text)

            os.remove(sub_path)

        results.append({
            "fila": row["index"],
            "coords": row["coords"],
            "percepciones": percepciones_text,
            "deducciones": deducciones_text
        })

        os.remove(row["path"])

    os.remove(tmp_path)
    os.remove(enhanced_path)

    return {"total_filas": len(results), "tabla": results}



@app.post("/tr-ocr")
async def ocr_endpoint(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")

    tmp_path = f"/tmp/{file.filename}"
    with open(tmp_path, "wb") as f:
        f.write(await file.read())

    text = ocr.ocr_hybrid(tmp_path)
    os.remove(tmp_path)

    return {"text": text}


@app.post("/trocr-enhanced")
async def trocr_enhanced_endpoint(
    file: UploadFile = File(...),
    use_line_detection: bool = True,
    aggressive_preprocess: bool = False
):
    """
    TrOCR MEJORADO con detección automática de líneas y preprocesamiento avanzado.
    
    Soluciona el problema de TrOCR original que solo lee ~64 caracteres.
    
    Características:
    - ✅ Corrección de inclinación automática
    - ✅ Upscaling 2x para mejor calidad
    - ✅ Normalización de iluminación (Top-Hat)
    - ✅ CLAHE para mejorar contraste
    - ✅ Denoising bilateral (preserva bordes)
    - ✅ Sharpening con Unsharp Masking
    - ✅ Binarización Sauvola (mejor que Otsu)
    - ✅ Morfología para limpieza
    - ✅ Detección de líneas automática
    - ✅ Procesamiento línea por línea
    - ✅ max_length=512 tokens por línea
    - ✅ num_beams=5 para mejor calidad
    - ✅ Filtrado de texto basura
    
    Args:
        file: Imagen a procesar
        use_line_detection: True para modo avanzado (recomendado), False para modo simple
        aggressive_preprocess: True para imágenes muy degradadas (aplica inversión, más CLAHE)
    
    Returns:
        JSON con texto completo, confianza, líneas procesadas
        
    Ejemplo:
        # Modo normal
        curl -X POST "http://localhost:8005/trocr-enhanced" -F "file=@imagen.jpg"
        
        # Modo agresivo para imágenes degradadas
        curl -X POST "http://localhost:8005/trocr-enhanced" \
             -F "file=@imagen.jpg" \
             -F "aggressive_preprocess=true"
    """
    start_time = time.time()
    
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")

    tmp_path = f"/tmp/{file.filename}"
    with open(tmp_path, "wb") as f:
        f.write(await file.read())

    try:
        from ocr_trocr_enhanced import extract_text_trocr_enhanced
        
        print(f"📥 TrOCR mejorado: {file.filename} (líneas: {use_line_detection}, agresivo: {aggressive_preprocess})")
        
        result = extract_text_trocr_enhanced(
            tmp_path, 
            use_line_detection=use_line_detection,
            aggressive_preprocess=aggressive_preprocess
        )
        
        processing_time = time.time() - start_time
        result["processing_time"] = round(processing_time, 2)
        result["filename"] = file.filename
        result["preprocessing_mode"] = "aggressive" if aggressive_preprocess else "normal"
        
        return result
        
    except Exception as e:
        print(f"❌ Error en TrOCR mejorado: {e}")
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")
    
    finally:
        try:
            os.remove(tmp_path)
        except:
            pass


@app.post("/ocr-comparison")
async def ocr_comparison_endpoint(file: UploadFile = File(...)):
    """
    Compara TrOCR vs TrOCR Mejorado vs EasyOCR vs PaddleOCR
    
    Retorna:
    - Texto extraído por cada motor
    - Confianza de cada resultado
    - Tiempo de procesamiento
    - Longitud del texto
    
    Útil para decidir qué motor usar según el caso.
    """
    start_time = time.time()
    
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")

    tmp_path = f"/tmp/{file.filename}"
    with open(tmp_path, "wb") as f:
        f.write(await file.read())

    results = {
        "filename": file.filename,
        "trocr_original": None,
        "trocr_enhanced": None,
        "easyocr": None,
        "paddle": None,
        "comparison": {}
    }

    try:
        # 1️⃣ Probar TrOCR ORIGINAL
        if TROCR_AVAILABLE:
            print("🔄 Probando TrOCR ORIGINAL...")
            trocr_start = time.time()
            try:
                trocr_result = extract_text_trocr(tmp_path)
                trocr_time = time.time() - trocr_start
                
                results["trocr_original"] = {
                    "text": trocr_result.get("text", ""),
                    "confidence": trocr_result.get("confidence", 0.0),
                    "time_seconds": round(trocr_time, 2),
                    "text_length": len(trocr_result.get("text", "")),
                    "success": trocr_result.get("success", False),
                    "mode": "original (max_length=64)"
                }
                print(f"✅ TrOCR Original: {len(trocr_result.get('text', ''))} chars en {trocr_time:.2f}s")
            except Exception as e:
                print(f"❌ TrOCR Original falló: {e}")
                results["trocr_original"] = {"error": str(e)}
        else:
            results["trocr_original"] = {"error": "TrOCR no disponible"}

        # 2️⃣ Probar TrOCR MEJORADO
        print("🔄 Probando TrOCR MEJORADO (detección de líneas)...")
        trocr_enh_start = time.time()
        try:
            from ocr_trocr_enhanced import extract_text_trocr_enhanced
            trocr_enh_result = extract_text_trocr_enhanced(tmp_path, use_line_detection=True)
            trocr_enh_time = time.time() - trocr_enh_start
            
            results["trocr_enhanced"] = {
                "text": trocr_enh_result.get("text", ""),
                "confidence": trocr_enh_result.get("confidence", 0.0),
                "time_seconds": round(trocr_enh_time, 2),
                "text_length": len(trocr_enh_result.get("text", "")),
                "lines_processed": trocr_enh_result.get("lines_processed", 0),
                "total_lines_detected": trocr_enh_result.get("total_lines_detected", 0),
                "success": trocr_enh_result.get("success", False),
                "mode": trocr_enh_result.get("mode", "unknown")
            }
            print(f"✅ TrOCR Mejorado: {len(trocr_enh_result.get('text', ''))} chars en {trocr_enh_time:.2f}s")
        except Exception as e:
            print(f"❌ TrOCR Mejorado falló: {e}")
            results["trocr_enhanced"] = {"error": str(e)}

        # 3️⃣ Probar EasyOCR
        if PADDLE_MULTI_AVAILABLE:
            print("🔄 Probando EasyOCR...")
            easyocr_start = time.time()
            try:
                from ocr_paddle_multi import extract_text_easyocr
                easyocr_result = extract_text_easyocr(tmp_path)
                easyocr_time = time.time() - easyocr_start
                
                if easyocr_result:
                    results["easyocr"] = {
                        "text": easyocr_result.get("text", ""),
                        "confidence": easyocr_result.get("confidence", 0.0),
                        "time_seconds": round(easyocr_time, 2),
                        "text_length": len(easyocr_result.get("text", "")),
                        "lines_detected": easyocr_result.get("lines_count", 0),
                        "success": True
                    }
                    print(f"✅ EasyOCR: {len(easyocr_result.get('text', ''))} chars en {easyocr_time:.2f}s")
                else:
                    results["easyocr"] = {"error": "No se pudo extraer texto"}
            except Exception as e:
                print(f"❌ EasyOCR falló: {e}")
                results["easyocr"] = {"error": str(e)}
        else:
            results["easyocr"] = {"error": "EasyOCR no disponible"}

        # 4️⃣ Probar PaddleOCR como referencia
        if PADDLE_AVAILABLE:
            print("🔄 Probando PaddleOCR (referencia)...")
            paddle_start = time.time()
            try:
                paddle_result = extract_text_paddle(tmp_path)
                paddle_time = time.time() - paddle_start
                
                results["paddle"] = {
                    "text": paddle_result.get("text", ""),
                    "confidence": paddle_result.get("confidence", 0.0),
                    "time_seconds": round(paddle_time, 2),
                    "text_length": len(paddle_result.get("text", "")),
                    "success": paddle_result.get("success", False)
                }
                print(f"✅ PaddleOCR: {len(paddle_result.get('text', ''))} chars en {paddle_time:.2f}s")
            except Exception as e:
                print(f"❌ PaddleOCR falló: {e}")
                results["paddle"] = {"error": str(e)}
        else:
            results["paddle"] = {"error": "PaddleOCR no disponible"}

        # 5️⃣ Comparación
        total_time = time.time() - start_time
        
        # Determinar el mejor resultado
        valid_results = []
        if results["trocr_original"] and "text" in results["trocr_original"] and results["trocr_original"]["text"]:
            valid_results.append(("TrOCR Original", results["trocr_original"]))
        if results["trocr_enhanced"] and "text" in results["trocr_enhanced"] and results["trocr_enhanced"]["text"]:
            valid_results.append(("TrOCR Mejorado", results["trocr_enhanced"]))
        if results["easyocr"] and "text" in results["easyocr"] and results["easyocr"]["text"]:
            valid_results.append(("EasyOCR", results["easyocr"]))
        if results["paddle"] and "text" in results["paddle"] and results["paddle"]["text"]:
            valid_results.append(("PaddleOCR", results["paddle"]))

        if valid_results:
            # Ordenar por confianza
            valid_results.sort(key=lambda x: x[1]["confidence"], reverse=True)
            best_engine = valid_results[0][0]
            
            results["comparison"] = {
                "best_engine": best_engine,
                "best_confidence": valid_results[0][1]["confidence"],
                "best_text_length": valid_results[0][1]["text_length"],
                "total_processing_time": round(total_time, 2),
                "engines_tested": len(valid_results),
                "recommendation": get_engine_recommendation(valid_results)
            }
        else:
            results["comparison"] = {
                "error": "Ningún motor pudo extraer texto",
                "total_processing_time": round(total_time, 2)
            }

        return results

    except Exception as e:
        print(f"❌ Error general en comparación: {e}")
        raise HTTPException(status_code=500, detail=f"Error comparando motores: {str(e)}")
    
    finally:
        try:
            os.remove(tmp_path)
        except:
            pass


def get_engine_recommendation(valid_results: list) -> dict:
    """Genera recomendación basada en resultados"""
    if len(valid_results) == 0:
        return {"message": "No hay resultados para comparar"}
    
    # Analizar resultados
    trocr_orig_data = next((r for name, r in valid_results if name == "TrOCR Original"), None)
    trocr_enh_data = next((r for name, r in valid_results if name == "TrOCR Mejorado"), None)
    easyocr_data = next((r for name, r in valid_results if name == "EasyOCR"), None)
    paddle_data = next((r for name, r in valid_results if name == "PaddleOCR"), None)
    
    recommendations = []
    
    # Comparar TrOCR Original vs Mejorado
    if trocr_orig_data and trocr_enh_data:
        improvement = trocr_enh_data["text_length"] - trocr_orig_data["text_length"]
        if improvement > 0:
            recommendations.append(f"📈 TrOCR Mejorado extrajo {improvement} caracteres MÁS que original")
            recommendations.append(f"🔬 Líneas detectadas: {trocr_enh_data.get('total_lines_detected', 0)}")
        
    if trocr_enh_data and easyocr_data:
        # Comparar TrOCR Mejorado vs EasyOCR
        if trocr_enh_data["time_seconds"] < easyocr_data["time_seconds"]:
            speed_winner = "TrOCR Mejorado"
            speed_diff = round(easyocr_data["time_seconds"] - trocr_enh_data["time_seconds"], 2)
        else:
            speed_winner = "EasyOCR"
            speed_diff = round(trocr_enh_data["time_seconds"] - easyocr_data["time_seconds"], 2)
        
        recommendations.append(f"⚡ {speed_winner} es {speed_diff}s más rápido")
        
        if trocr_enh_data["confidence"] > easyocr_data["confidence"]:
            conf_winner = "TrOCR Mejorado"
            conf_diff = round((trocr_enh_data["confidence"] - easyocr_data["confidence"]) * 100, 1)
        else:
            conf_winner = "EasyOCR"
            conf_diff = round((easyocr_data["confidence"] - trocr_enh_data["confidence"]) * 100, 1)
        
        recommendations.append(f"🎯 {conf_winner} tiene {conf_diff}% más confianza")
        
        # Recomendación final
        if speed_winner == conf_winner:
            recommendations.append(f"✅ RECOMENDACIÓN: Usar {speed_winner}")
        else:
            recommendations.append(f"⚖️ TRADE-OFF: {speed_winner} (velocidad) vs {conf_winner} (precisión)")
    
    if paddle_data:
        recommendations.append(f"📊 PaddleOCR (baseline): {paddle_data['confidence']:.2%} confianza en {paddle_data['time_seconds']}s")
    
    return {
        "summary": recommendations,
        "verdict": "TrOCR Mejorado con detección de líneas extrae MUCHO más texto. EasyOCR es mejor para documentos muy complejos."
    }



@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "engines": {
            "paddleocr": PADDLE_AVAILABLE,
            "paddleocr_multi": PADDLE_MULTI_AVAILABLE,
            "trocr": TROCR_AVAILABLE,
            "preprocessing": PREPROCESSING_AVAILABLE
        },
        "llm_models": {
            "phi3": PHI3_AVAILABLE,
            "llama": LLAMA_AVAILABLE,
            "ollama_host": OLLAMA_HOST
        },
        "image_enhancement": {
            "gfpgan": GFPGAN_AVAILABLE,
            "realesrgan": REALESRGAN_AVAILABLE
        }
    }


@app.post("/ocr/enhanced")
async def ocr_enhanced(
    file: UploadFile = File(...),
    reference: UploadFile = File(None),
    use_realesrgan: bool = True
):
    """
    Endpoint mejorado para OCR con preprocesamiento automático avanzado.
    
    Características:
    - Preprocesamiento automático con múltiples técnicas
    - RealESRGAN_x2plus para limpieza de bordes y texto
    - PaddleOCR + TrOCR en cascada para máxima precisión
    - Soporte para imagen de referencia para ajuste de iluminación
    
    Args:
        file: Imagen a procesar (requerido)
        reference: Imagen de referencia opcional para ajustar iluminación
        use_realesrgan: Usar RealESRGAN_x2plus para limpieza (default: True)
    
    Returns:
        JSON con texto extraído, confianza, técnicas aplicadas y metadatos
    
    Ejemplo de uso:
        # OCR básico mejorado
        curl -X POST "http://localhost:8005/ocr/enhanced" -F "file=@imagen.jpg"
        
        # Con imagen de referencia
        curl -X POST "http://localhost:8005/ocr/enhanced" \
             -F "file=@imagen.jpg" \
             -F "reference=@referencia.jpg"
        
        # Sin RealESRGAN (más rápido)
        curl -X POST "http://localhost:8005/ocr/enhanced?use_realesrgan=false" \
             -F "file=@imagen.jpg"
    """
    return await ocr_enhanced_endpoint(
        file=file,
        reference_file=reference,
        use_realesrgan=use_realesrgan,
        paddle_available=PADDLE_AVAILABLE,
        trocr_available=TROCR_AVAILABLE
    )


@app.post("/ocr/table")
async def ocr_table_endpoint(file: UploadFile = File(...), use_llama: bool = True, use_phi3: bool = False):
    """
    Endpoint especializado para OCR de tablas con detección de filas y refinamiento con LLM
    
    Args:
        file: Imagen de la tabla a procesar
        use_llama: Si True, refina el texto extraído usando Llama (por defecto True)
        use_phi3: Si True, refina el texto usando Phi-3. Si ambos están activos, se usa Llama primero
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")

    tmp_path = f"/tmp/{file.filename}"
    with open(tmp_path, "wb") as f:
        f.write(await file.read())

    try:
        start_time = time.time()
        
        # Determinar qué modelo usar
        model_to_use = None
        if use_llama and LLAMA_AVAILABLE:
            model_to_use = "llama"
        elif use_phi3 and PHI3_AVAILABLE:
            model_to_use = "phi3"
        
        print(f"📊 Procesando tabla: {file.filename} (Modelo LLM: {model_to_use or 'NINGUNO'})")
        
        # Detectar filas de tabla
        table_rows = retrieve_table_rows(tmp_path)
        print(f"✅ Detectadas {len(table_rows)} filas en la tabla")
        
        # Leer texto fila por fila
        results = []
        all_text = []
        
        for row_info in table_rows:
            text = ocr.ocr_hybrid(tmp_path)
            all_text.append(text)
            results.append({
                "fila": row_info["fila"],
                "texto": text,
                "percepciones": len(row_info["percepciones"]),
                "deducciones": len(row_info["deducciones"])
            })
        
        # Combinar todo el texto para refinamiento
        combined_text = "\n".join(all_text)
        refined_text = combined_text
        model_used = None
        
        # Refinar con el modelo disponible
        if combined_text.strip() and model_to_use:
            if model_to_use == "llama":
                print("🔄 Refinando tabla completa con Llama...")
                new_refined = refine_text_with_llama(combined_text, context="tabla de datos")
                if new_refined != combined_text:
                    refined_text = new_refined
                    model_used = "llama"
                    print(f"✅ Texto refinado con Llama ({len(combined_text)} → {len(refined_text)} chars)")
            
            elif model_to_use == "phi3":
                print("🔄 Refinando tabla completa con Phi-3...")
                new_refined = refine_text_with_phi3(combined_text)
                if new_refined != combined_text:
                    refined_text = new_refined
                    model_used = "phi3"
                    print(f"✅ Texto refinado con Phi-3 ({len(combined_text)} → {len(refined_text)} chars)")
        
        processing_time = time.time() - start_time
        
        return {
            "rows": results,
            "total_rows": len(table_rows),
            "raw_text": combined_text,
            "refined_text": refined_text,
            "llm_available": {
                "llama": LLAMA_AVAILABLE,
                "phi3": PHI3_AVAILABLE
            },
            "model_used": model_used,
            "processing_time": round(processing_time, 2)
        }
    
    except Exception as e:
        print(f"❌ Error procesando tabla: {e}")
        raise HTTPException(status_code=500, detail=f"Error procesando tabla: {str(e)}")
    
    finally:
        try:
            os.remove(tmp_path)
        except:
            pass




@app.post("/test-upload")
async def test_upload(file: UploadFile = File(...)):
    """Endpoint simple para probar uploads sin OCR"""
    try:
        content_type = file.content_type or "unknown"
        filename = file.filename or "unknown"
        
        # Leer tamaño del archivo
        content = await file.read()
        file_size = len(content)
        
        return {
            "filename": filename,
            "content_type": content_type,
            "size_bytes": file_size,
            "status": "upload_successful"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error en upload: {str(e)}")

@app.get("/warmup")
async def warmup():
    """Endpoint para pre-calentar los modelos"""
    result = {"paddle": False, "trocr": False}
    
    if PADDLE_AVAILABLE:
        try:
            # Crear imagen de prueba pequeña
            import numpy as np
            from PIL import Image
            test_img = Image.fromarray(np.ones((50, 100, 3), dtype=np.uint8) * 255)
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                test_img.save(tmp.name)
                tmp_path = tmp.name
            
            # Intentar con timeout
            def test_paddle():
                return extract_text_paddle(tmp_path)
            
            process_with_timeout(test_paddle, timeout=30)
            result["paddle"] = True
            os.unlink(tmp_path)
        except Exception as e:
            print(f"Error en warmup PaddleOCR: {e}")
    
    if TROCR_AVAILABLE:
        try:
            result["trocr"] = True
        except Exception as e:
            print(f"Error en warmup TrOCR: {e}")
    
    return result

@app.post("/ocr")
async def ocr_endpoint(file: UploadFile = File(...)):
    """
    Endpoint de OCR híbrido optimizado con timeout
    """
    start_time = time.time()
    
    # Validación más robusta del tipo de archivo
    if not file:
        raise HTTPException(status_code=400, detail="No se proporcionó archivo")
    
    content_type = file.content_type or ""
    filename = file.filename or ""
    
    # Verificar tipo de contenido y extensión de archivo
    valid_content_types = content_type.startswith('image/') if content_type else False
    valid_extensions = any(filename.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'])
    
    if not valid_content_types and not valid_extensions:
        raise HTTPException(
            status_code=400, 
            detail="El archivo debe ser una imagen (jpg, png, bmp, tiff, webp) o tener Content-Type image/*"
        )
    
    if not PADDLE_AVAILABLE and not TROCR_AVAILABLE:
        raise HTTPException(status_code=503, detail="No hay motores OCR disponibles")
    
    # Guardar el archivo temporalmente
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        print(f"📥 Procesando imagen: {filename} (Content-Type: {content_type})")
        
        # 🧹 Preprocesar la imagen si está disponible
        if PREPROCESSING_AVAILABLE:
            try:
                processed_path = process_with_timeout(preprocess_image, tmp_path, timeout=10)
                print("✅ Preprocesamiento completado")
            except Exception as e:
                print(f"⚠️  Error en preprocesamiento: {e}, usando imagen original")
                processed_path = tmp_path
        else:
            processed_path = tmp_path

        text = ""
        conf = 0.0
        engine = "none"

        # 🔹 Intentar primero con PaddleOCR con timeout
        if PADDLE_AVAILABLE:
            try:
                print("🔄 Iniciando PaddleOCR...")
                
                def paddle_task():
                    return extract_text_paddle(processed_path)
                
                result = process_with_timeout(paddle_task, timeout=45)
                text, conf = result["text"], result["confidence"]
                engine = "PaddleOCR"
                
                elapsed = time.time() - start_time
                print(f"✅ PaddleOCR completado en {elapsed:.2f}s - Texto: {text[:50]}... (conf: {conf})")
                
            except TimeoutError:
                print("⏰ PaddleOCR excedió timeout de 45 segundos")
                raise HTTPException(status_code=408, detail="PaddleOCR timeout - intente con imagen más pequeña")
            except Exception as e:
                print(f"❌ Error con PaddleOCR: {e}")

        # 🔸 Si el texto está vacío o la confianza baja, usar TrOCR
        if TROCR_AVAILABLE and (not text.strip() or conf < 0.7):
            try:
                print("🔄 Iniciando TrOCR como respaldo...")
                
                def trocr_task():
                    return extract_text_trocr(processed_path)
                
                trocr_result = process_with_timeout(trocr_task, timeout=30)
                text = trocr_result["text"]
                conf = trocr_result.get("confidence", 0.95)
                engine = "TrOCR"
                
                elapsed = time.time() - start_time
                print(f"✅ TrOCR completado en {elapsed:.2f}s - Texto: {text[:50]}...")
                
            except TimeoutError:
                print("⏰ TrOCR excedió timeout de 30 segundos")
                if not text:  # Solo fallar si no tenemos texto de PaddleOCR
                    raise HTTPException(status_code=408, detail="TrOCR timeout")
            except Exception as e:
                print(f"❌ Error con TrOCR: {e}")

        total_time = time.time() - start_time
        
        if not text.strip():
            raise HTTPException(status_code=422, detail="No se pudo extraer texto de la imagen")
        
        return {
            "text": text, 
            "confidence": conf,
            "engine": engine,
            "processing_time": round(total_time, 2)
        }
    
    except HTTPException:
        raise  # Re-lanzar HTTPExceptions
    except Exception as e:
        print(f"❌ Error general: {e}")
        raise HTTPException(status_code=500, detail=f"Error procesando imagen: {str(e)}")
    
    finally:
        # Limpiar archivos temporales
        try:
            os.unlink(tmp_path)
            if 'processed_path' in locals() and processed_path != tmp_path:
                os.unlink(processed_path)
        except:
            pass


@app.post("/ocr2")
async def ocr_endpoint(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Debe ser una imagen")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    result = preprocess_image(tmp_path)
    clean_text = refine_text_with_phi3(result["text"])
    return {"raw": result["text"], "clean": clean_text}


@app.post("/ocr-multi")
async def ocr_multi_endpoint(file: UploadFile = File(...)):
    """
    Endpoint de OCR híbrido con múltiples modelos para máxima precisión
    """
    start_time = time.time()
    
    # Validación del archivo
    if not file:
        raise HTTPException(status_code=400, detail="No se proporcionó archivo")
    
    content_type = file.content_type or ""
    filename = file.filename or ""
    
    valid_content_types = content_type.startswith('image/') if content_type else False
    valid_extensions = any(filename.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'])
    
    if not valid_content_types and not valid_extensions:
        raise HTTPException(
            status_code=400, 
            detail="El archivo debe ser una imagen válida"
        )
    
    if not PADDLE_MULTI_AVAILABLE:
        raise HTTPException(status_code=503, detail="Motor OCR multi-modelo no disponible")
    
    # Guardar archivo temporalmente
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        print(f"📥 Procesando imagen con múltiples modelos: {filename}")
        
        # Preprocesar si está disponible
        if PREPROCESSING_AVAILABLE:
            try:
                processed_path = process_with_timeout(preprocess_image, tmp_path, timeout=10)
                print("✅ Preprocesamiento completado")
            except Exception as e:
                print(f"⚠️ Error en preprocesamiento: {e}")
                processed_path = tmp_path
        else:
            processed_path = tmp_path
        
        # Usar OCR híbrido con múltiples modelos
        print("🔄 Iniciando OCR híbrido...")
        ocr_start = time.time()
        
        # Timeout de 120 segundos para el OCR híbrido
        result = process_with_timeout(extract_text_hybrid, processed_path, timeout=120)
        
        ocr_time = time.time() - ocr_start
        total_time = time.time() - start_time
        
        if result.get('success', False):
            print(f"✅ OCR híbrido completado en {ocr_time:.2f}s con {result['model_used']}")
            return {
                "success": True,
                "text": result['text'],
                "confidence": result['confidence'],
                "model_used": result['model_used'],
                "lines_detected": result.get('lines_count', 0),
                "all_results": result.get('all_results', []),
                "processing_time": round(total_time, 2),
                "ocr_time": round(ocr_time, 2)
            }
        else:
            print(f"❌ OCR híbrido falló: {result.get('error', 'Error desconocido')}")
            raise HTTPException(status_code=500, detail=result.get('error', 'Error en OCR híbrido'))
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error en OCR híbrido: {e}")
        raise HTTPException(status_code=500, detail=f"Error procesando imagen: {str(e)}")
    
    finally:
        # Limpiar archivos temporales
        try:
            os.unlink(tmp_path)
            if 'processed_path' in locals() and processed_path != tmp_path:
                os.unlink(processed_path)
        except:
            pass

@app.post("/ocr-phi3")
async def ocr_phi3_endpoint(file: UploadFile = File(...), use_refinement: bool = True):
    """
    Endpoint OCR con refinamiento usando Phi-3 para corrección de errores
    """
    start_time = time.time()
    
    # Validación del archivo
    if not file:
        raise HTTPException(status_code=400, detail="No se proporcionó archivo")
    
    content_type = file.content_type or ""
    filename = file.filename or ""
    
    valid_content_types = content_type.startswith("image/") if content_type else False
    valid_extensions = any(filename.lower().endswith(ext) for ext in [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"])
    
    if not valid_content_types and not valid_extensions:
        raise HTTPException(
            status_code=400, 
            detail="El archivo debe ser una imagen válida"
        )
    
    # Guardar archivo temporalmente
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        print(f"📥 Procesando imagen con pipeline híbrido + Phi-3: {filename}")
        
        # Preprocesar si está disponible
        if PREPROCESSING_AVAILABLE:
            try:
                processed_path = process_with_timeout(preprocess_image, tmp_path, timeout=10)
                print("✅ Preprocesamiento completado")
            except Exception as e:
                print(f"⚠️ Error en preprocesamiento: {e}")
                processed_path = tmp_path
        else:
            processed_path = tmp_path
        
        # Usar pipeline híbrido con Phi-3
        if not PHI3_AVAILABLE:
            print("⚠️ NOTA: Phi-3 no disponible en Ollama - solo OCR híbrido")
        else:
            print("🔄 Iniciando pipeline OCR + Phi-3 (via Ollama)...")
        
        ocr_start = time.time()
        
        # Timeout de 180 segundos para el pipeline completo
        result = process_with_timeout(ocr_hybrid, processed_path, use_refinement, timeout=180)
        
        ocr_time = time.time() - ocr_start
        total_time = time.time() - start_time
        
        phi3_actually_used = PHI3_AVAILABLE and use_refinement and result["refined_text"] != result["best_text"]
        
        print(f"✅ Pipeline completado en {ocr_time:.2f}s (Phi-3 {'SÍ' if phi3_actually_used else 'NO'} usado)")
        return {
            "success": True,
            "original_text": result["best_text"],
            "refined_text": result["refined_text"],
            "paddle_result": result["paddle_result"],
            "trocr_result": result["trocr_result"],
            "confidence": result["confidence"],
            "phi3_available": PHI3_AVAILABLE,
            "phi3_used": phi3_actually_used,
            "processing_time": round(total_time, 2),
            "ocr_time": round(ocr_time, 2)
        }
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error en pipeline Phi-3: {e}")
        raise HTTPException(status_code=500, detail=f"Error procesando imagen: {str(e)}")
    
    finally:
        # Limpiar archivos temporales
        try:
            os.unlink(tmp_path)
            if "processed_path" in locals() and processed_path != tmp_path:
                os.unlink(processed_path)
        except:
            pass


@app.post("/table-ocr")
async def table_ocr_endpoint(file: UploadFile = File(...)):
    """
    Endpoint especializado para OCR de tablas con procesamiento de celdas
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")
    
    if not CV2_AVAILABLE:
        raise HTTPException(status_code=503, detail="OpenCV no disponible - endpoint deshabilitado")

    # Guardar archivo temporalmente  
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        shutil.copyfileobj(file.file, tmp)
        temp_path = tmp.name

    try:
        # 🔹 Mejorar imagen
        enhanced_path = enhance_image(temp_path)

        # 🔹 Detectar posibles celdas
        boxes = detect_table_structure(enhanced_path)

        # 🔹 Leer cada región con OCR usando PaddleOCR si está disponible
        results = []
        if PADDLE_AVAILABLE:
            # Inicializar PaddleOCR para este endpoint
            from paddleocr import PaddleOCR
            ocr_engine = PaddleOCR(use_angle_cls=True, lang='es', use_gpu=False)
            
            for i, (x, y, w, h) in enumerate(boxes):
                try:
                    crop = cv2.imread(enhanced_path)[y:y+h, x:x+w]
                    crop_path = f"/tmp/cell_{i}_{x}_{y}.png"
                    cv2.imwrite(crop_path, crop)
                    
                    res = ocr_engine.ocr(crop_path, cls=True)
                    text = " ".join([line[1][0] for line in res[0]]) if res and res[0] else ""
                    if text.strip():
                        results.append(text)
                    
                    # Limpiar archivo temporal de celda
                    os.unlink(crop_path)
                except Exception as e:
                    print(f"⚠️ Error procesando celda {i}: {e}")
                    continue
        else:
            raise HTTPException(status_code=503, detail="PaddleOCR no disponible")

        raw_text = "\n".join(results)
        
        if not raw_text.strip():
            return {"raw": "", "clean": "", "cells_detected": len(boxes), "cells_processed": 0}

        # 🔹 Intentar refinar con Phi-3 via Ollama si está disponible
        clean_text = raw_text
        if PHI3_AVAILABLE:
            try:
                prompt = f"Limpia este texto OCR de tabla y dale formato apropiado:\n{raw_text}"
                clean_text = refine_text_with_phi3(prompt)
            except Exception as e:
                print(f"⚠️ Error con Phi-3: {e}")

        return {
            "raw": raw_text, 
            "clean": clean_text,
            "cells_detected": len(boxes),
            "cells_processed": len(results),
            "processing_method": "phi3" if clean_text != raw_text else "none"
        }

    except Exception as e:
        print(f"❌ Error en table-ocr: {e}")
        raise HTTPException(status_code=500, detail=f"Error procesando tabla: {str(e)}")
    
    finally:
        # Limpiar archivos temporales
        try:
            os.unlink(temp_path)
            if 'enhanced_path' in locals() and enhanced_path != temp_path:
                os.unlink(enhanced_path)
        except:
            pass


@app.post("/table-detect-preview")
async def table_detect_preview_endpoint(file: UploadFile = File(...)):
    """
    Endpoint que devuelve la imagen con las celdas de tabla detectadas marcadas visualmente
    Útil para validar la detección de celdas antes de hacer OCR
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")
    
    if not CV2_AVAILABLE:
        raise HTTPException(status_code=503, detail="OpenCV no disponible - endpoint deshabilitado")

    # Guardar archivo temporalmente
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        shutil.copyfileobj(file.file, tmp)
        temp_path = tmp.name

    try:
        # 🔹 Mejorar imagen
        enhanced_path = enhance_image(temp_path)

        # 🔹 Detectar celdas de la tabla
        boxes = detect_table_structure(enhanced_path)
        
        # 🔹 Cargar imagen en color para dibujar
        img_color = cv2.imread(enhanced_path)
        if img_color is None:
            raise HTTPException(status_code=500, detail="Error al cargar la imagen procesada")
        
        # 🔹 Dibujar rectángulos sobre cada celda detectada
        for i, (x, y, w, h) in enumerate(boxes):
            # Dibujar rectángulo verde
            cv2.rectangle(img_color, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Opcional: agregar número de celda
            cv2.putText(
                img_color, 
                f"#{i+1}", 
                (x + 5, y + 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.5, 
                (0, 255, 0), 
                1
            )
        
        # 🔹 Agregar información en la parte superior
        info_text = f"Celdas detectadas: {len(boxes)}"
        cv2.putText(
            img_color,
            info_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )
        
        # 🔹 Codificar imagen a bytes
        success, buffer = cv2.imencode('.jpg', img_color)
        if not success:
            raise HTTPException(status_code=500, detail="Error al codificar la imagen")
        
        # 🔹 Convertir a bytes
        img_bytes = buffer.tobytes()
        
        # 🔹 Devolver imagen como respuesta
        return Response(
            content=img_bytes,
            media_type="image/jpeg",
            headers={
                "X-Cells-Detected": str(len(boxes)),
                "Content-Disposition": f'inline; filename="table_preview_{file.filename}"'
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error en table-detect-preview: {e}")
        raise HTTPException(status_code=500, detail=f"Error generando preview: {str(e)}")
    
    finally:
        # Limpiar archivos temporales
        try:
            os.unlink(temp_path)
            if 'enhanced_path' in locals() and enhanced_path != temp_path:
                os.unlink(enhanced_path)
        except:
            pass



@app.post("/image-split-zoom")
async def image_split_zoom_endpoint(file: UploadFile = File(...), 
                                    enhance_mode: str = "advanced",
                                    apply_skew_correction: bool = True,
                                    upscale_factor: int = 2,
                                    half: str = "top"):
    """
    Endpoint mejorado que corta la imagen horizontalmente y aplica técnicas PROBADAS
    del proyecto image-ocr-api para mejorar calidad de OCR.
    
    Técnicas aplicadas:
    - Corrección de inclinación (skew)
    - Análisis de calidad adaptativo
    - Upscaling inteligente (2x-3x) ANTES de procesamiento
    - Denoising + CLAHE + Sharpening
    - Binarización adaptativa (Sauvola/Otsu)
    - Inversión de imagen para mejor OCR
    
    Args:
        file: Imagen a procesar
        enhance_mode: 'advanced' (pipeline completo), 'basic' (modo antiguo), 'inverted' (solo inversión)
        apply_skew_correction: Corregir inclinación de la imagen
        upscale_factor: Factor de upscaling (2 o 3 recomendado)
        half: 'top' (mitad superior), 'bottom' (mitad inferior), 'both' (ambas mitades combinadas)
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")
    
    if not CV2_AVAILABLE:
        raise HTTPException(status_code=503, detail="OpenCV no disponible - endpoint deshabilitado")

    # Importar módulo de mejoras avanzadas
    from image_enhance_v2 import (
        process_image_complete_pipeline,
        enhance_for_ocr_advanced,
        invert_image_for_ocr,
        detect_and_correct_skew,
        analyze_image_quality
    )

    # Guardar archivo temporalmente
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        shutil.copyfileobj(file.file, tmp)
        temp_path = tmp.name

    try:
        # 🔹 Cargar imagen original
        img = cv2.imread(temp_path)
        if img is None:
            raise HTTPException(status_code=500, detail="Error al cargar la imagen")
        
        height, width = img.shape[:2]
        mid_height = height // 2
        
        print(f"📐 Dimensiones originales: {width}x{height}")
        print(f"✂️  Cortando en altura: {mid_height}")
        print(f"🎨 Modo de mejora: {enhance_mode}")
        print(f"🔧 Corrección skew: {apply_skew_correction}")
        print(f"📈 Factor upscaling: {upscale_factor}x")
        
        # 🔹 Cortar imagen en dos mitades horizontales
        top_half = img[0:mid_height, :]
        bottom_half = img[mid_height:, :]
        
        # 🔹 Función para procesar cada mitad
        def process_half(img_part, part_name):
            """Procesa una mitad de la imagen según el modo seleccionado"""
            
            if enhance_mode == "advanced":
                # PIPELINE COMPLETO - Técnicas probadas del proyecto de referencia
                print(f"\n{'='*60}")
                print(f"  Procesando {part_name} - MODO AVANZADO")
                print(f"{'='*60}")
                
                # Pipeline completo: skew correction + quality analysis + upscaling + binarization
                enhanced, inverted = process_image_complete_pipeline(
                    img_part,
                    apply_skew_correction=apply_skew_correction,
                    upscale_factor=upscale_factor
                )
                
                # Convertir a BGR para visualización
                if len(enhanced.shape) == 2:
                    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
                if len(inverted.shape) == 2:
                    inverted = cv2.cvtColor(inverted, cv2.COLOR_GRAY2BGR)
                
                # Combinar ambas versiones lado a lado para comparación
                # Redimensionar inverted para que coincida con enhanced
                if enhanced.shape != inverted.shape:
                    inverted_resized = cv2.resize(inverted, (enhanced.shape[1], enhanced.shape[0]))
                else:
                    inverted_resized = inverted
                
                # Crear división vertical
                divider = np.ones((enhanced.shape[0], 3, 3), dtype=np.uint8) * 255
                divider[:, :] = [0, 255, 255]  # Línea amarilla
                
                # Combinar: enhanced | divider | inverted
                combined = np.hstack([enhanced, divider, inverted_resized])
                
                # Agregar etiquetas
                cv2.putText(combined, "ENHANCED", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(combined, "INVERTED", (enhanced.shape[1] + 15, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
                
                return combined
                
            elif enhance_mode == "inverted":
                # Solo inversión (técnica clave para OCR)
                print(f"  🔄 {part_name}: Aplicando inversión de imagen...")
                
                # Convertir a escala de grises
                gray = cv2.cvtColor(img_part, cv2.COLOR_BGR2GRAY)
                
                # Invertir
                inverted = invert_image_for_ocr(gray)
                
                # Convertir de vuelta a BGR
                result = cv2.cvtColor(inverted, cv2.COLOR_GRAY2BGR)
                return result
                
            else:  # mode == "basic" o cualquier otro
                # Modo básico - solo análisis de calidad y CLAHE
                print(f"  📊 {part_name}: Aplicando modo básico...")
                
                quality = analyze_image_quality(img_part)
                
                gray = cv2.cvtColor(img_part, cv2.COLOR_BGR2GRAY)
                
                # CLAHE básico
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                enhanced = clahe.apply(gray)
                
                # Convertir de vuelta a BGR
                result = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
                return result
        
        # 🔹 Procesar cada mitad
        print("\n🔸 Procesando parte SUPERIOR...")
        top_processed = process_half(top_half, "SUPERIOR")
        
        # Decidir qué devolver según el parámetro 'half'
        if half == "top":
            # Solo devolver mitad superior
            final_image = top_processed
            part_label = "PARTE SUPERIOR"
        elif half == "bottom":
            # Solo procesar y devolver mitad inferior
            print("\n🔸 Procesando parte INFERIOR...")
            bottom_processed = process_half(bottom_half, "INFERIOR")
            final_image = bottom_processed
            part_label = "PARTE INFERIOR"
        else:  # half == "both"
            # Procesar ambas y combinarlas (comportamiento original)
            print("\n🔸 Procesando parte INFERIOR...")
            bottom_processed = process_half(bottom_half, "INFERIOR")
            
            # 🔹 Agregar divisor horizontal entre partes
            divider_height = 5
            divider_width = max(top_processed.shape[1], bottom_processed.shape[1])
            divider = np.ones((divider_height, divider_width, 3), dtype=np.uint8) * 255
            divider[:, :] = [0, 0, 255]  # Línea roja
            
            # 🔹 Asegurar que ambas partes tengan el mismo ancho
            if top_processed.shape[1] != bottom_processed.shape[1]:
                max_width = max(top_processed.shape[1], bottom_processed.shape[1])
                if top_processed.shape[1] < max_width:
                    pad_width = max_width - top_processed.shape[1]
                    padding = np.ones((top_processed.shape[0], pad_width, 3), dtype=np.uint8) * 255
                    top_processed = np.hstack([top_processed, padding])
                else:
                    pad_width = max_width - bottom_processed.shape[1]
                    padding = np.ones((bottom_processed.shape[0], pad_width, 3), dtype=np.uint8) * 255
                    bottom_processed = np.hstack([bottom_processed, padding])
            
            # 🔹 Agregar etiquetas de sección
            cv2.putText(
                top_processed,
                "PARTE SUPERIOR",
                (10, top_processed.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (255, 255, 0),
                3
            )
            
            cv2.putText(
                bottom_processed,
                "PARTE INFERIOR",
                (10, bottom_processed.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (255, 255, 0),
                3
            )
            
            # 🔹 Combinar todo verticalmente
            final_image = np.vstack([top_processed, divider, bottom_processed])
            part_label = "AMBAS PARTES"
        
        # Agregar etiqueta a imagen única (si no es 'both')
        if half != "both":
            cv2.putText(
                final_image,
                part_label,
                (10, final_image.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (255, 255, 0),
                3
            )
        
        print(f"\n✅ Imagen final: {final_image.shape[1]}x{final_image.shape[0]}")
        print(f"📊 Técnicas aplicadas: {enhance_mode.upper()}")
        print(f"📍 Parte devuelta: {part_label}")
        
        # 🔹 Codificar imagen a bytes con calidad máxima
        encode_param = [
            int(cv2.IMWRITE_JPEG_QUALITY), 98,
            int(cv2.IMWRITE_JPEG_OPTIMIZE), 1
        ]
        success, buffer = cv2.imencode('.jpg', final_image, encode_param)
        if not success:
            raise HTTPException(status_code=500, detail="Error al codificar la imagen")
        
        # 🔹 Convertir a bytes
        img_bytes = buffer.tobytes()
        
        # 🔹 Devolver imagen como respuesta
        enhancement_desc = {
            "advanced": "Skew+Quality+Upscale+Binarize+Invert",
            "inverted": "ImageInversion",
            "basic": "CLAHE+QualityAnalysis"
        }.get(enhance_mode, enhance_mode)
        
        return Response(
            content=img_bytes,
            media_type="image/jpeg",
            headers={
                "X-Original-Dimensions": f"{width}x{height}",
                "X-Enhancement-Mode": enhance_mode,
                "X-Output-Dimensions": f"{final_image.shape[1]}x{final_image.shape[0]}",
                "X-Enhancement": enhancement_desc,
                "X-Skew-Correction": str(apply_skew_correction),
                "X-Upscale-Factor": f"{upscale_factor}x",
                "X-Image-Half": half,
                "X-JPEG-Quality": "98",
                "Content-Disposition": f'inline; filename="enhanced_{half}_{enhance_mode}_{file.filename}"'
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error en image-split-zoom: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error procesando imagen: {str(e)}")
    
    finally:
        # Limpiar archivos temporales
        try:
            os.unlink(temp_path)
        except:
            pass



@app.post("/ocr")
async def analyze_table(file: UploadFile = File(...), use_enhancement: bool = True, use_phi3: bool = True):
    """
    Analiza una tabla de recibo o nómina y separa automáticamente
    las filas entre PERCEPCIONES y DEDUCCIONES según su posición.
    
    Args:
        file: Imagen de la tabla
        use_enhancement: Aplicar mejoras de imagen a cada celda antes de OCR
        use_phi3: Aplicar refinamiento con Phi-3 a los textos extraídos
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")

    # Guardar archivo temporalmente
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        shutil.copyfileobj(file.file, tmp)
        temp_path = tmp.name
    
    # Medir tiempo
    t0 = time.time()

    try:
        print(f"📊 Iniciando análisis de tabla: {file.filename}")
        print(f"🎨 Mejoras de imagen: {'SÍ' if use_enhancement else 'NO'}")
        print(f"🤖 Refinamiento Phi-3: {'SÍ' if use_phi3 else 'NO'}")
        
        # 1️⃣ Detectar estructura de la tabla (filas/columnas)
        print("🔍 Detectando estructura de tabla...")
        table_structure = detect_group_table_structure(temp_path, output_dir="/tmp/debug")
        print(f"✅ Estructura detectada: {len(table_structure)} filas")
        
        if not table_structure:
            return JSONResponse(
                {
                    "status": "warning",
                    "message": "No se detectaron filas en la tabla",
                    "processing_time": f"{round(time.time() - t0, 2)}s",
                    "rows_detected": 0,
                    "grouped_data": {"Percepciones": [], "Deducciones": []}
                },
                status_code=200,
            )

        # Importar módulo de mejoras avanzadas si se necesita
        if use_enhancement and CV2_AVAILABLE:
            try:
                from image_enhance_v2 import process_image_complete_pipeline
                print("✅ Módulo de mejoras avanzadas cargado")
            except ImportError:
                print("⚠️ No se pudo cargar image_enhance_v2, desactivando mejoras")
                use_enhancement = False

        # 2️⃣ Función auxiliar para OCR mejorado
        def run_ocr_enhanced(image_path: str) -> str:
            """Ejecuta OCR con preprocesamiento avanzado"""
            try:
                # Aplicar mejoras de imagen si está habilitado
                if use_enhancement and CV2_AVAILABLE:
                    try:
                        import cv2
                        img = cv2.imread(image_path)
                        if img is not None:
                            # Aplicar pipeline completo de mejoras
                            enhanced, _ = process_image_complete_pipeline(
                                img,
                                apply_skew_correction=False,  # Ya está recortada
                                upscale_factor=2
                            )
                            
                            # Guardar imagen mejorada temporalmente
                            enhanced_path = image_path.replace(".png", "_enhanced.png")
                            cv2.imwrite(enhanced_path, enhanced)
                            ocr_image_path = enhanced_path
                        else:
                            ocr_image_path = image_path
                    except Exception as e:
                        print(f"⚠️ Error mejorando imagen {image_path}: {e}")
                        ocr_image_path = image_path
                else:
                    ocr_image_path = image_path
                
                # Ejecutar OCR
                text = ""
                if PADDLE_AVAILABLE:
                    result = extract_text_paddle(ocr_image_path)
                    text = result.get("text", "").strip()
                elif TROCR_AVAILABLE:
                    result = extract_text_trocr(ocr_image_path)
                    text = result.get("text", "").strip()
                
                # Limpiar archivo temporal si se creó
                if use_enhancement and 'enhanced_path' in locals() and os.path.exists(enhanced_path):
                    try:
                        os.unlink(enhanced_path)
                    except:
                        pass
                
                return text
                
            except Exception as e:
                print(f"⚠️ Error en OCR para {image_path}: {e}")
                return ""

        # 3️⃣ Procesar OCR y clasificar columnas
        print("🔄 Procesando OCR y clasificando columnas...")
        grouped_data = group_text_by_column(table_structure, run_ocr_enhanced)
        print(f"✅ Clasificación completada")
        print(f"   - Percepciones: {len(grouped_data.get('Percepciones', []))} items")
        print(f"   - Deducciones: {len(grouped_data.get('Deducciones', []))} items")

        # 4️⃣ Aplicar refinamiento con Phi-3 si está habilitado
        if use_phi3 and PHI3_AVAILABLE:
            print("🤖 Aplicando refinamiento con Phi-3...")
            refined_count = 0
            
            for category in ["Percepciones", "Deducciones"]:
                for item in grouped_data[category]:
                    if item.get("concepto") and len(item["concepto"]) > 2:
                        original = item["concepto"]
                        refined = refine_text_with_phi3(original)
                        if refined != original:
                            item["concepto_original"] = original
                            item["concepto"] = refined
                            refined_count += 1
            
            print(f"✅ Phi-3 refinó {refined_count} textos")

        # 5️⃣ Filtrar items vacíos para una respuesta más limpia
        for category in ["Percepciones", "Deducciones"]:
            grouped_data[category] = [
                item for item in grouped_data[category]
                if item.get("concepto") or item.get("importe") is not None
            ]

        # 6️⃣ Medir tiempo
        elapsed = round(time.time() - t0, 2)

        return JSONResponse(
            {
                "status": "success",
                "processing_time": f"{elapsed}s",
                "rows_detected": len(table_structure),
                "enhancements_applied": use_enhancement,
                "phi3_refinement": use_phi3 and PHI3_AVAILABLE,
                "grouped_data": grouped_data,
            },
            status_code=200,
        )

    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        print(f"❌ Error procesando tabla: {e}")
        print(f"📋 Traceback completo:\n{error_detail}")
        raise HTTPException(status_code=500, detail=f"Error procesando tabla: {str(e)}")
    
    finally:
        # Limpiar archivo temporal (pero NO los archivos de debug en /tmp/debug)
        try:
            os.unlink(temp_path)
        except:
            pass


@app.post("/ocr/paddle-trocr")
async def paddle_trocr_endpoint(
    file: UploadFile = File(...),
    enhance_method: str = "auto",
    use_realesrgan: bool = False,
    min_confidence: float = 0.5,
    use_phi3_correction: bool = True
):
    """
    Pipeline híbrido avanzado: PaddleOCR (detección) + TrOCR (reconocimiento) + Phi-3 (corrección)
    
    🎯 Combina lo mejor de ambos mundos:
    - PaddleOCR: Excelente detector de regiones de texto
    - TrOCR: Reconocedor de alta precisión basado en Transformer
    - Phi-3: Corrección inteligente para textos con baja confianza (≤70%)
    
    📋 Pipeline:
    1. Mejora de imagen (Real-ESRGAN o OpenCV)
    2. Detección de regiones con PaddleOCR
    3. Reconocimiento de cada región con TrOCR
    4. **Corrección automática con Phi-3 si confianza ≤ 0.70**
    5. Filtrado por confianza
    
    Args:
        file: Imagen a procesar
        enhance_method: 'auto', 'opencv', 'realesrgan' (mejora previa)
        use_realesrgan: True para usar Real-ESRGAN (más lento pero mejor)
        min_confidence: Confianza mínima para incluir texto (0.0-1.0)
        use_phi3_correction: True para corregir textos con conf ≤ 0.70 (default: True)
    
    Returns:
        JSON con texto, regiones detectadas, timings, correcciones Phi-3
        
    Ejemplo:
        # Modo automático con corrección Phi-3
        curl -X POST "http://localhost:8005/ocr/paddle-trocr" -F "file=@imagen.jpg"
        
        # Con Real-ESRGAN
        curl -X POST "http://localhost:8005/ocr/paddle-trocr" \
             -F "file=@imagen.jpg" \
             -F "use_realesrgan=true"
        
        # Sin corrección Phi-3
        curl -X POST "http://localhost:8005/ocr/paddle-trocr" \
             -F "file=@imagen.jpg" \
             -F "use_phi3_correction=false"
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")
    
    tmp_path = f"/tmp/{file.filename}"
    with open(tmp_path, "wb") as f:
        f.write(await file.read())
    
    try:
        from ocr_hybrid_pipeline import paddle_detector_trocr_recognizer
        
        print(f"📥 Pipeline PaddleOCR+TrOCR: {file.filename}")
        
        result = paddle_detector_trocr_recognizer(
            tmp_path,
            enhance_method=enhance_method,
            use_realesrgan=use_realesrgan,
            min_confidence=min_confidence
        )
        
        # 🤖 Aplicar corrección con Phi-3 para textos con baja confianza
        phi3_corrections = 0
        phi3_available = PHI3_AVAILABLE and use_phi3_correction
        
        if phi3_available and result.get("success", False):
            avg_confidence = result.get("average_confidence", 1.0)
            
            print(f"📊 Confianza promedio: {avg_confidence:.2%}")
            
            # Corregir si la confianza promedio es ≤ 70%
            if avg_confidence <= 0.70:
                print(f"🤖 Confianza ≤ 70% → Aplicando corrección con Phi-3...")
                
                original_text = result.get("text", "")
                
                if original_text.strip():
                    try:
                        corrected_text = refine_text_with_phi3(original_text)
                        
                        if corrected_text != original_text:
                            result["text_original"] = original_text
                            result["text"] = corrected_text
                            result["phi3_corrected"] = True
                            phi3_corrections = 1
                            print(f"✅ Phi-3 corrigió el texto")
                        else:
                            result["phi3_corrected"] = False
                            print(f"ℹ️ Phi-3 no realizó cambios")
                    except Exception as e:
                        print(f"⚠️ Error en corrección Phi-3: {e}")
                        result["phi3_corrected"] = False
                        result["phi3_error"] = str(e)
            else:
                print(f"✅ Confianza > 70% → Sin necesidad de corrección")
                result["phi3_corrected"] = False
        
        result["filename"] = file.filename
        result["parameters"] = {
            "enhance_method": enhance_method,
            "use_realesrgan": use_realesrgan,
            "min_confidence": min_confidence,
            "use_phi3_correction": use_phi3_correction
        }
        result["phi3_stats"] = {
            "available": PHI3_AVAILABLE,
            "enabled": use_phi3_correction,
            "corrections_applied": phi3_corrections
        }
        
        return result
        
    except Exception as e:
        print(f"❌ Error en pipeline PaddleOCR+TrOCR: {e}")
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")
    
    finally:
        try:
            os.remove(tmp_path)
        except:
            pass


@app.post("/ocr/ppstructure")
async def ppstructure_endpoint(
    file: UploadFile = File(...),
    enhance_first: bool = True
):
    """
    Análisis de estructura de documento con PP-Structure
    
    🏗️ PP-Structure de PaddleOCR detecta y analiza:
    - 📄 Texto (text)
    - 📊 Tablas (table) - incluye extracción a HTML
    - 🖼️ Figuras (figure)
    - 📐 Layout general del documento
    
    Útil para:
    - Documentos complejos con múltiples elementos
    - Extracción de tablas con estructura
    - Análisis de layout antes de OCR
    
    Args:
        file: Imagen del documento
        enhance_first: True para mejorar imagen antes de analizar
    
    Returns:
        JSON con elementos detectados, tipos, bboxes, contenido
        
    Ejemplo:
        # Análisis básico
        curl -X POST "http://localhost:8005/ocr/ppstructure" -F "file=@documento.jpg"
        
        # Sin mejora previa (más rápido)
        curl -X POST "http://localhost:8005/ocr/ppstructure" \
             -F "file=@documento.jpg" \
             -F "enhance_first=false"
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")
    
    tmp_path = f"/tmp/{file.filename}"
    with open(tmp_path, "wb") as f:
        f.write(await file.read())
    
    try:
        from ocr_hybrid_pipeline import paddle_ppstructure_analysis
        
        print(f"📥 PP-Structure: {file.filename}")
        
        result = paddle_ppstructure_analysis(tmp_path, enhance_first=enhance_first)
        
        result["filename"] = file.filename
        result["parameters"] = {
            "enhance_first": enhance_first
        }
        
        return result
        
    except Exception as e:
        print(f"❌ Error en PP-Structure: {e}")
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")
    
    finally:
        try:
            os.remove(tmp_path)
        except:
            pass
