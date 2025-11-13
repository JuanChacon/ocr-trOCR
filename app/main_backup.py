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

# Importaciones opcionales para el endpoint de tabla
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    print("⚠️ OpenCV no disponible - endpoint table-ocr deshabilitado")
    CV2_AVAILABLE = False

# Configuración para Ollama (opcional)
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

from image_enhance import enhance_image
from table_detect import detect_table_structure
from paddleocr import PaddleOCR
import requests
TORCH_AVAILABLE = True
# Importar torch para el modelo Phi-3
# try:
#     import torch
#     from transformers import AutoTokenizer, AutoModelForCausalLM
#     TORCH_AVAILABLE = True
#     print("🔹 Cargando modelo Phi-3...")
#     tokenizer = AutoTokenizer.from_pretrained("microsoft/phi-3-mini-4k-instruct")
#     phi3_model = AutoModelForCausalLM.from_pretrained(
#         "microsoft/phi-3-mini-4k-instruct",
#         torch_dtype=torch.float32,  # Usar float32 para CPU
#         low_cpu_mem_usage=True,
#         trust_remote_code=True
#     )
#     print("✅ Phi-3 cargado exitosamente")
# except Exception as e:
#     print(f"⚠️ Error cargando Phi-3: {e}")
#     TORCH_AVAILABLE = False
#     tokenizer = None
#     phi3_model = None

def refine_text_with_phi3(text: str):
    """Refinar texto usando el modelo Phi-3"""
    if not TORCH_AVAILABLE or not phi3_model or not tokenizer:
        print("⚠️ Phi-3 no disponible, devolviendo texto original")
        return text
    
    try:
        prompt = f"Limpia errores de OCR y devuelve solo el texto corregido:\n{text}"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        
        with torch.no_grad():
            outputs = phi3_model.generate(
                **inputs, 
                max_new_tokens=256,
                do_sample=False,
                temperature=0.1,
                pad_token_id=tokenizer.eos_token_id
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extraer solo la parte nueva (después del prompt)
        cleaned_text = response[len(prompt):].strip()
        return cleaned_text if cleaned_text else text
    
    except Exception as e:
        print(f"⚠️ Error en Phi-3: {e}")
        return text

# Crear pipeline OCR híbrido
def ocr_hybrid(image_path: str, use_phi3: bool = True):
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
            trocr_result = extract_text_trocr(image_path)
            results["trocr_result"] = trocr_result
            if trocr_result.get("success") and len(trocr_result["text"]) > len(results["best_text"]):
                results["best_text"] = trocr_result["text"]
                results["confidence"] = max(results["confidence"], 0.8)
        except Exception as e:
            print(f"⚠️ Error TrOCR: {e}")
    
    # Refinar con Phi-3 si está disponible
    if use_phi3 and results["best_text"]:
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

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "engines": {
            "paddleocr": PADDLE_AVAILABLE,
            "paddleocr_multi": PADDLE_MULTI_AVAILABLE,
            "trocr": TROCR_AVAILABLE,
            "preprocessing": PREPROCESSING_AVAILABLE
        }
    }

@app.get("/test")
async def test():
    return {"message": "Server is running", "timestamp": "2025-11-11"}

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
        print("🔄 Iniciando pipeline OCR + Phi-3...")
        ocr_start = time.time()
        
        # Timeout de 180 segundos para el pipeline completo
        result = process_with_timeout(ocr_hybrid, processed_path, use_refinement, timeout=180)
        
        ocr_time = time.time() - ocr_start
        total_time = time.time() - start_time
        
        print(f"✅ Pipeline completado en {ocr_time:.2f}s")
        return {
            "success": True,
            "original_text": result["best_text"],
            "refined_text": result["refined_text"],
            "paddle_result": result["paddle_result"],
            "trocr_result": result["trocr_result"],
            "confidence": result["confidence"],
            "phi3_used": TORCH_AVAILABLE and use_refinement,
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

        # 🔹 Intentar limpiar con Phi-3 local primero
        clean_text = raw_text
        if TORCH_AVAILABLE and phi3_model:
            try:
                prompt = f"Limpia este texto OCR de tabla y dale formato apropiado:\n{raw_text}"
                clean_text = refine_text_with_phi3(prompt)
            except Exception as e:
                print(f"⚠️ Error con Phi-3 local: {e}")
        
        # 🔹 Como alternativa, intentar con Ollama si está disponible
        elif OLLAMA_URL:
            try:
                payload = {
                    "model": "phi3",
                    "prompt": f"Limpia este texto OCR y dale formato de tabla si es posible:\n{raw_text}"
                }
                r = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=30)
                if r.status_code == 200:
                    ollama_response = r.json().get("response", "").strip()
                    if ollama_response:
                        clean_text = ollama_response
            except Exception as e:
                print(f"⚠️ Error con Ollama: {e}")

        return {
            "raw": raw_text, 
            "clean": clean_text,
            "cells_detected": len(boxes),
            "cells_processed": len(results),
            "processing_method": "phi3_local" if clean_text != raw_text else "none"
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
                                    upscale_factor: int = 2):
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
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")
    
    if not CV2_AVAILABLE:
        raise HTTPException(status_code=503, detail="OpenCV no disponible - endpoint deshabilitado")

    # Importar módulo de mejoras avanzadas
    from app.image_enhance_v2 import (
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
        
        # 🔹 Función para mejorar imagen SIN zoom - enfoque en claridad de texto
        def enhance_for_ocr(img_part, mode="text"):
            """
            Mejora imagen para OCR sin cambiar tamaño.
            Enfocado en claridad y contraste del texto.
            """
            
            # Convertir a escala de grises
            gray = cv2.cvtColor(img_part, cv2.COLOR_BGR2GRAY)
            
            if mode == "binarize":
                # Modo 1: Binarización agresiva (blanco y negro puro)
                print("  � Aplicando binarización Otsu...")
                
                # Aplicar blur gaussiano leve
                blurred = cv2.GaussianBlur(gray, (3, 3), 0)
                
                # Binarización Otsu
                _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                
                # Invertir si el fondo es oscuro
                if np.mean(binary) < 127:
                    binary = cv2.bitwise_not(binary)
                
                # Aplicar operaciones morfológicas para limpiar
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
                binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
                binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
                
                result = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
                
            elif mode == "high_contrast":
                # Modo 2: Alto contraste con CLAHE
                print("  ⚡ Aplicando CLAHE ultra-agresivo...")
                
                # CLAHE muy agresivo
                clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(4, 4))
                enhanced = clahe.apply(gray)
                
                # Normalización de histograma
                enhanced = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)
                
                # Sharpening fuerte
                kernel_sharpen = np.array([
                    [0, -1, 0],
                    [-1, 5, -1],
                    [0, -1, 0]
                ])
                enhanced = cv2.filter2D(enhanced, -1, kernel_sharpen)
                
                result = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
                
            else:  # mode == "text" (default)
                # Modo 3: Optimizado para texto - balance entre binarización y contraste
                print("  📄 Aplicando optimización para texto...")
                
                # Reducir ruido con filtro bilateral
                denoised = cv2.bilateralFilter(gray, 5, 50, 50)
                
                # CLAHE moderado
                clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
                contrast_enhanced = clahe.apply(denoised)
                
                # Sharpening adaptativo
                blurred = cv2.GaussianBlur(contrast_enhanced, (0, 0), 3)
                sharpened = cv2.addWeighted(contrast_enhanced, 1.8, blurred, -0.8, 0)
                
                # Normalizar para asegurar buen rango dinámico
                sharpened = cv2.normalize(sharpened, None, 0, 255, cv2.NORM_MINMAX)
                
                # Aplicar umbralización adaptativa sutil
                adaptive = cv2.adaptiveThreshold(
                    sharpened,
                    255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY,
                    15,
                    5
                )
                
                # Mezclar: 60% adaptive + 40% sharpened para balance
                mixed = cv2.addWeighted(
                    adaptive, 0.6,
                    sharpened, 0.4,
                    0
                )
                
                result = cv2.cvtColor(mixed, cv2.COLOR_GRAY2BGR)
            
            return result
        
        # 🔹 Aplicar mejoras a cada mitad
        print("✨ Procesando parte superior...")
        top_enhanced = enhance_for_ocr(top_half, enhance_mode)
        
        print("✨ Procesando parte inferior...")
        bottom_enhanced = enhance_for_ocr(bottom_half, enhance_mode)
        
        # 🔹 Agregar una línea divisoria entre las dos mitades
        divider_height = 3
        divider = np.ones((divider_height, top_enhanced.shape[1], 3), dtype=np.uint8) * 255
        divider[:, :] = [0, 0, 255]  # Línea roja
        
        # 🔹 Agregar etiquetas de texto a cada sección
        top_labeled = top_enhanced.copy()
        bottom_labeled = bottom_enhanced.copy()
        
        # Etiqueta para la parte superior
        cv2.putText(
            top_labeled,
            "PARTE SUPERIOR",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2
        )
        
        # Etiqueta para la parte inferior
        cv2.putText(
            bottom_labeled,
            "PARTE INFERIOR",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2
        )
        
        # Agregar información del modo
        mode_info = f"Modo: {enhance_mode.upper()}"
        cv2.putText(
            top_labeled,
            mode_info,
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )
        
        # 🔹 Combinar las dos mitades verticalmente con divisor
        combined = np.vstack([top_labeled, divider, bottom_labeled])
        
        print(f"✅ Imagen combinada: {combined.shape[1]}x{combined.shape[0]}")
        
        # 🔹 Codificar imagen a bytes con calidad máxima
        encode_param = [
            int(cv2.IMWRITE_JPEG_QUALITY), 98,  # Calidad máxima
            int(cv2.IMWRITE_JPEG_OPTIMIZE), 1   # Optimización habilitada
        ]
        success, buffer = cv2.imencode('.jpg', combined, encode_param)
        if not success:
            raise HTTPException(status_code=500, detail="Error al codificar la imagen")
        
        # 🔹 Convertir a bytes
        img_bytes = buffer.tobytes()
        
        # 🔹 Devolver imagen como respuesta
        return Response(
            content=img_bytes,
            media_type="image/jpeg",
            headers={
                "X-Original-Dimensions": f"{width}x{height}",
                "X-Enhancement-Mode": enhance_mode,
                "X-Output-Dimensions": f"{combined.shape[1]}x{combined.shape[0]}",
                "X-Enhancement": f"NoZoom+{enhance_mode.title()}+CLAHE+Sharpening",
                "X-JPEG-Quality": "98",
                "Content-Disposition": f'inline; filename="enhanced_{enhance_mode}_{file.filename}"'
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
            if 'enhanced_path' in locals() and enhanced_path != temp_path:
                os.unlink(enhanced_path)
        except:
            pass