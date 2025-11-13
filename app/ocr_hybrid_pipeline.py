"""
Pipeline híbrido avanzado de OCR
- PaddleOCR como detector de texto
- TrOCR como reconocedor (más preciso)
- PP-Structure para análisis de layout
- Real-ESRGAN o filtros OpenCV para mejora previa
"""
import os
import cv2
import numpy as np
from PIL import Image
from typing import List, Dict, Tuple, Optional
import time

# Importar módulos de OCR
try:
    from paddleocr import PaddleOCR
    PADDLE_AVAILABLE = True
except ImportError:
    PADDLE_AVAILABLE = False
    print("⚠️ PaddleOCR no disponible")

try:
    from ocr_trocr_enhanced import get_trocr_models
    TROCR_AVAILABLE = True
except ImportError:
    TROCR_AVAILABLE = False
    print("⚠️ TrOCR no disponible")

try:
    from gfpgan_enhancer import enhance_with_realesrgan, REALESRGAN_AVAILABLE as REALESRGAN_LOADED
    REALESRGAN_AVAILABLE = REALESRGAN_LOADED
    if REALESRGAN_AVAILABLE:
        print("✅ Real-ESRGAN disponible")
    else:
        print("⚠️ Real-ESRGAN instalado pero no pudo cargar modelos")
except ImportError:
    REALESRGAN_AVAILABLE = False
    print("⚠️ Real-ESRGAN no disponible - usando OpenCV como alternativa")


def enhance_image_opencv(image_path: str, method: str = "auto") -> str:
    """
    Mejora imagen usando técnicas OpenCV
    
    Args:
        image_path: Ruta de la imagen original
        method: 'auto', 'clahe', 'bilateral', 'sharpen', 'all'
    
    Returns:
        Ruta de la imagen mejorada
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return image_path
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Detección automática de calidad
        if method == "auto":
            # Calcular brillo, contraste y nitidez
            brightness = np.mean(gray)
            contrast = np.std(gray)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            print(f"📊 Análisis: brillo={brightness:.1f}, contraste={contrast:.1f}, nitidez={laplacian_var:.1f}")
            
            # Decidir qué técnicas aplicar
            apply_clahe = contrast < 50
            apply_bilateral = laplacian_var < 100
            apply_sharpen = laplacian_var < 200
            
            print(f"🎯 Auto: CLAHE={apply_clahe}, Bilateral={apply_bilateral}, Sharpen={apply_sharpen}")
        else:
            apply_clahe = method in ["clahe", "all"]
            apply_bilateral = method in ["bilateral", "all"]
            apply_sharpen = method in ["sharpen", "all"]
        
        enhanced = gray.copy()
        
        # 1. CLAHE para mejorar contraste
        if apply_clahe:
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            enhanced = clahe.apply(enhanced)
        
        # 2. Bilateral filter para reducir ruido preservando bordes
        if apply_bilateral:
            enhanced = cv2.bilateralFilter(enhanced, 9, 75, 75)
        
        # 3. Sharpening
        if apply_sharpen:
            kernel = np.array([[-1,-1,-1],
                             [-1, 9,-1],
                             [-1,-1,-1]])
            enhanced = cv2.filter2D(enhanced, -1, kernel)
        
        # Guardar resultado
        output_path = image_path.replace('.', '_opencv_enhanced.')
        cv2.imwrite(output_path, enhanced)
        print(f"✅ Imagen mejorada (OpenCV): {output_path}")
        return output_path
        
    except Exception as e:
        print(f"⚠️ Error mejorando con OpenCV: {e}")
        return image_path


def enhance_image_realesrgan(image_path: str, scale: int = 2) -> str:
    """
    Mejora imagen usando Real-ESRGAN
    
    Args:
        image_path: Ruta de la imagen
        scale: Factor de escala (2 o 4)
    
    Returns:
        Ruta de la imagen mejorada
    """
    if not REALESRGAN_AVAILABLE:
        print("⚠️ Real-ESRGAN no disponible, usando OpenCV")
        return enhance_image_opencv(image_path, method="all")
    
    try:
        print(f"🔄 Mejorando con Real-ESRGAN x{scale}...")
        output_path = enhance_with_realesrgan(image_path, outscale=scale)
        print(f"✅ Imagen mejorada (Real-ESRGAN): {output_path}")
        return output_path
    except Exception as e:
        print(f"⚠️ Error con Real-ESRGAN: {e}, usando OpenCV")
        return enhance_image_opencv(image_path, method="all")


def detect_text_regions_paddle(image_path: str) -> List[Dict]:
    """
    Detecta regiones de texto usando PaddleOCR (solo detección)
    
    Returns:
        Lista de regiones con coordenadas y crops
    """
    if not PADDLE_AVAILABLE:
        raise Exception("PaddleOCR no disponible")
    
    try:
        # Inicializar PaddleOCR solo para detección
        ocr = PaddleOCR(
            use_angle_cls=True,
            lang='es',
            use_gpu=False,
            det=True,      # Solo detección
            rec=False,     # Sin reconocimiento
            show_log=False
        )
        
        # Detectar regiones
        result = ocr.ocr(image_path, det=True, rec=False)
        
        if not result or not result[0]:
            print("⚠️ PaddleOCR no detectó regiones de texto")
            return []
        
        # Cargar imagen para recortar
        img = cv2.imread(image_path)
        if img is None:
            return []
        
        regions = []
        for idx, line in enumerate(result[0]):
            # line es solo bbox cuando rec=False
            box = np.array(line).astype(np.int32)
            
            # Calcular bounding box rectangular
            x_min = int(np.min(box[:, 0]))
            y_min = int(np.min(box[:, 1]))
            x_max = int(np.max(box[:, 0]))
            y_max = int(np.max(box[:, 1]))
            
            # Agregar margen
            margin = 5
            x_min = max(0, x_min - margin)
            y_min = max(0, y_min - margin)
            x_max = min(img.shape[1], x_max + margin)
            y_max = min(img.shape[0], y_max + margin)
            
            # Recortar región
            crop = img[y_min:y_max, x_min:x_max]
            
            # Guardar crop temporal
            crop_path = f"/tmp/paddle_crop_{idx}_{int(time.time()*1000)}.png"
            cv2.imwrite(crop_path, crop)
            
            regions.append({
                "index": idx,
                "bbox": box.tolist(),
                "rect": [x_min, y_min, x_max, y_max],
                "crop_path": crop_path,
                "width": x_max - x_min,
                "height": y_max - y_min
            })
        
        print(f"✅ PaddleOCR detectó {len(regions)} regiones de texto")
        return regions
        
    except Exception as e:
        print(f"❌ Error detectando con PaddleOCR: {e}")
        return []


def recognize_text_trocr(crop_path: str) -> Tuple[str, float]:
    """
    Reconoce texto de un crop usando TrOCR
    
    Returns:
        (texto, confianza)
    """
    if not TROCR_AVAILABLE:
        return "", 0.0
    
    try:
        from ocr_trocr_enhanced import extract_text_from_line
        from PIL import Image
        
        # Cargar crop
        crop_image = Image.open(crop_path).convert("RGB")
        
        # Usar TrOCR mejorado sin preprocesar (ya está preprocesado)
        text, confidence = extract_text_from_line(crop_image, apply_preprocessing=False)
        
        return text, confidence
        
    except Exception as e:
        print(f"⚠️ Error reconociendo con TrOCR: {e}")
        return "", 0.0


def paddle_detector_trocr_recognizer(
    image_path: str,
    enhance_method: str = "auto",
    use_realesrgan: bool = False,
    min_confidence: float = 0.5
) -> Dict:
    """
    Pipeline: PaddleOCR (detección) + TrOCR (reconocimiento)
    
    Args:
        image_path: Ruta de la imagen
        enhance_method: Método de mejora ('auto', 'opencv', 'realesrgan')
        use_realesrgan: Usar Real-ESRGAN si está disponible
        min_confidence: Confianza mínima para incluir texto
    
    Returns:
        Dict con resultados completos
    """
    start_time = time.time()
    
    # 1️⃣ Mejorar imagen
    print("🎨 PASO 1: Mejorando imagen...")
    if use_realesrgan and REALESRGAN_AVAILABLE:
        enhanced_path = enhance_image_realesrgan(image_path, scale=2)
    else:
        enhanced_path = enhance_image_opencv(image_path, method=enhance_method)
    
    enhance_time = time.time() - start_time
    
    # 2️⃣ Detectar regiones con PaddleOCR
    print("🔍 PASO 2: Detectando regiones de texto con PaddleOCR...")
    detect_start = time.time()
    regions = detect_text_regions_paddle(enhanced_path)
    detect_time = time.time() - detect_start
    
    if not regions:
        return {
            "success": False,
            "text": "",
            "error": "No se detectaron regiones de texto",
            "enhance_time": round(enhance_time, 2),
            "detect_time": round(detect_time, 2)
        }
    
    # 3️⃣ Reconocer texto con TrOCR
    print(f"📝 PASO 3: Reconociendo {len(regions)} regiones con TrOCR...")
    recognize_start = time.time()
    
    results = []
    all_texts = []
    
    for region in regions:
        text, confidence = recognize_text_trocr(region["crop_path"])
        
        if confidence >= min_confidence and text.strip():
            results.append({
                "index": region["index"],
                "text": text,
                "confidence": round(confidence, 3),
                "bbox": region["rect"],
                "size": [region["width"], region["height"]]
            })
            all_texts.append(text)
            print(f"  ✓ Región {region['index']}: '{text[:50]}...' (conf: {confidence:.2f})")
        else:
            print(f"  ✗ Región {region['index']}: descartada (conf: {confidence:.2f})")
        
        # Limpiar crop temporal
        try:
            os.remove(region["crop_path"])
        except:
            pass
    
    recognize_time = time.time() - recognize_start
    total_time = time.time() - start_time
    
    # Limpiar imagen mejorada temporal
    if enhanced_path != image_path:
        try:
            os.remove(enhanced_path)
        except:
            pass
    
    # Combinar texto
    full_text = "\n".join(all_texts)
    avg_confidence = sum(r["confidence"] for r in results) / len(results) if results else 0.0
    
    print(f"✅ Pipeline completado: {len(results)}/{len(regions)} regiones reconocidas")
    
    return {
        "success": bool(full_text.strip()),
        "text": full_text,
        "confidence": round(avg_confidence, 3),
        "regions_detected": len(regions),
        "regions_recognized": len(results),
        "regions": results,
        "timings": {
            "enhance": round(enhance_time, 2),
            "detect": round(detect_time, 2),
            "recognize": round(recognize_time, 2),
            "total": round(total_time, 2)
        },
        "pipeline": "PaddleOCR(detection) + TrOCR(recognition)"
    }


def paddle_ppstructure_analysis(image_path: str, enhance_first: bool = True) -> Dict:
    """
    Análisis de estructura de documento con PP-Structure
    
    Args:
        image_path: Ruta de la imagen
        enhance_first: Si True, mejora imagen primero
    
    Returns:
        Dict con análisis de layout y contenido
    """
    if not PADDLE_AVAILABLE:
        return {
            "success": False,
            "error": "PaddleOCR no disponible"
        }
    
    try:
        from paddleocr import PPStructure
        
        start_time = time.time()
        
        # Mejorar imagen si se solicita
        if enhance_first:
            print("🎨 Mejorando imagen para PP-Structure...")
            processed_path = enhance_image_opencv(image_path, method="auto")
        else:
            processed_path = image_path
        
        # Inicializar PP-Structure
        print("🔄 Analizando estructura con PP-Structure...")
        table_engine = PPStructure(
            show_log=False,
            use_gpu=False,
            lang='es'
        )
        
        # Analizar
        result = table_engine(processed_path)
        
        # Procesar resultados
        elements = []
        full_text = []
        
        for idx, region in enumerate(result):
            element_type = region.get('type', 'unknown')
            bbox = region.get('bbox', [])
            
            element_data = {
                "index": idx,
                "type": element_type,
                "bbox": bbox,
                "confidence": round(region.get('score', 0.0), 3)
            }
            
            # Extraer contenido según tipo
            if element_type == 'table':
                # Para tablas, PP-Structure devuelve HTML
                element_data["html"] = region.get('res', {}).get('html', '')
                element_data["text"] = "TABLE"
                full_text.append(f"[TABLA detectada]")
                
            elif element_type == 'text':
                # Para texto, extraer OCR
                text_result = region.get('res', [])
                if text_result:
                    texts = [line.get('text', '') for line in text_result if 'text' in line]
                    element_text = " ".join(texts)
                    element_data["text"] = element_text
                    full_text.append(element_text)
                else:
                    element_data["text"] = ""
            
            elif element_type == 'figure':
                element_data["text"] = "[FIGURA]"
                full_text.append("[FIGURA detectada]")
            
            else:
                element_data["text"] = f"[{element_type.upper()}]"
            
            elements.append(element_data)
        
        total_time = time.time() - start_time
        
        # Limpiar imagen temporal
        if processed_path != image_path:
            try:
                os.remove(processed_path)
            except:
                pass
        
        print(f"✅ PP-Structure: {len(elements)} elementos detectados")
        
        return {
            "success": True,
            "elements": elements,
            "total_elements": len(elements),
            "text": "\n".join(full_text),
            "processing_time": round(total_time, 2),
            "pipeline": "PP-Structure (layout analysis)"
        }
        
    except Exception as e:
        print(f"❌ Error en PP-Structure: {e}")
        return {
            "success": False,
            "error": str(e)
        }
