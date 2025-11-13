"""
Endpoint mejorado para OCR con:
- Preprocesamiento automático avanzado
- PaddleOCR + TrOCR en cascada
- Soporte para imagen de referencia
- RealESRGAN_x2plus para limpieza de bordes y texto
"""

import cv2
import numpy as np
import os
import time
import tempfile
from typing import Optional, Tuple, Dict, Any
from fastapi import UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import logging

logger = logging.getLogger(__name__)

# Variables globales para los modelos
REALESRGAN_AVAILABLE = False
realesrgan_upsampler = None


def init_realesrgan():
    """
    Inicializa RealESRGAN_x2plus para limpieza de texto e imágenes
    """
    global REALESRGAN_AVAILABLE, realesrgan_upsampler
    
    try:
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer
        
        # Modelo RealESRGAN_x2plus (optimizado para texto)
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
        
        # Ruta del modelo (debe estar pre-descargado)
        model_path = os.path.join('/app/realesrgan_models', 'RealESRGAN_x2plus.pth')
        
        if not os.path.exists(model_path):
            logger.warning(f"Modelo RealESRGAN no encontrado en {model_path}")
            return False
        
        realesrgan_upsampler = RealESRGANer(
            scale=2,
            model_path=model_path,
            model=model,
            tile=400,  # Tile size para imágenes grandes
            tile_pad=10,
            pre_pad=0,
            half=False,  # CPU mode
            device='cpu'
        )
        
        REALESRGAN_AVAILABLE = True
        logger.info("✅ RealESRGAN_x2plus inicializado correctamente")
        return True
        
    except ImportError as e:
        logger.warning(f"RealESRGAN no disponible: {e}")
        REALESRGAN_AVAILABLE = False
        return False
    except Exception as e:
        logger.error(f"Error al inicializar RealESRGAN: {e}")
        REALESRGAN_AVAILABLE = False
        return False


def enhance_with_realesrgan(image: np.ndarray) -> Tuple[np.ndarray, bool]:
    """
    Mejora imagen usando RealESRGAN_x2plus
    Especialmente efectivo para limpiar bordes y texto
    
    Args:
        image: Imagen en formato numpy array (BGR)
    
    Returns:
        Tuple[np.ndarray, bool]: (imagen mejorada, éxito)
    """
    global realesrgan_upsampler, REALESRGAN_AVAILABLE
    
    if not REALESRGAN_AVAILABLE or realesrgan_upsampler is None:
        logger.warning("RealESRGAN no está disponible")
        return image, False
    
    try:
        # Convertir a BGR si es necesario
        if len(image.shape) == 2:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            image_bgr = image.copy()
        
        # Aplicar RealESRGAN
        output, _ = realesrgan_upsampler.enhance(image_bgr, outscale=2)
        
        logger.info("✅ Imagen mejorada con RealESRGAN_x2plus")
        return output, True
        
    except Exception as e:
        logger.error(f"Error en RealESRGAN enhancement: {e}")
        return image, False


def preprocess_automatic(
    image: np.ndarray,
    use_realesrgan: bool = True,
    reference_image: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """
    Preprocesamiento automático avanzado con múltiples técnicas
    
    Args:
        image: Imagen a procesar
        use_realesrgan: Usar RealESRGAN para limpieza
        reference_image: Imagen de referencia opcional para ajustes
    
    Returns:
        Dict con imagen procesada y metadatos
    """
    start_time = time.time()
    result = {
        "success": False,
        "processed_image": None,
        "steps_applied": [],
        "processing_time": 0.0,
        "original_size": image.shape[:2],
        "final_size": None
    }
    
    try:
        processed = image.copy()
        
        # 1️⃣ RealESRGAN para limpieza de bordes y texto
        if use_realesrgan and REALESRGAN_AVAILABLE:
            logger.info("🔧 Aplicando RealESRGAN_x2plus...")
            enhanced, success = enhance_with_realesrgan(processed)
            if success:
                processed = enhanced
                result["steps_applied"].append("realesrgan_x2plus")
        
        # 2️⃣ Corrección de iluminación si hay imagen de referencia
        if reference_image is not None:
            logger.info("🔧 Ajustando iluminación con imagen de referencia...")
            processed = match_illumination(processed, reference_image)
            result["steps_applied"].append("illumination_matching")
        
        # 3️⃣ Denoising adaptativo
        logger.info("🔧 Aplicando denoising adaptativo...")
        if len(processed.shape) == 2:
            processed = cv2.fastNlMeansDenoising(processed, None, h=10, templateWindowSize=7, searchWindowSize=21)
        else:
            processed = cv2.fastNlMeansDenoisingColored(processed, None, 10, 10, 7, 21)
        result["steps_applied"].append("adaptive_denoising")
        
        # 4️⃣ Corrección de contraste con CLAHE
        logger.info("🔧 Aplicando CLAHE...")
        if len(processed.shape) == 2:
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            processed = clahe.apply(processed)
        else:
            lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            processed = cv2.merge([l, a, b])
            processed = cv2.cvtColor(processed, cv2.COLOR_LAB2BGR)
        result["steps_applied"].append("clahe_contrast")
        
        # 5️⃣ Sharpening suave
        logger.info("🔧 Aplicando sharpening...")
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]]) / 1.0
        processed = cv2.filter2D(processed, -1, kernel)
        result["steps_applied"].append("sharpening")
        
        # 6️⃣ Binarización adaptativa (para mejor OCR)
        logger.info("🔧 Aplicando binarización adaptativa...")
        if len(processed.shape) == 3:
            gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        else:
            gray = processed
        
        # Binarización Otsu + Morphological operations
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Operaciones morfológicas para limpiar ruido
        kernel_morph = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_morph)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_morph)
        
        processed = binary
        result["steps_applied"].append("adaptive_binarization")
        
        # Preparar resultado
        result["success"] = True
        result["processed_image"] = processed
        result["final_size"] = processed.shape[:2]
        result["processing_time"] = round(time.time() - start_time, 2)
        
        logger.info(f"✅ Preprocesamiento completado en {result['processing_time']}s")
        logger.info(f"   Técnicas aplicadas: {', '.join(result['steps_applied'])}")
        
        return result
        
    except Exception as e:
        logger.error(f"❌ Error en preprocesamiento automático: {e}")
        result["error"] = str(e)
        return result


def match_illumination(image: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """
    Ajusta la iluminación de la imagen para que coincida con la imagen de referencia
    
    Args:
        image: Imagen a ajustar
        reference: Imagen de referencia
    
    Returns:
        Imagen con iluminación ajustada
    """
    try:
        # Convertir ambas a LAB
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if len(reference.shape) == 2:
            reference = cv2.cvtColor(reference, cv2.COLOR_GRAY2BGR)
        
        # Redimensionar referencia si es necesario
        if reference.shape[:2] != image.shape[:2]:
            reference = cv2.resize(reference, (image.shape[1], image.shape[0]))
        
        # Convertir a LAB
        image_lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        reference_lab = cv2.cvtColor(reference, cv2.COLOR_BGR2LAB)
        
        # Ajustar canal L (luminosidad)
        l_img, a_img, b_img = cv2.split(image_lab)
        l_ref, _, _ = cv2.split(reference_lab)
        
        # Calcular estadísticas
        mean_img, std_img = l_img.mean(), l_img.std()
        mean_ref, std_ref = l_ref.mean(), l_ref.std()
        
        # Ajustar
        l_adjusted = ((l_img - mean_img) * (std_ref / std_img)) + mean_ref
        l_adjusted = np.clip(l_adjusted, 0, 255).astype(np.uint8)
        
        # Reconstruir imagen
        adjusted_lab = cv2.merge([l_adjusted, a_img, b_img])
        adjusted = cv2.cvtColor(adjusted_lab, cv2.COLOR_LAB2BGR)
        
        return adjusted
        
    except Exception as e:
        logger.error(f"Error en match_illumination: {e}")
        return image


def ocr_cascade(
    image_path: str,
    paddle_available: bool,
    trocr_available: bool
) -> Dict[str, Any]:
    """
    OCR en cascada: PaddleOCR primero, TrOCR como respaldo
    
    Args:
        image_path: Ruta de la imagen procesada
        paddle_available: Si PaddleOCR está disponible
        trocr_available: Si TrOCR está disponible
    
    Returns:
        Dict con resultados del OCR
    """
    result = {
        "success": False,
        "text": "",
        "confidence": 0.0,
        "engine_used": None,
        "paddle_result": None,
        "trocr_result": None
    }
    
    try:
        # 1️⃣ Intentar con PaddleOCR primero
        if paddle_available:
            logger.info("🔍 Ejecutando PaddleOCR...")
            from ocr_paddle import extract_text_paddle
            
            paddle_res = extract_text_paddle(image_path)
            result["paddle_result"] = paddle_res
            
            if paddle_res.get("success") and paddle_res.get("text"):
                result["text"] = paddle_res["text"]
                result["confidence"] = paddle_res.get("confidence", 0.0)
                result["engine_used"] = "PaddleOCR"
                result["success"] = True
                logger.info(f"✅ PaddleOCR extrajo {len(result['text'])} caracteres (conf: {result['confidence']:.2f})")
        
        # 2️⃣ Si PaddleOCR falla o tiene baja confianza, usar TrOCR
        if trocr_available and (not result["success"] or result["confidence"] < 0.7):
            logger.info("🔍 Ejecutando TrOCR como respaldo...")
            from ocr_trocr import extract_text_trocr
            
            trocr_res = extract_text_trocr(image_path)
            result["trocr_result"] = trocr_res
            
            if trocr_res.get("text"):
                # Si TrOCR tiene más texto o mejor confianza, usarlo
                if len(trocr_res["text"]) > len(result["text"]):
                    result["text"] = trocr_res["text"]
                    result["confidence"] = trocr_res.get("confidence", 0.85)
                    result["engine_used"] = "TrOCR"
                    result["success"] = True
                    logger.info(f"✅ TrOCR extrajo {len(result['text'])} caracteres")
        
        if not result["success"]:
            logger.warning("⚠️ Ningún motor OCR pudo extraer texto")
        
        return result
        
    except Exception as e:
        logger.error(f"❌ Error en OCR cascade: {e}")
        result["error"] = str(e)
        return result


async def ocr_enhanced_endpoint(
    file: UploadFile,
    reference_file: Optional[UploadFile],
    use_realesrgan: bool,
    paddle_available: bool,
    trocr_available: bool
) -> JSONResponse:
    """
    Endpoint principal para OCR mejorado con preprocesamiento automático
    
    Args:
        file: Imagen a procesar
        reference_file: Imagen de referencia opcional
        use_realesrgan: Usar RealESRGAN para limpieza
        paddle_available: Si PaddleOCR está disponible
        trocr_available: Si TrOCR está disponible
    
    Returns:
        JSONResponse con resultados
    """
    # Guardar archivo principal
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        import shutil
        shutil.copyfileobj(file.file, tmp)
        temp_path = tmp.name
    
    # Guardar archivo de referencia si existe
    reference_path = None
    if reference_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_ref:
            shutil.copyfileobj(reference_file.file, tmp_ref)
            reference_path = tmp_ref.name
    
    try:
        start_time = time.time()
        
        print(f"\n{'='*80}")
        print(f"🚀 OCR MEJORADO: {file.filename}")
        print(f"{'='*80}")
        
        # Cargar imagen
        image = cv2.imread(temp_path)
        if image is None:
            raise HTTPException(status_code=500, detail="Error al cargar la imagen")
        
        # Cargar imagen de referencia si existe
        reference_image = None
        if reference_path:
            reference_image = cv2.imread(reference_path)
            print(f"📸 Imagen de referencia cargada: {reference_image.shape}")
        
        # 1️⃣ PREPROCESAMIENTO AUTOMÁTICO
        print(f"\n🔧 INICIANDO PREPROCESAMIENTO AUTOMÁTICO...")
        preprocess_result = preprocess_automatic(
            image,
            use_realesrgan=use_realesrgan,
            reference_image=reference_image
        )
        
        if not preprocess_result["success"]:
            raise HTTPException(
                status_code=500,
                detail=f"Error en preprocesamiento: {preprocess_result.get('error')}"
            )
        
        # Guardar imagen procesada
        processed_img = preprocess_result["processed_image"]
        processed_path = f"/tmp/processed_{os.path.basename(temp_path)}"
        cv2.imwrite(processed_path, processed_img)
        
        # 2️⃣ OCR EN CASCADA
        print(f"\n🔍 INICIANDO OCR EN CASCADA...")
        ocr_result = ocr_cascade(
            processed_path,
            paddle_available=paddle_available,
            trocr_available=trocr_available
        )
        
        if not ocr_result["success"]:
            raise HTTPException(
                status_code=422,
                detail="No se pudo extraer texto de la imagen"
            )
        
        # 3️⃣ PREPARAR RESPUESTA
        total_time = time.time() - start_time
        
        response_data = {
            "status": "success",
            "total_processing_time": round(total_time, 2),
            "preprocessing": {
                "steps_applied": preprocess_result["steps_applied"],
                "processing_time": preprocess_result["processing_time"],
                "original_size": {
                    "height": preprocess_result["original_size"][0],
                    "width": preprocess_result["original_size"][1]
                },
                "final_size": {
                    "height": preprocess_result["final_size"][0],
                    "width": preprocess_result["final_size"][1]
                },
                "realesrgan_used": "realesrgan_x2plus" in preprocess_result["steps_applied"],
                "reference_image_used": reference_image is not None
            },
            "ocr": {
                "text": ocr_result["text"],
                "confidence": round(ocr_result["confidence"], 3),
                "engine_used": ocr_result["engine_used"],
                "character_count": len(ocr_result["text"]),
                "word_count": len(ocr_result["text"].split())
            },
            "engines_available": {
                "paddleocr": paddle_available,
                "trocr": trocr_available,
                "realesrgan": REALESRGAN_AVAILABLE
            }
        }
        
        print(f"\n✅ PROCESAMIENTO COMPLETADO en {total_time:.2f}s")
        print(f"   Motor usado: {ocr_result['engine_used']}")
        print(f"   Texto extraído: {len(ocr_result['text'])} caracteres")
        print(f"{'='*80}\n")
        
        return JSONResponse(response_data, status_code=200)
    
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        print(f"❌ Error en OCR mejorado: {e}")
        print(f"📋 Traceback:\n{error_detail}")
        raise HTTPException(status_code=500, detail=f"Error procesando imagen: {str(e)}")
    
    finally:
        # Limpiar archivos temporales
        try:
            os.unlink(temp_path)
            if reference_path:
                os.unlink(reference_path)
            if 'processed_path' in locals():
                os.unlink(processed_path)
        except:
            pass


# Intentar inicializar RealESRGAN al cargar el módulo
try:
    init_realesrgan()
except Exception as e:
    logger.warning(f"No se pudo inicializar RealESRGAN automáticamente: {e}")
