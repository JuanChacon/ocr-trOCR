from fastapi import FastAPI, File, UploadFile, HTTPException, Response, Form
from fastapi.responses import StreamingResponse, JSONResponse
import cv2
import numpy as np
import pytesseract
from io import BytesIO
from PIL import Image
import base64
from typing import List, Tuple, Dict, Optional
from collections import Counter
import re
import os
from concurrent.futures import ThreadPoolExecutor
import multiprocessing

# Nuevas librerías para OCR avanzado
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    print("⚠ EasyOCR no disponible")

try:
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    import torch
    TROCR_AVAILABLE = True
except ImportError:
    TROCR_AVAILABLE = False
    print("⚠ TrOCR no disponible")

# Procesamiento avanzado de imágenes
from skimage import filters, morphology, restoration
from skimage.filters import threshold_niblack, threshold_sauvola
from scipy import ndimage
import imutils
from shapely.geometry import Polygon, box
import textdistance

app = FastAPI(title="Image OCR API")

# Inicializar motores OCR globalmente (lazy loading)
_paddle_ocr = None
_easy_ocr = None
_trocr_processor = None
_trocr_model = None
_paddle_available = None  # Cache para verificar disponibilidad

def get_paddle_ocr():
    """Lazy initialization de PaddleOCR"""
    global _paddle_ocr, _paddle_available

    # Si ya verificamos que no está disponible, retornar None directamente
    if _paddle_available is False:
        return None

    if _paddle_ocr is None and _paddle_available is None:
        try:
            from paddleocr import PaddleOCR
            # Configuración optimizada para español
            # use_angle_cls=True detecta rotación automática
            # lang='es' usa modelo en español
            # show_log=False para menos ruido en logs
            _paddle_ocr = PaddleOCR(
                use_angle_cls=True,
                lang='es',
                show_log=False,
                use_gpu=False  # Cambiar a True si hay GPU disponible
            )
            _paddle_available = True
            print("✓ PaddleOCR inicializado correctamente")
        except ImportError:
            _paddle_available = False
            _paddle_ocr = None
            print("ℹ PaddleOCR no disponible - usando Tesseract")
        except Exception as e:
            _paddle_available = False
            _paddle_ocr = None
            print(f"⚠ Error al inicializar PaddleOCR: {e}")
            print("  Fallback a Tesseract disponible")
    return _paddle_ocr

def get_easy_ocr():
    """Lazy initialization de EasyOCR"""
    global _easy_ocr
    if _easy_ocr is None and EASYOCR_AVAILABLE:
        try:
            # Configuración para español e inglés
            _easy_ocr = easyocr.Reader(['es', 'en'], gpu=False)
            print("✓ EasyOCR inicializado correctamente")
        except Exception as e:
            print(f"⚠ Error al inicializar EasyOCR: {e}")
            _easy_ocr = None
    return _easy_ocr

def get_trocr():
    """Lazy initialization de TrOCR"""
    global _trocr_processor, _trocr_model
    if _trocr_processor is None and TROCR_AVAILABLE:
        try:
            # Usar modelo preentrenado de Microsoft
            _trocr_processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-printed')
            _trocr_model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-printed')
            print("✓ TrOCR inicializado correctamente")
        except Exception as e:
            print(f"⚠ Error al inicializar TrOCR: {e}")
            _trocr_processor = None
            _trocr_model = None
    return _trocr_processor, _trocr_model


def extract_text_paddle(image, use_paddle=True):
    """
    Extrae texto de una imagen usando PaddleOCR o Tesseract (fallback).

    Args:
        image: Imagen numpy array (BGR o grayscale)
        use_paddle: Si True, intenta usar PaddleOCR primero

    Returns:
        tuple: (texto_extraido, confianza_promedio, metodo_usado)
    """
    # Intentar PaddleOCR primero
    if use_paddle:
        ocr_engine = get_paddle_ocr()
        if ocr_engine is not None:
            try:
                # PaddleOCR espera imagen en BGR o grayscale
                result = ocr_engine.ocr(image, cls=True)

                if result and result[0]:
                    # Formato: [[[bbox], (text, confidence)], ...]
                    texts = []
                    confidences = []

                    for line in result[0]:
                        text = line[1][0]  # Texto
                        conf = line[1][1]  # Confianza
                        texts.append(text)
                        confidences.append(conf * 100)  # Convertir a porcentaje

                    full_text = '\n'.join(texts)
                    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

                    return full_text, avg_confidence, "PaddleOCR"
                else:
                    return "", 0.0, "PaddleOCR (sin texto)"

            except Exception as e:
                print(f"⚠ Error en PaddleOCR: {e}, usando Tesseract...")

    # Fallback a Tesseract
    try:
        # Tesseract requiere imagen en grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        text = pytesseract.image_to_string(gray, config=r'--oem 3 --psm 6 -l spa')

        # Obtener confianza
        data = pytesseract.image_to_data(
            gray,
            config=r'--oem 3 --psm 6 -l spa',
            output_type=pytesseract.Output.DICT
        )
        confidences = [int(conf) for conf in data['conf'] if conf != '-1']
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

        return text, avg_confidence, "Tesseract"

    except Exception as e:
        print(f"✗ Error en Tesseract: {e}")
        return "", 0.0, "Error"


def extract_text_easyocr(image):
    """
    Extrae texto usando EasyOCR

    Args:
        image: Imagen numpy array (BGR o RGB)

    Returns:
        tuple: (texto_extraido, confianza_promedio, metodo_usado)
    """
    ocr_engine = get_easy_ocr()
    if ocr_engine is None:
        return "", 0.0, "EasyOCR (no disponible)"

    try:
        # EasyOCR espera imagen en RGB
        if len(image.shape) == 2:  # Grayscale
            image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 3:  # BGR
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image

        # Realizar OCR con EasyOCR
        results = ocr_engine.readtext(image_rgb, detail=1)

        if results:
            texts = []
            confidences = []

            for (bbox, text, conf) in results:
                texts.append(text)
                confidences.append(conf * 100)  # Convertir a porcentaje

            full_text = '\n'.join(texts)
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

            return full_text, avg_confidence, "EasyOCR"
        else:
            return "", 0.0, "EasyOCR (sin texto)"

    except Exception as e:
        print(f"✗ Error en EasyOCR: {e}")
        return "", 0.0, "EasyOCR (error)"


def extract_text_trocr(image):
    """
    Extrae texto usando TrOCR (Transformer-based OCR)

    Args:
        image: Imagen numpy array (BGR o grayscale)

    Returns:
        tuple: (texto_extraido, confianza_promedio, metodo_usado)
    """
    processor, model = get_trocr()
    if processor is None or model is None:
        return "", 0.0, "TrOCR (no disponible)"

    try:
        # Convertir a PIL Image y luego a RGB
        if len(image.shape) == 2:  # Grayscale
            pil_image = Image.fromarray(image).convert('RGB')
        else:  # BGR
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)

        # Procesar imagen con TrOCR
        pixel_values = processor(pil_image, return_tensors="pt").pixel_values

        # Generar texto
        with torch.no_grad():
            generated_ids = model.generate(pixel_values)

        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        # TrOCR no proporciona confianza directamente, usar valor moderado
        confidence = 75.0  # Valor por defecto conservador

        return text, confidence, "TrOCR"

    except Exception as e:
        print(f"✗ Error en TrOCR: {e}")
        return "", 0.0, "TrOCR (error)"


def extract_text_multi_engine(image, engines=None):
    """
    Extrae texto usando múltiples motores OCR y combina los resultados mediante voting/ensemble.

    Args:
        image: Imagen numpy array (BGR o grayscale)
        engines: Lista de motores a usar ['paddle', 'easy', 'trocr', 'tesseract'].
                 Si None, usa todos los disponibles.

    Returns:
        dict: {
            'text': texto combinado final,
            'confidence': confianza promedio,
            'method': 'Multi-Engine',
            'results': resultados individuales de cada motor,
            'best_engine': motor con mayor confianza
        }
    """
    if engines is None:
        engines = ['paddle', 'easy', 'tesseract']  # TrOCR es más lento, no incluido por defecto

    results = []

    # Ejecutar cada motor OCR
    for engine in engines:
        if engine == 'paddle':
            text, conf, method = extract_text_paddle(image, use_paddle=True)
            if text and conf > 0:
                results.append({'text': text, 'confidence': conf, 'method': method})

        elif engine == 'easy' and EASYOCR_AVAILABLE:
            text, conf, method = extract_text_easyocr(image)
            if text and conf > 0:
                results.append({'text': text, 'confidence': conf, 'method': method})

        elif engine == 'trocr' and TROCR_AVAILABLE:
            text, conf, method = extract_text_trocr(image)
            if text and conf > 0:
                results.append({'text': text, 'confidence': conf, 'method': method})

        elif engine == 'tesseract':
            # Usar Tesseract directamente
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image

            try:
                text = pytesseract.image_to_string(gray, config=r'--oem 3 --psm 6 -l spa')
                data = pytesseract.image_to_data(
                    gray,
                    config=r'--oem 3 --psm 6 -l spa',
                    output_type=pytesseract.Output.DICT
                )
                confidences = [int(conf) for conf in data['conf'] if conf != '-1']
                avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

                if text and avg_confidence > 0:
                    results.append({'text': text, 'confidence': avg_confidence, 'method': 'Tesseract'})
            except Exception as e:
                print(f"✗ Error en Tesseract: {e}")

    if not results:
        return {
            'text': '',
            'confidence': 0.0,
            'method': 'Multi-Engine',
            'results': [],
            'best_engine': None
        }

    # Seleccionar el mejor resultado basado en confianza
    best_result = max(results, key=lambda x: x['confidence'])

    # Combinar textos si hay múltiples resultados con alta confianza (>80%)
    high_conf_results = [r for r in results if r['confidence'] >= 80]

    if len(high_conf_results) > 1:
        # Usar el texto más largo entre los de alta confianza
        combined_text = max(high_conf_results, key=lambda x: len(x['text']))['text']
        avg_conf = sum(r['confidence'] for r in high_conf_results) / len(high_conf_results)
    else:
        combined_text = best_result['text']
        avg_conf = best_result['confidence']

    return {
        'text': combined_text,
        'confidence': avg_conf,
        'method': 'Multi-Engine',
        'results': results,
        'best_engine': best_result['method']
    }


def calculate_sharpness(image):
    """Calcula nitidez usando Laplacian variance"""
    laplacian = cv2.Laplacian(image, cv2.CV_64F)
    return float(laplacian.var())


def calculate_contrast(image):
    """Calcula contraste RMS"""
    return float(image.std())


def get_ocr_confidence(image):
    """Obtiene confianza promedio de Tesseract"""
    try:
        data = pytesseract.image_to_data(image, config=r'--oem 3 --psm 6 -l spa', output_type=pytesseract.Output.DICT)
        confidences = [int(conf) for conf in data['conf'] if conf != '-1']
        if confidences:
            return float(sum(confidences) / len(confidences))
        return 0.0
    except:
        return 0.0


def evaluate_image_quality(image, original=None):
    """Evalúa calidad de imagen con múltiples métricas"""
    sharpness = calculate_sharpness(image)
    contrast = calculate_contrast(image)
    ocr_confidence = get_ocr_confidence(image)

    # Score ponderado (0-100)
    # Normalizar sharpness (típicamente 0-1000)
    sharpness_score = min(sharpness / 10, 100)
    # Normalizar contrast (típicamente 0-100)
    contrast_score = min(contrast, 100)
    # OCR confidence ya está en 0-100

    total_score = (sharpness_score * 0.3 + contrast_score * 0.2 + ocr_confidence * 0.5)

    metrics = {
        "sharpness": float(round(sharpness, 2)),
        "contrast": float(round(contrast, 2)),
        "ocr_confidence": float(round(ocr_confidence, 2)),
        "quality_score": float(round(total_score, 2)),
        "is_good_quality": bool(total_score >= 75)
    }

    # Comparar con original si está disponible
    if original is not None:
        original_score = (
            min(calculate_sharpness(original) / 10, 100) * 0.3 +
            min(calculate_contrast(original), 100) * 0.2 +
            get_ocr_confidence(original) * 0.5
        )
        metrics["improvement"] = float(round(total_score - original_score, 2))
        metrics["improved"] = bool(total_score > original_score)

    return metrics


# ===== FUNCIONES DE PROCESAMIENTO AVANZADO =====

def adaptive_binarization_multi_scale(gray):
    """
    Aplica binarización adaptativa multi-escala combinando Sauvola, Niblack y Otsu.

    Args:
        gray: Imagen en escala de grises

    Returns:
        Imagen binarizada optimizada
    """
    # Asegurar que la imagen esté en uint8
    if gray.dtype != np.uint8:
        gray = (gray * 255).astype(np.uint8) if gray.max() <= 1.0 else gray.astype(np.uint8)

    # Calcular múltiples binarizaciones con diferentes tamaños de ventana
    results = []

    # Sauvola - bueno para documentos con iluminación irregular
    try:
        window_sizes = [15, 25, 35]
        for window_size in window_sizes:
            thresh_sauvola = threshold_sauvola(gray, window_size=window_size, k=0.2)
            binary_sauvola = (gray > thresh_sauvola).astype(np.uint8) * 255
            results.append(binary_sauvola)
    except Exception as e:
        print(f"⚠ Error en Sauvola: {e}")

    # Niblack - bueno para documentos con bajo contraste
    try:
        window_sizes = [15, 25]
        for window_size in window_sizes:
            thresh_niblack = threshold_niblack(gray, window_size=window_size, k=0.2)
            binary_niblack = (gray > thresh_niblack).astype(np.uint8) * 255
            results.append(binary_niblack)
    except Exception as e:
        print(f"⚠ Error en Niblack: {e}")

    # Otsu adaptativo con CLAHE previo
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        _, binary_otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        results.append(binary_otsu)
    except Exception as e:
        print(f"⚠ Error en Otsu adaptativo: {e}")

    # Adaptive Gaussian
    try:
        binary_adaptive = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        results.append(binary_adaptive)
    except Exception as e:
        print(f"⚠ Error en Adaptive Gaussian: {e}")

    if not results:
        # Fallback a Otsu simple
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    # Combinar resultados mediante voting
    # Cada píxel es blanco si la mayoría de los métodos lo clasificaron como blanco
    stacked = np.stack(results, axis=0)
    voting_result = np.median(stacked, axis=0).astype(np.uint8)

    return voting_result


def dewarp_image(image):
    """
    Corrige distorsión y curvatura en documentos usando detección de bordes.

    Args:
        image: Imagen en escala de grises o BGR

    Returns:
        Imagen corregida
    """
    try:
        # Convertir a grayscale si es necesario
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Detectar bordes
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)

        # Detectar líneas usando Hough Transform
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100,
                                minLineLength=100, maxLineGap=10)

        if lines is None or len(lines) < 4:
            # No hay suficientes líneas para corrección
            return image

        # Calcular ángulo promedio de las líneas
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            # Normalizar ángulo a rango [-45, 45]
            if angle < -45:
                angle += 90
            elif angle > 45:
                angle -= 90
            angles.append(angle)

        # Usar mediana para robustez
        median_angle = np.median(angles)

        # Solo corregir si el ángulo es significativo (> 0.5 grados)
        if abs(median_angle) > 0.5:
            # Rotar imagen
            h, w = gray.shape if len(gray.shape) == 2 else image.shape[:2]
            center = (w // 2, h // 2)
            rotation_matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)

            if len(image.shape) == 3:
                corrected = cv2.warpAffine(image, rotation_matrix, (w, h),
                                          flags=cv2.INTER_CUBIC,
                                          borderMode=cv2.BORDER_REPLICATE)
            else:
                corrected = cv2.warpAffine(gray, rotation_matrix, (w, h),
                                          flags=cv2.INTER_CUBIC,
                                          borderMode=cv2.BORDER_REPLICATE)

            return corrected

        return image

    except Exception as e:
        print(f"⚠ Error en dewarp: {e}")
        return image


def correct_perspective(image):
    """
    Corrige perspectiva de documentos detectando los 4 bordes del documento.

    Args:
        image: Imagen en BGR o grayscale

    Returns:
        Imagen con perspectiva corregida
    """
    try:
        # Convertir a grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            original = image.copy()
        else:
            gray = image.copy()
            original = image.copy()

        # Aplicar blur y detectar bordes
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)

        # Dilatar para conectar bordes
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=1)

        # Encontrar contornos
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return image

        # Encontrar el contorno más grande (asumiendo que es el documento)
        largest_contour = max(contours, key=cv2.contourArea)

        # Aproximar contorno a polígono
        epsilon = 0.02 * cv2.arcLength(largest_contour, True)
        approx = cv2.approxPolyDP(largest_contour, epsilon, True)

        # Si tenemos un cuadrilátero, aplicar transformación de perspectiva
        if len(approx) == 4:
            # Ordenar puntos: [top-left, top-right, bottom-right, bottom-left]
            pts = approx.reshape(4, 2)
            rect = np.zeros((4, 2), dtype=np.float32)

            # Suma y diferencia para identificar esquinas
            s = pts.sum(axis=1)
            rect[0] = pts[np.argmin(s)]  # top-left
            rect[2] = pts[np.argmax(s)]  # bottom-right

            diff = np.diff(pts, axis=1)
            rect[1] = pts[np.argmin(diff)]  # top-right
            rect[3] = pts[np.argmax(diff)]  # bottom-left

            # Calcular dimensiones del documento destino
            width_a = np.linalg.norm(rect[0] - rect[1])
            width_b = np.linalg.norm(rect[2] - rect[3])
            max_width = int(max(width_a, width_b))

            height_a = np.linalg.norm(rect[0] - rect[3])
            height_b = np.linalg.norm(rect[1] - rect[2])
            max_height = int(max(height_a, height_b))

            # Puntos destino
            dst = np.array([
                [0, 0],
                [max_width - 1, 0],
                [max_width - 1, max_height - 1],
                [0, max_height - 1]
            ], dtype=np.float32)

            # Aplicar transformación de perspectiva
            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(original, M, (max_width, max_height))

            return warped

        return image

    except Exception as e:
        print(f"⚠ Error en correct_perspective: {e}")
        return image


def enhance_resolution(image, scale=2):
    """
    Mejora la resolución de la imagen usando técnicas de super-resolution ligeras.

    Args:
        image: Imagen en grayscale o BGR
        scale: Factor de escala (default: 2)

    Returns:
        Imagen con resolución mejorada
    """
    try:
        h, w = image.shape[:2]

        # Usar interpolación bicúbica con filtro de Lanczos para mejor calidad
        upscaled = cv2.resize(image, (w * scale, h * scale), interpolation=cv2.INTER_LANCZOS4)

        # Aplicar unsharp mask para mejorar detalles
        gaussian = cv2.GaussianBlur(upscaled, (0, 0), 2.0)
        unsharp_mask = cv2.addWeighted(upscaled, 1.5, gaussian, -0.5, 0)

        # Aplicar ligero denoising
        if len(unsharp_mask.shape) == 2:
            denoised = cv2.fastNlMeansDenoising(unsharp_mask, h=3)
        else:
            denoised = cv2.fastNlMeansDenoisingColored(unsharp_mask, h=3)

        return denoised

    except Exception as e:
        print(f"⚠ Error en enhance_resolution: {e}")
        return image


def detect_and_rotate_text(image):
    """
    Detecta la orientación del texto y rota la imagen si es necesario.

    Args:
        image: Imagen en grayscale o BGR

    Returns:
        tuple: (imagen rotada, ángulo de rotación aplicado)
    """
    try:
        # Probar múltiples orientaciones
        angles = [0, 90, 180, 270]
        best_confidence = 0
        best_angle = 0
        best_text = ""

        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        for angle in angles:
            # Rotar imagen
            if angle == 0:
                rotated = gray
            elif angle == 90:
                rotated = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
            elif angle == 180:
                rotated = cv2.rotate(gray, cv2.ROTATE_180)
            else:  # 270
                rotated = cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE)

            # Intentar OCR rápido con Tesseract
            try:
                data = pytesseract.image_to_data(
                    rotated,
                    config=r'--oem 3 --psm 6 -l spa',
                    output_type=pytesseract.Output.DICT
                )
                confidences = [int(conf) for conf in data['conf'] if conf != '-1' and int(conf) > 0]

                if confidences:
                    avg_conf = sum(confidences) / len(confidences)
                    if avg_conf > best_confidence:
                        best_confidence = avg_conf
                        best_angle = angle
            except:
                pass

        # Aplicar la mejor rotación
        if best_angle == 0:
            return image, 0
        elif best_angle == 90:
            rotated_image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        elif best_angle == 180:
            rotated_image = cv2.rotate(image, cv2.ROTATE_180)
        else:  # 270
            rotated_image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)

        return rotated_image, best_angle

    except Exception as e:
        print(f"⚠ Error en detect_and_rotate_text: {e}")
        return image, 0


def preprocess_image_advanced(image, enhance_quality=True):
    """
    Preprocesamiento avanzado de imagen combinando múltiples técnicas.

    Args:
        image: Imagen en BGR o grayscale
        enhance_quality: Si True, aplica mejoras de calidad adicionales

    Returns:
        Imagen preprocesada
    """
    try:
        # 1. Corrección de perspectiva
        corrected = correct_perspective(image)

        # 2. Dewarping (corrección de rotación menor)
        dewarped = dewarp_image(corrected)

        # 3. Detección y corrección de orientación
        oriented, angle = detect_and_rotate_text(dewarped)
        if angle != 0:
            print(f"✓ Imagen rotada {angle}° para mejor legibilidad")

        # 4. Mejora de resolución si la imagen es pequeña
        if enhance_quality:
            h, w = oriented.shape[:2]
            if h < 1500 or w < 1500:
                oriented = enhance_resolution(oriented, scale=2)
                print(f"✓ Resolución mejorada a {oriented.shape[:2]}")

        # 5. Convertir a grayscale si es necesario
        if len(oriented.shape) == 3:
            gray = cv2.cvtColor(oriented, cv2.COLOR_BGR2GRAY)
        else:
            gray = oriented

        # 6. Binarización adaptativa multi-escala
        binary = adaptive_binarization_multi_scale(gray)

        return binary

    except Exception as e:
        print(f"⚠ Error en preprocess_image_advanced: {e}")
        # Fallback a procesamiento simple
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        return gray


# ===== FIN DE FUNCIONES DE PROCESAMIENTO AVANZADO =====


# ===== FUNCIONES DE VALIDACIÓN Y CORRECCIÓN DE TEXTO =====

def validate_clabe(text):
    """
    Valida y extrae números CLABE (18 dígitos) del texto.

    Returns:
        List of CLABE numbers found
    """
    # CLABE son 18 dígitos
    clabe_pattern = r'\b\d{18}\b'
    clabes = re.findall(clabe_pattern, text)
    return clabes


def validate_rfc(text):
    """
    Valida y extrae RFCs del texto.
    Formatos: AAAA######XXX (persona moral) o AAAA######XXX# (persona física)

    Returns:
        List of RFCs found
    """
    # RFC: 3-4 letras + 6 dígitos (fecha) + 3 caracteres alfanuméricos
    rfc_pattern = r'\b[A-ZÑ&]{3,4}\d{6}[A-Z0-9]{3}\b'
    rfcs = re.findall(rfc_pattern, text.upper())
    return rfcs


def extract_amounts(text):
    """
    Extrae cantidades monetarias del texto.

    Returns:
        List of amounts found with their original format
    """
    # Patrones para detectar montos
    patterns = [
        r'\$\s*[\d,]+\.?\d*',  # $1,234.56
        r'[\d,]+\.?\d*\s*(?:MXN|USD|EUR|pesos?)',  # 1,234.56 MXN
        r'(?:Total|Saldo|Monto|Cargo|Abono)[\s:]*\$?\s*[\d,]+\.?\d*',  # Total: $1,234.56
    ]

    amounts = []
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        amounts.extend(matches)

    return amounts


def extract_dates(text):
    """
    Extrae fechas del texto en múltiples formatos.

    Returns:
        List of dates found
    """
    date_patterns = [
        r'\d{1,2}[-/]\d{1,2}[-/]\d{2,4}',  # DD-MM-YYYY or DD/MM/YYYY
        r'\d{2,4}[-/]\d{1,2}[-/]\d{1,2}',  # YYYY-MM-DD
        r'\d{1,2}\s+(?:de\s+)?(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)\s+(?:de\s+)?\d{2,4}',  # 15 de enero de 2024
    ]

    dates = []
    for pattern in date_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        dates.extend(matches)

    return dates


def correct_common_ocr_errors(text):
    """
    Corrige errores comunes de OCR en español.

    Returns:
        Corrected text
    """
    # Diccionario de correcciones comunes en OCR
    corrections = {
        # Números confundidos con letras
        r'\bO\b': '0',  # O → 0
        r'\bl\b': '1',  # l → 1 (en contexto numérico)
        r'\bS\b': '5',  # S → 5

        # Letras comunes mal reconocidas
        r'\brn\b': 'm',  # rn → m
        r'\bvv\b': 'w',  # vv → w
        r'\bcl\b': 'd',  # cl → d

        # Palabras comunes en documentos bancarios
        r'\bCUENTA\s+C0RRIENTE\b': 'CUENTA CORRIENTE',
        r'\bSALD0\b': 'SALDO',
        r'\bT0TAL\b': 'TOTAL',
        r'\bFECHA\b': 'FECHA',
        r'\bC0NCEPTO\b': 'CONCEPTO',
        r'\bMONT0\b': 'MONTO',
        r'\bCARG0\b': 'CARGO',
        r'\bAB0NO\b': 'ABONO',
        r'\bDEP0SITO\b': 'DEPOSITO',
        r'\bRETIR0\b': 'RETIRO',
    }

    corrected_text = text
    for pattern, replacement in corrections.items():
        corrected_text = re.sub(pattern, replacement, corrected_text, flags=re.IGNORECASE)

    return corrected_text


def fuzzy_match_banking_terms(text):
    """
    Realiza coincidencia difusa (fuzzy matching) de términos bancarios comunes.

    Returns:
        Text with corrected banking terms
    """
    banking_terms = [
        'CUENTA', 'SALDO', 'TOTAL', 'FECHA', 'CONCEPTO', 'MONTO',
        'CARGO', 'ABONO', 'DEPOSITO', 'RETIRO', 'TRANSFERENCIA',
        'BANCO', 'SUCURSAL', 'CLABE', 'TARJETA', 'CREDITO', 'DEBITO',
        'COMISION', 'INTERES', 'MOVIMIENTOS', 'PERIODO'
    ]

    words = text.split()
    corrected_words = []

    for word in words:
        # Si la palabra ya es correcta, mantenerla
        if word.upper() in banking_terms:
            corrected_words.append(word)
            continue

        # Buscar coincidencia difusa solo para palabras que podrían ser términos bancarios
        if len(word) > 4:  # Solo palabras de más de 4 caracteres
            best_match = None
            best_similarity = 0

            for term in banking_terms:
                # Usar distancia de Levenshtein normalizada
                similarity = 1 - (textdistance.levenshtein.normalized_distance(word.upper(), term))

                # Si la similitud es muy alta (>0.8), considerar coincidencia
                if similarity > 0.8 and similarity > best_similarity:
                    best_similarity = similarity
                    best_match = term

            if best_match and best_similarity > 0.85:
                corrected_words.append(best_match)
            else:
                corrected_words.append(word)
        else:
            corrected_words.append(word)

    return ' '.join(corrected_words)


def post_process_ocr_text(text, apply_fuzzy_match=True):
    """
    Post-procesa texto de OCR aplicando correcciones y validaciones.

    Args:
        text: Texto extraído por OCR
        apply_fuzzy_match: Si True, aplica fuzzy matching de términos bancarios

    Returns:
        dict: {
            'corrected_text': texto corregido,
            'clabes': list of CLABEs found,
            'rfcs': list of RFCs found,
            'amounts': list of amounts found,
            'dates': list of dates found
        }
    """
    # 1. Correcciones básicas de OCR
    corrected = correct_common_ocr_errors(text)

    # 2. Fuzzy matching de términos bancarios
    if apply_fuzzy_match:
        corrected = fuzzy_match_banking_terms(corrected)

    # 3. Extraer patrones específicos
    clabes = validate_clabe(corrected)
    rfcs = validate_rfc(corrected)
    amounts = extract_amounts(corrected)
    dates = extract_dates(corrected)

    return {
        'corrected_text': corrected,
        'clabes': clabes,
        'rfcs': rfcs,
        'amounts': amounts,
        'dates': dates,
        'has_clabe': len(clabes) > 0,
        'has_rfc': len(rfcs) > 0,
        'has_amounts': len(amounts) > 0,
        'has_dates': len(dates) > 0
    }


def detect_document_type(text):
    """
    Detecta el tipo de documento bancario basándose en palabras clave.

    Returns:
        str: Tipo de documento detectado
    """
    text_upper = text.upper()

    if 'ESTADO DE CUENTA' in text_upper or 'ESTADO CUENTA' in text_upper:
        return 'estado_cuenta'
    elif 'COMPROBANTE' in text_upper and 'PAGO' in text_upper:
        return 'comprobante_pago'
    elif 'TRANSFERENCIA' in text_upper:
        return 'comprobante_transferencia'
    elif 'FACTURA' in text_upper:
        return 'factura'
    elif 'RECIBO' in text_upper:
        return 'recibo'
    elif any(keyword in text_upper for keyword in ['MOVIMIENTOS', 'CARGO', 'ABONO', 'SALDO']):
        return 'movimientos_bancarios'
    else:
        return 'desconocido'


def validate_banking_document_completeness(extracted_data):
    """
    Valida si un documento bancario tiene todos los campos esperados.

    Args:
        extracted_data: Dict con datos extraídos (del post_process_ocr_text)

    Returns:
        dict: {
            'is_complete': bool,
            'missing_fields': list,
            'confidence_score': float (0-100)
        }
    """
    required_fields = {
        'has_dates': 'Fecha',
        'has_amounts': 'Montos',
    }

    optional_fields = {
        'has_clabe': 'CLABE',
        'has_rfc': 'RFC'
    }

    missing = []
    present = 0
    total = len(required_fields)

    # Verificar campos requeridos
    for field, name in required_fields.items():
        if not extracted_data.get(field, False):
            missing.append(name)
        else:
            present += 1

    # Campos opcionales suman a la confianza pero no son requeridos
    optional_present = sum(1 for field in optional_fields if extracted_data.get(field, False))

    # Calcular score de confianza
    base_confidence = (present / total) * 70 if total > 0 else 0
    optional_bonus = (optional_present / len(optional_fields)) * 30

    confidence_score = min(base_confidence + optional_bonus, 100)

    return {
        'is_complete': len(missing) == 0,
        'missing_fields': missing,
        'confidence_score': confidence_score,
        'required_fields_present': present,
        'optional_fields_present': optional_present
    }


# ===== FIN DE FUNCIONES DE VALIDACIÓN Y CORRECCIÓN =====


def method1_aggressive(gray):
    """Método 1: Procesamiento agresivo con mejora de brillo y texto negro"""
    # Aplicar mejora de brillo y texto negro PRIMERO
    enhanced_input = enhance_brightness_and_text(gray)
    
    # Upscale
    height, width = enhanced_input.shape
    if height < 1500 or width < 1500:
        scale = max(2000 / height, 2000 / width)
        enhanced_input = cv2.resize(enhanced_input, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Sharpen fuerte
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(enhanced_input, -1, kernel)

    # Eliminar sombras (menos agresivo ya que ya mejoramos el brillo)
    dilated = cv2.dilate(sharpened, np.ones((12, 12), np.uint8))
    bg = cv2.medianBlur(dilated, 19)
    diff = cv2.absdiff(sharpened, bg)
    norm = cv2.normalize(diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    # CLAHE menos agresivo porque ya aplicamos mejora
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(norm)

    # Denoise
    denoised = cv2.fastNlMeansDenoising(enhanced, h=8)

    # Otsu con ajuste para texto más negro
    _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)

    return binary


def method2_adaptive(gray):
    """Método 2: Binarización adaptativa suave"""
    # Upscale
    height, width = gray.shape
    if height < 1500 or width < 1500:
        scale = max(2000 / height, 2000 / width)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Denoise primero
    denoised = cv2.fastNlMeansDenoising(gray, h=10)

    # CLAHE moderado
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # Sharpen
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)

    # Adaptive threshold
    binary = cv2.adaptiveThreshold(
        sharpened, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21, 10
    )

    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)

    # Morfología
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    return binary


def method3_unsharp_mask(gray):
    """Método 3: Unsharp masking para desblur"""
    # Auto-crop y upscale agresivo
    gray = auto_crop_borders(gray)
    gray = aggressive_upscale(gray, target_size=3500)

    # Unsharp mask
    gaussian = cv2.GaussianBlur(gray, (0, 0), 2.0)
    unsharp = cv2.addWeighted(gray, 2.0, gaussian, -1.0, 0)

    # Eliminar sombras
    kernel = np.ones((25, 25), np.uint8)
    bg = cv2.morphologyEx(unsharp, cv2.MORPH_DILATE, kernel)
    bg = cv2.medianBlur(bg, 25)
    diff = cv2.absdiff(unsharp, bg)
    norm = cv2.normalize(diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(norm)

    # Bilateral filter
    filtered = cv2.bilateralFilter(enhanced, 9, 75, 75)

    # Otsu
    _, binary = cv2.threshold(filtered, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)

    return binary


def method4_sauvola(gray):
    """Método 4: Sauvola binarization (mejor para documentos degradados)"""
    # Auto-crop y upscale agresivo
    gray = auto_crop_borders(gray)
    gray = aggressive_upscale(gray, target_size=3500)

    # Sharpen
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(gray, -1, kernel)

    # Denoise
    denoised = cv2.fastNlMeansDenoising(sharpened, h=10)

    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # Niblack/Sauvola-like adaptive threshold
    window_size = 25
    k = 0.2

    # Calcular media y desviación local
    mean = cv2.boxFilter(enhanced, cv2.CV_32F, (window_size, window_size))
    sqmean = cv2.boxFilter(enhanced.astype(np.float32)**2, cv2.CV_32F, (window_size, window_size))
    variance = sqmean - mean**2
    stddev = np.sqrt(np.maximum(variance, 0))

    threshold = mean * (1 + k * ((stddev / 128) - 1))
    binary = (enhanced > threshold).astype(np.uint8) * 255

    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)

    # Limpieza
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    return binary


def method5_wiener_deconvolution(gray):
    """Método 5: Deconvolución Wiener para desblur intenso"""
    height, width = gray.shape
    if height < 1500 or width < 1500:
        scale = max(2000 / height, 2000 / width)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Sharpen muy agresivo
    kernel = np.array([[-2, -2, -2], [-2, 17, -2], [-2, -2, -2]])
    sharpened = cv2.filter2D(gray, -1, kernel)

    # CLAHE super agresivo
    clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(sharpened)

    # Eliminar sombras
    kernel = np.ones((20, 20), np.uint8)
    bg = cv2.morphologyEx(enhanced, cv2.MORPH_DILATE, kernel)
    bg = cv2.GaussianBlur(bg, (31, 31), 0)
    diff = cv2.absdiff(enhanced, bg)
    norm = cv2.normalize(diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    # Otsu con morfología
    _, binary = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)

    # Limpieza agresiva
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)

    return binary


def method6_multi_scale(gray):
    """Método 6: Procesamiento multi-escala"""
    height, width = gray.shape
    if height < 1500 or width < 1500:
        scale = max(2500 / height, 2500 / width)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)

    # Denoise con bilateral
    denoised = cv2.bilateralFilter(gray, 11, 100, 100)

    # CLAHE por bloques
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(6, 6))
    enhanced = clahe.apply(denoised)

    # Sharpen
    laplacian = cv2.Laplacian(enhanced, cv2.CV_64F)
    sharpened = cv2.convertScaleAbs(enhanced - 0.3 * laplacian)

    # Eliminar sombras
    dilated = cv2.dilate(sharpened, np.ones((20, 20), np.uint8))
    bg = cv2.medianBlur(dilated, 31)
    diff = cv2.absdiff(sharpened, bg)
    norm = cv2.normalize(diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    # Threshold adaptativo con ventana grande
    binary = cv2.adaptiveThreshold(
        norm, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31, 8
    )

    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)

    return binary


def method7_morphological(gray):
    """Método 7: Morfológico intenso para documentos muy degradados"""
    height, width = gray.shape
    if height < 1500 or width < 1500:
        scale = max(2000 / height, 2000 / width)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Top-hat para eliminar fondo no uniforme
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)

    # Combinar con original
    enhanced = cv2.add(gray, tophat)

    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(enhanced)

    # Sharpen
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)

    # Denoise
    denoised = cv2.fastNlMeansDenoising(sharpened, h=12)

    # Otsu
    _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)

    # Morfología de cierre
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    return binary


def method8_high_brightness_contrast(gray):
    """Método 8: Para imágenes claras con bajo contraste - con mejora de brillo y texto negro"""
    # Aplicar mejora de brillo y texto negro PRIMERO
    enhanced_input = enhance_brightness_and_text(gray)
    
    height, width = enhanced_input.shape
    if height < 1800 or width < 1800:
        scale = max(2200 / height, 2200 / width)
        enhanced_input = cv2.resize(enhanced_input, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)

    # Para imágenes ya claras, aumentar más el contraste local
    # CLAHE muy agresivo para texto más negro
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(enhanced_input)

    # Sharpen específico para texto negro
    kernel = np.array([[-2, -2, -2], [-2, 17, -2], [-2, -2, -2]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

    # Threshold adaptativo para mejor separación texto/fondo
    threshold_value = np.percentile(sharpened, 45)  # Más agresivo para texto negro
    _, binary = cv2.threshold(sharpened, threshold_value, 255, cv2.THRESH_BINARY)

    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)

    # Morfología para reforzar texto
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 1))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    return binary


def method9_edge_enhancement(gray):
    """Método 9: Realce de bordes para texto poco definido"""
    height, width = gray.shape
    if height < 1800 or width < 1800:
        scale = max(2200 / height, 2200 / width)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Detectar bordes con Canny
    edges = cv2.Canny(gray, 50, 150)

    # Dilatar bordes para crear máscara de texto
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    edges_dilated = cv2.dilate(edges, kernel, iterations=1)

    # Aplicar CLAHE
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Combinar con bordes detectados
    combined = cv2.addWeighted(enhanced, 0.7, edges_dilated, 0.3, 0)

    # Sharpen
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    sharpened = cv2.filter2D(combined, -1, kernel)

    # Threshold adaptativo
    binary = cv2.adaptiveThreshold(
        sharpened, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        25, 5
    )

    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)

    return binary


def enhance_brightness_and_text(gray):
    """Mejora específica: aumenta brillo y hace las letras más negras"""
    # Aumentar brillo de manera inteligente
    # Convertir a float para evitar overflow
    bright = gray.astype(np.float32)
    
    # Aumentar brillo selectivamente (más en áreas oscuras)
    # Usar una función gamma inversa para aumentar brillo en shadows/midtones
    normalized = bright / 255.0
    gamma_bright = np.power(normalized, 0.7)  # Gamma < 1 aumenta brillo
    bright_enhanced = (gamma_bright * 255).astype(np.uint8)
    
    # Aumentar contraste para hacer texto más negro
    # CLAHE para contraste local adaptativo
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    contrast_enhanced = clahe.apply(bright_enhanced)
    
    # Sharpening para definir mejor las letras
    kernel_sharpen = np.array([[-1, -1, -1],
                              [-1,  9, -1],
                              [-1, -1, -1]])
    sharpened = cv2.filter2D(contrast_enhanced, -1, kernel_sharpen)
    
    # Ajuste final de brillo y contraste
    # Usar convertScaleAbs para control fino
    final = cv2.convertScaleAbs(sharpened, alpha=1.1, beta=15)  # alpha=contraste, beta=brillo
    
    return final


def method10_gamma_correction(gray):
    """Método 10: Corrección gamma para mejorar contraste de texto"""
    # Auto-crop y upscale agresivo
    gray = auto_crop_borders(gray)
    gray = aggressive_upscale(gray, target_size=3500)

    # Detectar texto débil
    weak_text_mask = detect_weak_text_regions(gray)

    # Contraste adaptativo MÁS AGRESIVO
    clahe_light = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(16, 16))
    clahe_aggressive = cv2.createCLAHE(clipLimit=8.0, tileGridSize=(4, 4))

    enhanced_light = clahe_light.apply(gray)
    enhanced_aggressive = clahe_aggressive.apply(gray)

    mask_normalized = weak_text_mask.astype(float) / 255.0
    enhanced = (enhanced_light * (1 - mask_normalized) + enhanced_aggressive * mask_normalized).astype(np.uint8)

    # Gamma correction MÁS agresivo
    gamma = 0.60
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in range(256)]).astype("uint8")
    gamma_corrected = cv2.LUT(enhanced, table)

    # Sharpen agresivo
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    sharpened = cv2.filter2D(gamma_corrected, -1, kernel)
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

    # Denoise ligero
    denoised = cv2.fastNlMeansDenoising(sharpened, h=4)

    # Multi-threshold híbrido
    # 1. Otsu
    _, otsu = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 2. Percentil bajo (para texto gris)
    threshold_low = np.percentile(denoised, 42)
    _, percentile = cv2.threshold(denoised, threshold_low, 255, cv2.THRESH_BINARY)

    # 3. Combinar con OR (incluir todo el texto detectado)
    binary = cv2.bitwise_or(otsu, percentile)

    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)

    # Morfología mínima
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    return binary


def darken_text_5_percent(gray):
    """
    Oscurece el texto de la imagen en un 5% para mejorar legibilidad.

    Esta función identifica píxeles que probablemente son texto (valores oscuros)
    y los oscurece ligeramente, mientras preserva el fondo claro.

    Args:
        gray: Imagen en escala de grises (numpy array)

    Returns:
        Imagen con texto oscurecido en 5%
    """
    # Crear copia para no modificar original
    result = gray.copy().astype(np.float32)

    # Identificar píxeles de texto (valores oscuros < 127)
    # En escala de grises, 0 es negro (texto) y 255 es blanco (fondo)
    text_mask = gray < 127

    # Oscurecer texto en 5% (multiplicar por 0.95)
    # Esto reduce el valor del píxel, haciéndolo más oscuro
    result[text_mask] = result[text_mask] * 0.95

    # Asegurar que los valores estén en rango válido [0, 255]
    result = np.clip(result, 0, 255)

    # Convertir de vuelta a uint8
    result = result.astype(np.uint8)

    return result


def apply_black_tone_to_text(gray):
    """
    Aplica un tono negro agresivo al texto para mejorar detección OCR.

    Esta función es más agresiva que darken_text_5_percent y se usa
    específicamente cuando se requiere máxima legibilidad para OCR de keywords.

    Proceso:
    1. Identifica píxeles de texto mediante threshold adaptativo
    2. Oscurece agresivamente el texto (20-30%)
    3. Aumenta contraste entre texto y fondo
    4. Aplica morfología para reforzar bordes de texto

    Args:
        gray: Imagen en escala de grises (numpy array)

    Returns:
        Imagen con texto en tono negro fuerte para mejor OCR
    """
    # Crear copia
    result = gray.copy()

    # Paso 1: Usar threshold adaptativo para identificar texto con precisión
    # Esto es más preciso que simplemente usar valor < 127
    text_binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 5
    )

    # text_binary ahora tiene el texto en blanco (255) y fondo en negro (0)
    text_mask = text_binary > 0

    # Paso 2: Convertir a float para operaciones
    result = result.astype(np.float32)

    # Paso 3: Oscurecer texto agresivamente (25% más oscuro)
    # Reducir valores de píxeles de texto en un 25%
    result[text_mask] = result[text_mask] * 0.75

    # Paso 4: Aumentar contraste del fondo (hacerlo más blanco)
    background_mask = ~text_mask
    result[background_mask] = result[background_mask] * 1.05
    result[background_mask] = np.minimum(result[background_mask], 255)

    # Paso 5: Asegurar valores en rango válido
    result = np.clip(result, 0, 255).astype(np.uint8)

    # Paso 6: Aplicar morfología ligera para reforzar bordes de texto
    # Esto ayuda a que las letras sean más sólidas
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))

    # Dilatar ligeramente el texto (solo 1 iteración)
    result_inv = cv2.bitwise_not(result)
    result_inv = cv2.dilate(result_inv, kernel, iterations=1)
    result = cv2.bitwise_not(result_inv)

    return result


def apply_aggressive_black_tone(gray):
    """
    Aplica un tono negro MUY AGRESIVO (35%) específicamente para cabeceros de tabla.

    Esta función es más agresiva que apply_black_tone_to_text (25%) y se usa
    específicamente para mejorar la detección de PERCEPCIONES y DEDUCCIONES.

    Proceso:
    1. Identifica píxeles de texto con threshold más sensible
    2. Oscurece MUY agresivamente el texto (35% más oscuro)
    3. Aumenta contraste del fondo significativamente
    4. Aplica morfología más fuerte para reforzar bordes
    5. Sharpening adicional para definir mejor las letras

    Args:
        gray: Imagen en escala de grises (numpy array)

    Returns:
        Imagen con texto en tono negro MUY fuerte para detectar cabeceros
    """
    # Crear copia
    result = gray.copy()

    # Paso 1: Threshold adaptativo más sensible para cabeceros
    text_binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 3  # C=3 más sensible que C=5
    )

    text_mask = text_binary > 0

    # Paso 2: Convertir a float
    result = result.astype(np.float32)

    # Paso 3: Oscurecer texto MUY agresivamente (35% más oscuro)
    result[text_mask] = result[text_mask] * 0.65  # 0.65 = 35% más oscuro

    # Paso 4: Aumentar contraste del fondo significativamente
    background_mask = ~text_mask
    result[background_mask] = result[background_mask] * 1.10  # +10% brillo
    result[background_mask] = np.minimum(result[background_mask], 255)

    # Paso 5: Asegurar valores en rango válido
    result = np.clip(result, 0, 255).astype(np.uint8)

    # Paso 6: Sharpening para definir mejor las letras
    kernel_sharpen = np.array([
        [-1, -1, -1],
        [-1,  9, -1],
        [-1, -1, -1]
    ])
    result = cv2.filter2D(result, -1, kernel_sharpen)
    result = np.clip(result, 0, 255).astype(np.uint8)

    # Paso 7: Morfología más fuerte para reforzar texto
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))  # Kernel más grande

    # Dilatar el texto (2 iteraciones)
    result_inv = cv2.bitwise_not(result)
    result_inv = cv2.dilate(result_inv, kernel, iterations=2)
    result = cv2.bitwise_not(result_inv)

    return result


def method11_banking_documents(gray):
    """Método 11: Específico para documentos bancarios BBVA con brillo y texto negro optimizado"""
    # Aplicar mejora de brillo y texto negro PRIMERO
    enhanced_input = enhance_brightness_and_text(gray)
    
    # Upscale más conservador para documentos bancarios
    height, width = enhanced_input.shape
    if height < 1200 or width < 1200:
        scale = max(1800 / height, 1800 / width)
        enhanced_input = cv2.resize(enhanced_input, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    
    # Mejora específica para tablas bancarias
    # Detectar líneas horizontales y verticales (bordes de tabla)
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
    
    horizontal_lines = cv2.morphologyEx(enhanced_input, cv2.MORPH_OPEN, horizontal_kernel)
    vertical_lines = cv2.morphologyEx(enhanced_input, cv2.MORPH_OPEN, vertical_kernel)
    
    # Combinar líneas para reforzar estructura de tabla
    table_structure = cv2.add(horizontal_lines, vertical_lines)
    
    # Combinar con imagen original para mantener texto
    enhanced_with_structure = cv2.addWeighted(enhanced_input, 0.8, table_structure, 0.2, 0)
    
    # CLAHE específico para texto bancario (números, letras)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))
    contrast_enhanced = clahe.apply(enhanced_with_structure)
    
    # Sharpening específico para números y texto pequeño
    kernel_numbers = np.array([[0, -1, 0],
                              [-1, 5, -1],
                              [0, -1, 0]])
    sharpened = cv2.filter2D(contrast_enhanced, -1, kernel_numbers)
    
    # Threshold adaptativo múltiple para capturar todo el texto
    # Método 1: Otsu estándar
    _, binary_otsu = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Método 2: Threshold conservador para texto gris claro
    threshold_conservative = np.percentile(sharpened, 40)
    _, binary_conservative = cv2.threshold(sharpened, threshold_conservative, 255, cv2.THRESH_BINARY)
    
    # Combinar ambos métodos
    binary = cv2.bitwise_or(binary_otsu, binary_conservative)
    
    # Verificar orientación
    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)
    
    # Morfología específica para preservar texto bancario
    # Kernel horizontal para preservar números largos (como CLABE)
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_h, iterations=1)
    
    # Kernel pequeño para limpiar ruido sin perder texto pequeño
    kernel_clean = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_clean, iterations=1)
    
    return binary


def process_by_tiles(gray, tile_method_func, tile_size=500):
    """Divide imagen en tiles, procesa cada uno y recombina"""
    height, width = gray.shape

    # Si la imagen es muy pequeña, no dividir
    if height < tile_size or width < tile_size:
        return tile_method_func(gray)

    # Calcular número de tiles
    n_rows = max(2, height // tile_size)
    n_cols = max(2, width // tile_size)

    tile_h = height // n_rows
    tile_w = width // n_cols

    # Procesar cada tile
    processed_tiles = []
    for i in range(n_rows):
        row_tiles = []
        for j in range(n_cols):
            y1 = i * tile_h
            y2 = (i + 1) * tile_h if i < n_rows - 1 else height
            x1 = j * tile_w
            x2 = (j + 1) * tile_w if j < n_cols - 1 else width

            tile = gray[y1:y2, x1:x2].copy()

            # Procesar tile
            processed_tile = tile_method_func(tile)

            row_tiles.append(processed_tile)

        # Combinar tiles horizontalmente
        row_combined = np.hstack(row_tiles)
        processed_tiles.append(row_combined)

    # Combinar todas las filas verticalmente
    result = np.vstack(processed_tiles)

    return result


def histogram_matching(source, reference):
    """Iguala histograma de source al de reference para matching de colores"""
    # Calcular CDFs
    source_values, source_counts = np.unique(source.ravel(), return_counts=True)
    reference_values, reference_counts = np.unique(reference.ravel(), return_counts=True)

    source_cdf = np.cumsum(source_counts).astype(np.float64)
    source_cdf /= source_cdf[-1]

    reference_cdf = np.cumsum(reference_counts).astype(np.float64)
    reference_cdf /= reference_cdf[-1]

    # Crear lookup table
    lookup_table = np.zeros(256, dtype=np.uint8)
    reference_index = 0

    for source_index in range(256):
        while reference_index < len(reference_values) - 1 and reference_cdf[reference_index] < source_cdf[source_index]:
            reference_index += 1
        lookup_table[source_index] = reference_values[reference_index]

    # Aplicar lookup table
    matched = cv2.LUT(source, lookup_table)
    return matched


def detect_rectangles(gray):
    """Detecta rectángulos/tablas en la imagen - VERSIÓN AGRESIVA para documentos bancarios con mejora de brillo"""
    rectangles = []
    img_area = gray.shape[0] * gray.shape[1]
    h, w = gray.shape
    
    print(f"Imagen: {w}x{h}, área: {img_area}")
    
    # PREPROCESAMIENTO: Aplicar mejora de brillo y texto negro
    enhanced_gray = enhance_brightness_and_text(gray.copy())
    print("Aplicada mejora de brillo y texto negro")
    
    # Método 1: Detección muy permisiva por contornos
    try:
        # Múltiples thresholds más agresivos en imagen mejorada
        thresholds = [
            (cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU, "otsu_inv"),
            (cv2.THRESH_BINARY + cv2.THRESH_OTSU, "otsu_normal"),
            (cv2.THRESH_BINARY_INV, "binary_inv_127", 127),
            (cv2.THRESH_BINARY, "binary_127", 127),
        ]
        
        for thresh_info in thresholds:
            if len(thresh_info) == 3:
                thresh_type, method_name, thresh_val = thresh_info
                _, binary = cv2.threshold(enhanced_gray, thresh_val, 255, thresh_type)
            else:
                thresh_type, method_name = thresh_info
                _, binary = cv2.threshold(enhanced_gray, 0, 255, thresh_type)
            
            # Canny con parámetros muy sensibles
            canny_params = [(10, 50), (20, 80), (30, 100), (50, 150)]
            
            for low, high in canny_params:
                edges = cv2.Canny(binary, low, high)
                
                # Morfología mínima para preservar detalles
                kernel_sizes = [(1, 1), (2, 2), (3, 3)]
                
                for ksize in kernel_sizes:
                    kernel = np.ones(ksize, np.uint8)
                    dilated = cv2.dilate(edges, kernel, iterations=1)
                    
                    # Encontrar contornos con diferentes modos
                    for retrieval_mode in [cv2.RETR_EXTERNAL, cv2.RETR_TREE]:
                        contours, _ = cv2.findContours(dilated, retrieval_mode, cv2.CHAIN_APPROX_SIMPLE)
                        
                        for contour in contours:
                            # Aproximación muy flexible
                            for epsilon_factor in [0.005, 0.01, 0.02, 0.03, 0.05]:
                                epsilon = epsilon_factor * cv2.arcLength(contour, True)
                                approx = cv2.approxPolyDP(contour, epsilon, True)
                                
                                # Aceptar cualquier polígono de 3+ vértices
                                if len(approx) >= 3:
                                    x, y, w, h = cv2.boundingRect(approx)
                                    area = w * h
                                    
                                    # Filtros SÚPER permisivos
                                    min_area = 0.0005 * img_area  # 0.05% del área total
                                    max_area = 0.95 * img_area
                                    
                                    if min_area < area < max_area:
                                        # Tamaño mínimo absoluto muy pequeño
                                        if w > 15 and h > 15:
                                            rectangles.append((x, y, w, h, area, f"contour_{method_name}_{low}_{high}"))
                        
    except Exception as e:
        print(f"Error en método contornos: {e}")
    
    # Método 2: Detección por diferencias de intensidad (NUEVO)
    try:
        # Buscar cambios abruptos de intensidad (bordes de tabla)
        for blur_size in [3, 5, 7]:
            blurred = cv2.GaussianBlur(enhanced_gray, (blur_size, blur_size), 0)
            
            # Diferencia con original para encontrar estructuras
            diff = cv2.absdiff(enhanced_gray, blurred)
            _, diff_thresh = cv2.threshold(diff, 10, 255, cv2.THRESH_BINARY)
            
            # Morfología para conectar
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            diff_morph = cv2.morphologyEx(diff_thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
            
            contours, _ = cv2.findContours(diff_morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                area = w * h
                
                if 0.001 * img_area < area < 0.8 * img_area and w > 20 and h > 20:
                    rectangles.append((x, y, w, h, area, f"intensity_diff_{blur_size}"))
                    
    except Exception as e:
        print(f"Error en método intensidad: {e}")
    
    # Método 3: Grid search - dividir imagen en cuadrículas
    try:
        grid_sizes = [4, 6, 8, 10]  # Dividir en 4x4, 6x6, etc.
        
        for grid_size in grid_sizes:
            cell_w = w // grid_size
            cell_h = h // grid_size
            
            for i in range(grid_size):
                for j in range(grid_size):
                    x = j * cell_w
                    y = i * cell_h
                    # Ajustar última celda para cubrir toda la imagen
                    cell_width = cell_w if j < grid_size - 1 else w - x
                    cell_height = cell_h if i < grid_size - 1 else h - y
                    
                    area = cell_width * cell_height
                    
                    # Solo añadir si no es demasiado pequeño
                    if area > 0.002 * img_area:
                        rectangles.append((x, y, cell_width, cell_height, area, f"grid_{grid_size}x{grid_size}"))
                        
    except Exception as e:
        print(f"Error en método grid: {e}")
    
    # Método 4: Detección por texto usando OCR directo
    try:
        # Buscar donde Tesseract detecta texto para inferir rectángulos
        custom_config = r'--oem 3 --psm 6 -l spa'
        data = pytesseract.image_to_data(enhanced_gray, config=custom_config, output_type=pytesseract.Output.DICT)
        
        # Agrupar palabras cercanas en rectángulos
        words_boxes = []
        for i in range(len(data['text'])):
            if int(data['conf'][i]) > 30:  # Confianza mínima
                x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                if w > 5 and h > 5:
                    words_boxes.append((x, y, x+w, y+h))
        
        if words_boxes:
            # Agrupar cajas cercanas
            grouped_boxes = group_nearby_boxes(words_boxes, distance_threshold=50)
            
            for group in grouped_boxes:
                if len(group) >= 2:  # Al menos 2 palabras
                    x_min = min([box[0] for box in group])
                    y_min = min([box[1] for box in group])
                    x_max = max([box[2] for box in group])
                    y_max = max([box[3] for box in group])
                    
                    x, y = x_min, y_min
                    w, h = x_max - x_min, y_max - y_min
                    area = w * h
                    
                    if area > 0.001 * img_area and w > 30 and h > 15:
                        rectangles.append((x, y, w, h, area, "text_grouping"))
                        
    except Exception as e:
        print(f"Error en método texto: {e}")
    
    print(f"Rectángulos antes de filtrado: {len(rectangles)}")
    
    # Eliminar duplicados con threshold MUY permisivo
    rectangles = remove_overlapping_rectangles(rectangles, overlap_threshold=0.7)  # Solo eliminar si overlap > 70%
    
    print(f"Rectángulos después de filtrado: {len(rectangles)}")
    
    # NO limitar cantidad - devolver todos
    rectangles.sort(key=lambda r: r[4], reverse=True)
    
    # Debug: imprimir algunos rectángulos
    for i, rect in enumerate(rectangles[:10]):
        x, y, w, h, area, method = rect
        print(f"Rect {i+1}: {x},{y} {w}x{h} area={area} method={method}")
    
    return rectangles


def group_nearby_boxes(boxes, distance_threshold=50):
    """Agrupa cajas de texto cercanas en rectángulos"""
    if not boxes:
        return []
    
    groups = []
    used = [False] * len(boxes)
    
    for i, box1 in enumerate(boxes):
        if used[i]:
            continue
            
        group = [box1]
        used[i] = True
        
        # Buscar cajas cercanas
        for j, box2 in enumerate(boxes):
            if used[j] or i == j:
                continue
                
            # Calcular distancia entre centros
            center1 = ((box1[0] + box1[2]) / 2, (box1[1] + box1[3]) / 2)
            center2 = ((box2[0] + box2[2]) / 2, (box2[1] + box2[3]) / 2)
            
            distance = ((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)**0.5
            
            if distance < distance_threshold:
                group.append(box2)
                used[j] = True
        
        if len(group) >= 1:  # Incluir grupos de 1+ palabra
            groups.append(group)
    
    return groups


def process_table_regions_auto(gray):
    """
    Detecta y procesa automáticamente regiones de tablas en la imagen.

    PRIORIDAD ESPECIAL: Regiones superiores (cabeceros con PERCEPCIONES/DEDUCCIONES)
    - Primera región (más alta): Procesamiento AGRESIVO 35%
    - Otras regiones: Procesamiento normal

    Utiliza detect_rectangles() para encontrar tablas/rectángulos y aplica
    procesamiento específico a cada región para mejorar la legibilidad del OCR.

    Args:
        gray: Imagen en escala de grises (numpy array)

    Returns:
        Imagen procesada con regiones de tabla mejoradas
    """
    # Detectar rectángulos/tablas automáticamente
    rectangles = detect_rectangles(gray)

    # Si no se detectaron rectángulos, retornar imagen original
    if not rectangles or len(rectangles) == 0:
        print("No se detectaron tablas, retornando imagen original")
        return gray

    # PRIORIDAD: Ordenar regiones por posición Y (vertical)
    # Las regiones más arriba (Y menor) tienen prioridad - ahí están los cabeceros
    rectangles_sorted = sorted(rectangles, key=lambda r: r[1])  # Ordenar por Y

    # Crear copia de la imagen para procesar
    result = gray.copy()

    # Procesar las regiones más relevantes (top 5)
    top_regions = rectangles_sorted[:min(5, len(rectangles_sorted))]

    print(f"Procesando {len(top_regions)} regiones de tabla detectadas (ordenadas por posición vertical)")

    for i, rect in enumerate(top_regions):
        x, y, w, h, area, method = rect

        # Validar coordenadas dentro de los límites de la imagen
        img_h, img_w = gray.shape
        x = max(0, x)
        y = max(0, y)
        w = min(w, img_w - x)
        h = min(h, img_h - y)

        # Extraer región
        region = gray[y:y+h, x:x+w]

        if region.size == 0:
            continue

        # Aplicar mejoras específicas para texto en tablas
        try:
            # 1. Denoising ligero
            region_processed = cv2.fastNlMeansDenoising(region, None, h=5, templateWindowSize=7, searchWindowSize=21)

            # 2. CLAHE para mejorar contraste local
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            region_processed = clahe.apply(region_processed)

            # 3. Sharpening suave para mejorar bordes de texto
            kernel_sharpen = np.array([[-1, -1, -1],
                                      [-1,  9, -1],
                                      [-1, -1, -1]]) / 1
            region_processed = cv2.filter2D(region_processed, -1, kernel_sharpen)

            # 4. Asegurar valores en rango válido
            region_processed = np.clip(region_processed, 0, 255).astype(np.uint8)

            # 5. PROCESAMIENTO ESPECIAL PARA PRIMERA REGIÓN (cabecero)
            if i == 0:
                # Esta es la región más alta - probablemente contiene cabeceros
                print(f"  🎯 REGIÓN PRIORITARIA (cabecero): Aplicando procesamiento AGRESIVO 35%")
                region_processed = apply_aggressive_black_tone(region_processed)
            else:
                # Regiones inferiores - procesamiento normal (25%)
                region_processed = apply_black_tone_to_text(region_processed)

            # Reemplazar región en imagen resultado
            result[y:y+h, x:x+w] = region_processed

            priority_mark = "🎯 CABECERO" if i == 0 else ""
            print(f"Región {i+1} procesada {priority_mark}: {w}x{h} en ({x},{y}) Y={y} - método: {method}")

        except Exception as e:
            print(f"Error procesando región {i+1}: {e}")
            continue

    return result


def detect_banking_table_patterns(gray):
    """Detecta patrones específicos de tablas bancarias como BBVA"""
    rectangles = []
    h, w = gray.shape
    img_area = h * w
    
    try:
        # Método 1: Buscar regiones con alta densidad de texto horizontal
        # Esto detecta áreas que parecen tablas de información
        
        # Crear kernel horizontal para detectar líneas de texto
        text_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 1))
        
        # Aplicar threshold adaptativo para texto
        adaptive_thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                              cv2.THRESH_BINARY_INV, 15, 8)
        
        # Detectar líneas de texto horizontales
        text_lines = cv2.morphologyEx(adaptive_thresh, cv2.MORPH_OPEN, text_kernel, iterations=1)
        
        # Expandir verticalmente para crear bloques de texto
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 10))
        text_blocks = cv2.dilate(text_lines, vertical_kernel, iterations=3)
        
        # Encontrar contornos de bloques de texto
        contours, _ = cv2.findContours(text_blocks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            
            # Filtrar por tamaño típico de tablas bancarias
            if 0.001 * img_area < area < 0.6 * img_area:
                aspect_ratio = w / h
                # Buscar regiones que parecen tablas (más anchas que altas)
                if 1.2 < aspect_ratio < 8 and w > 100 and h > 40:
                    rectangles.append((x, y, w, h, area, "banking_text_block"))
        
        # Método 2: Detectar regiones con bordes sutiles (típico de tablas bancarias)
        # Usar filtro bilateral para preservar bordes mientras suaviza ruido
        bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Detectar bordes sutiles
        edges = cv2.Canny(bilateral, 20, 60)
        
        # Morfología para conectar bordes fragmentados
        connect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        connected_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, connect_kernel, iterations=2)
        
        # Encontrar contornos cerrados
        contours, _ = cv2.findContours(connected_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            # Filtrar contornos que parecen rectangulares
            epsilon = 0.04 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            if 4 <= len(approx) <= 8:
                x, y, w, h = cv2.boundingRect(approx)
                area = w * h
                
                if 0.002 * img_area < area < 0.5 * img_area:
                    aspect_ratio = max(w, h) / min(w, h)
                    if aspect_ratio < 6 and w > 80 and h > 30:
                        rectangles.append((x, y, w, h, area, "banking_subtle_border"))
                        
    except Exception as e:
        print(f"Error en detección bancaria específica: {e}")
    
    return rectangles


def remove_overlapping_rectangles(rectangles, overlap_threshold=0.5):
    """Elimina rectángulos superpuestos de forma simple y rápida"""
    if not rectangles:
        return []
    
    # Convertir a formato sin método para comparación
    clean_rects = []
    for rect in rectangles:
        if len(rect) >= 6:
            x, y, w, h, area, method = rect
            clean_rects.append((x, y, w, h, area, method))
        else:
            x, y, w, h, area = rect
            clean_rects.append((x, y, w, h, area, "unknown"))
    
    def calculate_overlap(rect1, rect2):
        x1, y1, w1, h1, _, _ = rect1
        x2, y2, w2, h2, _, _ = rect2
        
        # Calcular intersección
        x_overlap = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
        y_overlap = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
        
        if x_overlap == 0 or y_overlap == 0:
            return 0.0
        
        intersection_area = x_overlap * y_overlap
        smaller_area = min(w1 * h1, w2 * h2)
        
        return intersection_area / smaller_area if smaller_area > 0 else 0.0
    
    filtered = []
    for i, rect in enumerate(clean_rects):
        is_duplicate = False
        for j, other_rect in enumerate(clean_rects):
            if i != j:
                overlap = calculate_overlap(rect, other_rect)
                if overlap > overlap_threshold:
                    # Mantener el de mayor área, pero también considerar el método
                    x1, y1, w1, h1, area1, method1 = rect
                    x2, y2, w2, h2, area2, method2 = other_rect
                    
                    # Preferir métodos específicos de tabla
                    method_priority = {"table_lines": 3, "gradient": 2, "contour_otsu": 1, "contour": 0}
                    priority1 = method_priority.get(method1.split('_')[0], 0)
                    priority2 = method_priority.get(method2.split('_')[0], 0)
                    
                    # Si tienen la misma prioridad, mantener el de mayor área
                    if priority1 < priority2 or (priority1 == priority2 and area1 <= area2):
                        is_duplicate = True
                        break
        
        if not is_duplicate:
            filtered.append(rect)
    
    return filtered


def add_border_to_region(image, x, y, w, h, border_percentage=0.1):
    """
    Extrae una región con un borde adicional calculado como porcentaje de las dimensiones.

    Args:
        image: Imagen completa (numpy array)
        x, y, w, h: Coordenadas del rectángulo a extraer
        border_percentage: Porcentaje del tamaño de la tabla para el borde (default: 0.1 = 10%)

    Returns:
        Región recortada con borde añadido
    """
    img_height, img_width = image.shape[:2]

    # Calcular el borde como porcentaje de las dimensiones de la tabla
    border_w = int(w * border_percentage)
    border_h = int(h * border_percentage)

    # Calcular nuevas coordenadas con borde, asegurando que no salgan de la imagen
    x1 = max(0, x - border_w)
    y1 = max(0, y - border_h)
    x2 = min(img_width, x + w + border_w)
    y2 = min(img_height, y + h + border_h)

    # Extraer región
    region = image[y1:y2, x1:x2]

    return region


def stack_tables_vertically(table_images, padding=20):
    """
    Apila múltiples imágenes de tablas verticalmente.

    Args:
        table_images: Lista de imágenes (numpy arrays)
        padding: Píxeles de separación entre tablas (default: 20)

    Returns:
        Imagen combinada con todas las tablas apiladas verticalmente
    """
    if not table_images:
        raise ValueError("No se proporcionaron imágenes de tablas")

    # Determinar el ancho máximo
    max_width = max(img.shape[1] for img in table_images)

    # Calcular altura total
    total_height = sum(img.shape[0] for img in table_images)
    total_height += padding * (len(table_images) - 1)  # Añadir padding entre tablas

    # Determinar el número de canales (soportar tanto grayscale como color)
    if len(table_images[0].shape) == 3:
        # Color
        combined = np.ones((total_height, max_width, 3), dtype=np.uint8) * 255
    else:
        # Grayscale
        combined = np.ones((total_height, max_width), dtype=np.uint8) * 255

    # Apilar cada tabla
    current_y = 0
    for img in table_images:
        height, width = img.shape[:2]

        # Centrar horizontalmente si la tabla es más estrecha que el máximo
        x_offset = (max_width - width) // 2

        # Colocar la tabla
        if len(img.shape) == 3:
            combined[current_y:current_y + height, x_offset:x_offset + width, :] = img
        else:
            combined[current_y:current_y + height, x_offset:x_offset + width] = img

        current_y += height + padding

    return combined


def detect_tables_aggressive(gray, min_tables=4):
    """
    Detecta tablas usando estrategias múltiples y agresivas para garantizar
    encontrar al menos min_tables regiones.

    Estrategias:
    1. Detección por líneas horizontales y verticales (estructura de tabla)
    2. División en cuadrantes fijos (2x2, 2x3, 3x2, etc.)
    3. Detección por densidad de contenido
    4. Combinación de resultados

    Args:
        gray: Imagen en escala de grises
        min_tables: Número mínimo de tablas a detectar

    Returns:
        Lista de tuplas (x, y, w, h, area, method)
    """
    height, width = gray.shape
    img_area = height * width
    all_rectangles = []

    print("=== Estrategia 1: Detección por líneas ===")
    try:
        # Aplicar threshold para obtener imagen binaria
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Detectar líneas horizontales
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (width // 30, 1))
        detect_horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)

        # Detectar líneas verticales
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, height // 30))
        detect_vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel, iterations=2)

        # Combinar líneas
        table_mask = cv2.addWeighted(detect_horizontal, 0.5, detect_vertical, 0.5, 0.0)
        _, table_mask = cv2.threshold(table_mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Dilatar para conectar componentes cercanos
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        table_mask = cv2.dilate(table_mask, kernel, iterations=3)

        # Encontrar contornos
        contours, _ = cv2.findContours(table_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            # Filtrar regiones muy pequeñas o muy grandes
            if 0.02 * img_area < area < 0.7 * img_area and w > 100 and h > 80:
                all_rectangles.append((x, y, w, h, area, "line_detection"))
                print(f"  - Tabla por líneas: pos=({x},{y}), size=({w}x{h})")

    except Exception as e:
        print(f"Error en detección por líneas: {e}")

    print(f"Tablas encontradas por líneas: {len([r for r in all_rectangles if r[5] == 'line_detection'])}")

    print("\n=== Estrategia 2: División en cuadrantes fijos ===")
    # Si no tenemos suficientes tablas, dividir en cuadrantes
    if len(all_rectangles) < min_tables:
        # Intentar diferentes divisiones
        divisions = [
            (2, 2),  # 4 cuadrantes
            (2, 3),  # 6 regiones (2 columnas, 3 filas)
            (3, 2),  # 6 regiones (3 columnas, 2 filas)
            (2, 4),  # 8 regiones
        ]

        for cols, rows in divisions:
            if len(all_rectangles) >= min_tables:
                break

            quad_width = width // cols
            quad_height = height // rows

            print(f"  Probando división {cols}x{rows} ({cols*rows} regiones)")

            for row in range(rows):
                for col in range(cols):
                    x = col * quad_width
                    y = row * quad_height
                    w = quad_width if col < cols - 1 else width - x
                    h = quad_height if row < rows - 1 else height - y

                    # Verificar que la región tenga contenido suficiente
                    region = gray[y:y+h, x:x+w]
                    content_density = np.std(region)  # Desviación estándar como medida de contenido

                    if content_density > 10:  # Tiene contenido significativo
                        area = w * h
                        all_rectangles.append((x, y, w, h, area, f"quadrant_{cols}x{rows}"))
                        print(f"    - Cuadrante [{row},{col}]: pos=({x},{y}), size=({w}x{h}), densidad={content_density:.1f}")

            if len(all_rectangles) >= min_tables:
                print(f"  División {cols}x{rows} generó suficientes regiones")
                break

    print(f"Total de regiones después de cuadrantes: {len(all_rectangles)}")

    print("\n=== Estrategia 3: Detección por contenido denso ===")
    # Si aún no tenemos suficientes, buscar regiones con contenido denso
    if len(all_rectangles) < min_tables:
        try:
            # Calcular densidad de contenido en ventanas deslizantes
            window_h = height // 4
            window_w = width // 2
            step_h = window_h // 2
            step_w = window_w // 2

            for y in range(0, height - window_h, step_h):
                for x in range(0, width - window_w, step_w):
                    region = gray[y:y+window_h, x:x+window_w]

                    # Calcular métricas de contenido
                    edge_density = cv2.Laplacian(region, cv2.CV_64F).var()
                    text_density = np.std(region)

                    # Si tiene mucho contenido, considerar como tabla
                    if edge_density > 100 and text_density > 20:
                        area = window_w * window_h
                        all_rectangles.append((x, y, window_w, window_h, area, "content_density"))
                        print(f"  - Región densa: pos=({x},{y}), size=({window_w}x{window_h}), edges={edge_density:.1f}")

                        if len(all_rectangles) >= min_tables * 2:  # Limitar para no crear demasiadas
                            break
                if len(all_rectangles) >= min_tables * 2:
                    break

        except Exception as e:
            print(f"Error en detección por contenido: {e}")

    print(f"Total de regiones después de contenido denso: {len(all_rectangles)}")

    # Eliminar superposiciones
    print("\n=== Filtrando superposiciones ===")
    all_rectangles = remove_overlapping_rectangles(all_rectangles, overlap_threshold=0.3)
    print(f"Regiones después de filtrar superposiciones: {len(all_rectangles)}")

    # Si aún no tenemos suficientes, usar división simple garantizada
    if len(all_rectangles) < min_tables:
        print(f"\n=== FALLBACK: División fija para garantizar {min_tables} regiones ===")
        all_rectangles = []

        # Usar división 2x2 para garantizar al menos 4 regiones
        quad_width = width // 2
        quad_height = height // 2

        positions = [
            (0, 0),  # Superior izquierda
            (quad_width, 0),  # Superior derecha
            (0, quad_height),  # Inferior izquierda
            (quad_width, quad_height),  # Inferior derecha
        ]

        for idx, (x, y) in enumerate(positions):
            w = quad_width if idx % 2 == 0 else width - quad_width
            h = quad_height if idx < 2 else height - quad_height
            area = w * h
            all_rectangles.append((x, y, w, h, area, "fixed_quadrant"))
            print(f"  - Cuadrante fijo {idx+1}: pos=({x},{y}), size=({w}x{h})")

    # Ordenar por posición (arriba-abajo, izquierda-derecha)
    all_rectangles = sorted(all_rectangles, key=lambda r: (r[1], r[0]))

    print(f"\n=== TOTAL: {len(all_rectangles)} regiones detectadas ===")
    return all_rectangles


def draw_table_borders(image, rectangles, border_color=(0, 0, 255), border_thickness=5, add_labels=True):
    """
    Dibuja bordes de color en las tablas detectadas para visualización.

    Args:
        image: Imagen donde dibujar (puede ser grayscale o color)
        rectangles: Lista de tuplas (x, y, w, h, area, method)
        border_color: Color del borde en formato BGR (default: rojo = 0,0,255)
        border_thickness: Grosor del borde en píxeles (default: 5)
        add_labels: Si True, agrega número de tabla y método de detección

    Returns:
        Imagen con bordes dibujados
    """
    # Convertir a color si es grayscale
    if len(image.shape) == 2:
        img_with_borders = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        img_with_borders = image.copy()

    # Dibujar cada rectángulo
    for idx, rect in enumerate(rectangles):
        x, y, w, h = rect[0], rect[1], rect[2], rect[3]
        method = rect[5] if len(rect) > 5 else "unknown"

        # Dibujar rectángulo
        cv2.rectangle(
            img_with_borders,
            (x, y),
            (x + w, y + h),
            border_color,
            border_thickness
        )

        if add_labels:
            # Preparar texto con número de tabla y método
            label = f"#{idx + 1}"
            method_label = f"{method}"

            # Fondo para el texto (para mejor visibilidad)
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.0
            font_thickness = 2

            # Calcular tamaño del texto
            (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
            (method_w, method_h), _ = cv2.getTextSize(method_label, font, 0.6, 2)

            # Dibujar fondo blanco para el número
            cv2.rectangle(
                img_with_borders,
                (x, y - text_h - 10),
                (x + text_w + 10, y),
                (255, 255, 255),
                -1
            )

            # Dibujar texto del número
            cv2.putText(
                img_with_borders,
                label,
                (x + 5, y - 5),
                font,
                font_scale,
                border_color,
                font_thickness
            )

            # Dibujar método de detección (más pequeño, en la esquina inferior)
            cv2.rectangle(
                img_with_borders,
                (x, y + h),
                (x + method_w + 10, y + h + method_h + 10),
                (255, 255, 255),
                -1
            )

            cv2.putText(
                img_with_borders,
                method_label,
                (x + 5, y + h + method_h + 5),
                font,
                0.6,
                (0, 128, 0),  # Verde oscuro para el método
                2
            )

    return img_with_borders


def process_rectangle_for_ocr(rect_region):
    """Procesa un rectángulo específico optimizado para OCR"""
    # Upscale agresivo
    h, w = rect_region.shape
    if h < 800 or w < 800:
        scale = max(1000 / h, 1000 / w)
        rect_region = cv2.resize(rect_region, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)

    # Detectar texto débil
    weak_mask = detect_weak_text_regions(rect_region)

    # Contraste adaptativo
    enhanced = adaptive_contrast_enhancement(rect_region, weak_mask)

    # Gamma + CLAHE
    gamma = 0.68
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in range(256)]).astype("uint8")
    gamma_corrected = cv2.LUT(enhanced, table)

    clahe = cv2.createCLAHE(clipLimit=4.5, tileGridSize=(8, 8))
    processed = clahe.apply(gamma_corrected)

    # Sharpen moderado
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(processed, -1, kernel)

    # Denoise ligero
    denoised = cv2.fastNlMeansDenoising(sharpened, h=5)

    # Multi-threshold
    _, otsu = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold_low = np.percentile(denoised, 38)
    _, percentile = cv2.threshold(denoised, threshold_low, 255, cv2.THRESH_BINARY)
    binary = cv2.bitwise_or(otsu, percentile)

    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)

    # Morfología mínima
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    return binary


def extract_text_from_rectangles(gray):
    """Detecta rectángulos y extrae texto de cada uno independientemente"""
    # Auto-crop primero
    gray = auto_crop_borders(gray)

    # Detectar rectángulos
    rectangles = detect_rectangles(gray)

    if len(rectangles) == 0:
        return None

    results = {
        "rectangles_detected": len(rectangles),
        "rectangles_data": []
    }

    for idx, (x, y, w, h, area) in enumerate(rectangles[:10]):  # Máximo 10 rectángulos
        # Extraer región con margen
        margin = 15
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(gray.shape[1], x + w + margin)
        y2 = min(gray.shape[0], y + h + margin)

        rect_region = gray[y1:y2, x1:x2]

        # Procesar rectángulo
        processed_rect = process_rectangle_for_ocr(rect_region)

        # Extraer texto con Tesseract
        try:
            text = pytesseract.image_to_string(processed_rect, lang='spa')
            data = pytesseract.image_to_data(processed_rect, lang='spa', output_type=pytesseract.Output.DICT)

            # Calcular confianza
            confidences = [float(conf) for conf in data['conf'] if conf != '-1']
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0

            # Contar palabras
            words = [w for w in data['text'] if w.strip()]
            word_count = len(words)

            results["rectangles_data"].append({
                "rectangle_id": idx + 1,
                "position": {"x": x, "y": y, "width": w, "height": h},
                "area": int(area),
                "text": text.strip(),
                "word_count": word_count,
                "ocr_confidence": float(round(avg_confidence, 2)),
                "char_count": len(text.strip())
            })
        except Exception as e:
            results["rectangles_data"].append({
                "rectangle_id": idx + 1,
                "position": {"x": x, "y": y, "width": w, "height": h},
                "area": int(area),
                "error": str(e)
            })

    return results


def process_by_rectangles(gray):
    """Detecta y procesa rectángulos/tablas independientemente para imagen completa"""
    # Detectar rectángulos
    rectangles = detect_rectangles(gray)

    if len(rectangles) == 0:
        return None

    # Si hay pocos rectángulos grandes, procesarlos
    if len(rectangles) <= 5:
        # Auto-crop y upscale primero
        gray = auto_crop_borders(gray)
        gray = aggressive_upscale(gray, target_size=4000)

        # Crear imagen de salida
        result = np.ones_like(gray) * 255

        for x, y, w, h, _ in rectangles:
            # Extraer región del rectángulo con margen
            margin = 10
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(gray.shape[1], x + w + margin)
            y2 = min(gray.shape[0], y + h + margin)

            rect_region = gray[y1:y2, x1:x2]

            # Procesar región
            binary_rect = process_rectangle_for_ocr(rect_region)

            # Colocar en resultado
            result[y1:y2, x1:x2] = binary_rect

        return result

    return None


def auto_crop_borders(gray):
    """Detecta y elimina bordes/márgenes blancos automáticamente"""
    # Aplicar threshold para encontrar contenido
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Encontrar contornos de contenido
    coords = cv2.findNonZero(binary)

    if coords is not None:
        # Obtener bounding box del contenido
        x, y, w, h = cv2.boundingRect(coords)

        # Agregar margen pequeño (2%)
        margin_x = int(w * 0.02)
        margin_y = int(h * 0.02)

        x = max(0, x - margin_x)
        y = max(0, y - margin_y)
        w = min(gray.shape[1] - x, w + 2 * margin_x)
        h = min(gray.shape[0] - y, h + 2 * margin_y)

        # Recortar
        cropped = gray[y:y+h, x:x+w]

        # Solo devolver si el recorte es significativo (>5% de área)
        original_area = gray.shape[0] * gray.shape[1]
        cropped_area = cropped.shape[0] * cropped.shape[1]

        if cropped_area > 0.95 * original_area:
            # No hay mucho que recortar
            return gray

        return cropped

    return gray


def aggressive_upscale(gray, target_size=4000):
    """Upscaling agresivo con interpolación de alta calidad"""
    h, w = gray.shape

    # Calcular escala necesaria
    current_max = max(h, w)

    if current_max < target_size:
        scale = target_size / current_max

        # Usar LANCZOS4 para mejor calidad
        upscaled = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)

        # Aplicar sharpen ligero después de upscale
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        sharpened = cv2.filter2D(upscaled, -1, kernel)

        return sharpened

    return gray


def detect_weak_text_regions(gray):
    """Detecta áreas con texto débil que necesitan preservación"""
    # Calcular varianza local (texto tiene alta varianza)
    mean_local = cv2.blur(gray.astype(np.float32), (15, 15))
    sqr_local = cv2.blur(gray.astype(np.float32)**2, (15, 15))
    variance = sqr_local - mean_local**2
    variance = np.clip(variance, 0, None)

    # Normalizar varianza
    variance_norm = cv2.normalize(variance, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Áreas con varianza media indican texto débil
    _, weak_text_mask = cv2.threshold(variance_norm, 20, 255, cv2.THRESH_BINARY)

    return weak_text_mask


def adaptive_contrast_enhancement(gray, weak_text_mask):
    """Realza contraste adaptivamente, más agresivo en áreas con texto débil"""
    # CLAHE base
    clahe_light = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(16, 16))
    clahe_aggressive = cv2.createCLAHE(clipLimit=6.0, tileGridSize=(8, 8))

    enhanced_light = clahe_light.apply(gray)
    enhanced_aggressive = clahe_aggressive.apply(gray)

    # Mezclar: usar CLAHE agresivo donde hay texto débil
    mask_normalized = weak_text_mask.astype(float) / 255.0
    blended = (enhanced_light * (1 - mask_normalized) + enhanced_aggressive * mask_normalized).astype(np.uint8)

    return blended


def multi_window_threshold(gray):
    """Aplica threshold con múltiples ventanas y combina resultados"""
    results = []

    # Probar 3 tamaños de ventana diferentes
    window_sizes = [31, 51, 71]
    k_values = [0.15, 0.2, 0.25]

    for ws, k in zip(window_sizes, k_values):
        mean = cv2.boxFilter(gray, cv2.CV_32F, (ws, ws))
        sqmean = cv2.boxFilter(gray.astype(np.float32)**2, cv2.CV_32F, (ws, ws))
        variance = sqmean - mean**2
        stddev = np.sqrt(np.maximum(variance, 0))

        threshold = mean * (1 + k * ((stddev / 128) - 1))
        binary = (gray > threshold).astype(np.uint8) * 255

        if np.mean(binary) < 127:
            binary = cv2.bitwise_not(binary)

        results.append(binary)

    # Combinar con OR: incluir texto detectado por cualquier ventana
    combined = cv2.bitwise_or(results[0], results[1])
    combined = cv2.bitwise_or(combined, results[2])

    return combined


def enhance_with_reference(gray, reference_path="/home/juan/apps/python/image-ocr-api/billingStatementBBVA.jpg"):
    """Mejora avanzada: preserva texto débil y evita áreas negras"""
    try:
        # PASO 0A: Auto-crop para eliminar bordes
        gray = auto_crop_borders(gray)

        # PASO 0B: Upscale agresivo
        gray = aggressive_upscale(gray, target_size=4000)

        # PASO 1: Detectar áreas con texto débil
        weak_text_mask = detect_weak_text_regions(gray)

        # PASO 2: Realzar contraste adaptivamente
        enhanced = adaptive_contrast_enhancement(gray, weak_text_mask)

        # PASO 3: Gamma correction para oscurecer texto
        gamma = 0.68
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255 for i in range(256)]).astype("uint8")
        gamma_corrected = cv2.LUT(enhanced, table)

        # PASO 4: Histogram matching con referencia
        ref_img = cv2.imread(reference_path, cv2.IMREAD_GRAYSCALE)
        if ref_img is not None:
            ref_resized = cv2.resize(ref_img, (gamma_corrected.shape[1], gamma_corrected.shape[0]))
            gamma_corrected = histogram_matching(gamma_corrected, ref_resized)

        # PASO 5: Sharpen moderado
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        sharpened = cv2.filter2D(gamma_corrected, -1, kernel)

        # PASO 6: Denoise suave
        denoised = cv2.fastNlMeansDenoising(sharpened, h=6)

        # PASO 7: Multi-window threshold (preserva más texto)
        binary = multi_window_threshold(denoised)

        # PASO 8: Recuperar texto en áreas débiles
        # Aplicar threshold más permisivo en áreas de texto débil
        _, weak_threshold = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.mean(weak_threshold) < 127:
            weak_threshold = cv2.bitwise_not(weak_threshold)

        # Rellenar áreas de texto débil con threshold permisivo
        weak_mask_dilated = cv2.dilate(weak_text_mask, np.ones((5, 5), np.uint8), iterations=2)
        weak_recovery = cv2.bitwise_and(weak_threshold, weak_mask_dilated)

        # Combinar con resultado principal
        binary = cv2.bitwise_or(binary, weak_recovery)

        # PASO 9: Morfología para limpiar sin eliminar texto
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 1))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

        # PASO 10: Eliminar ruido pequeño pero preservar texto
        kernel_noise = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_noise, iterations=1)

        return binary

    except Exception as e:
        return None


def segment_and_enhance_regions(gray):
    """Detecta rectángulos, procesa por rectángulos + split horizontal"""
    # PASO 0: Intentar detección de rectángulos primero
    rect_processed = process_by_rectangles(gray.copy())
    if rect_processed is not None:
        return rect_processed

    # PASO 1: Intentar mejora con imagen de referencia
    ref_enhanced = enhance_with_reference(gray.copy())
    if ref_enhanced is not None:
        return ref_enhanced

    # PASO 2: Si no hay rectángulos ni referencia, usar split horizontal
    height, width = gray.shape

    # Upscale completo primero
    if height < 2200 or width < 2200:
        scale = max(2500 / height, 2500 / width)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
        height, width = gray.shape

    # Dividir en 2 mitades horizontales
    mid_h = height // 2
    top_half = gray[0:mid_h, :]
    bottom_half = gray[mid_h:height, :]

    # Procesar cada mitad con Sauvola (funciona mejor en imagen clara)
    def process_half(half):
        # Gamma correction moderado
        gamma = 0.7
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255 for i in range(256)]).astype("uint8")
        gamma_corrected = cv2.LUT(half, table)

        # CLAHE suave
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gamma_corrected)

        # Sauvola threshold (mejor para documentos)
        window_size = 51
        k = 0.2
        mean = cv2.boxFilter(enhanced, cv2.CV_32F, (window_size, window_size))
        sqmean = cv2.boxFilter(enhanced.astype(np.float32)**2, cv2.CV_32F, (window_size, window_size))
        variance = sqmean - mean**2
        stddev = np.sqrt(np.maximum(variance, 0))

        threshold = mean * (1 + k * ((stddev / 128) - 1))
        binary = (enhanced > threshold).astype(np.uint8) * 255

        if np.mean(binary) < 127:
            binary = cv2.bitwise_not(binary)

        # Morfología ligera
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

        return binary

    top_processed = process_half(top_half)
    bottom_processed = process_half(bottom_half)

    # Recombinar
    result = np.vstack([top_processed, bottom_processed])

    return result


def advanced_text_enhancement(gray):
    """Mejora avanzada con preservación de texto débil sin split"""
    # PASO 0A: Auto-crop
    gray = auto_crop_borders(gray)

    # PASO 0B: Upscale agresivo a 4000px
    gray = aggressive_upscale(gray, target_size=4000)

    # PASO 1: Detectar texto débil
    weak_text_mask = detect_weak_text_regions(gray)

    # PASO 2: Pre-procesamiento con realce local extremo
    # Usar bilateral para preservar bordes
    bilateral = cv2.bilateralFilter(gray, 9, 75, 75)

    # PASO 3: Contraste adaptativo por zonas
    enhanced = adaptive_contrast_enhancement(bilateral, weak_text_mask)

    # PASO 4: Gamma 0.65 (más oscuro)
    gamma = 0.65
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in range(256)]).astype("uint8")
    gamma_corrected = cv2.LUT(enhanced, table)

    # PASO 5: Sharpen
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    sharpened = cv2.filter2D(gamma_corrected, -1, kernel)
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

    # PASO 6: Denoise
    denoised = cv2.fastNlMeansDenoising(sharpened, h=7)

    # PASO 7: Multi-window threshold
    binary = multi_window_threshold(denoised)

    # PASO 8: Recuperar texto débil con threshold permisivo
    # Usar percentil bajo para capturar texto gris
    threshold_value = np.percentile(denoised, 45)
    _, weak_binary = cv2.threshold(denoised, threshold_value, 255, cv2.THRESH_BINARY)

    if np.mean(weak_binary) < 127:
        weak_binary = cv2.bitwise_not(weak_binary)

    # Aplicar solo en áreas de texto débil
    weak_mask_dilated = cv2.dilate(weak_text_mask, np.ones((5, 5), np.uint8), iterations=2)
    weak_recovery = cv2.bitwise_and(weak_binary, weak_mask_dilated)

    # Combinar con OR (preservar todo el texto)
    binary = cv2.bitwise_or(binary, weak_recovery)

    # PASO 9: Morfología suave
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Eliminar ruido muy pequeño
    kernel_noise = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_noise, iterations=1)

    return binary


def adaptive_tile_processing(gray, analysis):
    """Procesamiento adaptativo basado en análisis de imagen"""
    problems = analysis["problems"]

    # Elegir método basado en problemas detectados
    if "IMAGEN_MUY_CLARA" in problems and "BAJO_CONTRASTE" in problems:
        # Imagen clara con bajo contraste - realce moderado por tile
        def tile_processor(tile):
            # CLAHE moderado
            clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
            enhanced = clahe.apply(tile)

            # Unsharp mask moderado
            gaussian = cv2.GaussianBlur(enhanced, (0, 0), 1.5)
            unsharp = cv2.addWeighted(enhanced, 1.5, gaussian, -0.5, 0)
            unsharp = np.clip(unsharp, 0, 255).astype(np.uint8)

            # Threshold adaptativo (mejor para bajo contraste)
            binary = cv2.adaptiveThreshold(
                unsharp, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                31, 10
            )

            if np.mean(binary) < 127:
                binary = cv2.bitwise_not(binary)

            return binary

    elif "IMAGEN_BORROSA" in problems:
        # Imagen borrosa - deconvolución agresiva
        def tile_processor(tile):
            # Unsharp mask extremo
            gaussian = cv2.GaussianBlur(tile, (0, 0), 3.0)
            unsharp = cv2.addWeighted(tile, 2.5, gaussian, -1.5, 0)
            unsharp = np.clip(unsharp, 0, 255).astype(np.uint8)

            # CLAHE
            clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(unsharp)

            # Sharpen
            kernel = np.array([[-2, -2, -2], [-2, 17, -2], [-2, -2, -2]])
            sharpened = cv2.filter2D(enhanced, -1, kernel)
            sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)

            # Otsu
            _, binary = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            if np.mean(binary) < 127:
                binary = cv2.bitwise_not(binary)

            return binary

    elif "FONDO_NO_UNIFORME" in problems:
        # Fondo no uniforme - eliminación de fondo por tile
        def tile_processor(tile):
            # Top-hat local
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
            tophat = cv2.morphologyEx(tile, cv2.MORPH_TOPHAT, kernel)
            enhanced = cv2.add(tile, tophat)

            # CLAHE
            clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(enhanced)

            # Sharpen
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
            sharpened = cv2.filter2D(enhanced, -1, kernel)

            # Threshold adaptativo
            binary = cv2.adaptiveThreshold(
                sharpened, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                21, 8
            )

            if np.mean(binary) < 127:
                binary = cv2.bitwise_not(binary)

            return binary

    else:
        # Default - CLAHE + sharpen
        def tile_processor(tile):
            clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(tile)

            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
            sharpened = cv2.filter2D(enhanced, -1, kernel)

            _, binary = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            if np.mean(binary) < 127:
                binary = cv2.bitwise_not(binary)

            return binary

    # Procesar por tiles si es necesario
    if analysis["needs_regional_processing"]:
        result = process_by_tiles(gray, tile_processor, tile_size=400)
    else:
        result = tile_processor(gray)

    # Post-procesamiento final
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    result = cv2.morphologyEx(result, cv2.MORPH_OPEN, kernel, iterations=1)

    return result


def apply_post_processing_enhancement(image, iteration=0):
    """Aplica mejoras post-procesamiento según iteración"""
    if iteration == 0:
        # Limpieza básica - eliminar ruido pequeño
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        # Primero opening para eliminar ruido
        enhanced = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel, iterations=1)
        # Luego closing para conectar texto
        enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel, iterations=1)
        return enhanced

    elif iteration == 1:
        # Reforzar texto - dilatar ligeramente
        kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
        kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2))
        # Dilatar horizontal para conectar letras
        enhanced = cv2.dilate(image, kernel_h, iterations=1)
        # Dilatar vertical para reforzar trazos
        enhanced = cv2.dilate(enhanced, kernel_v, iterations=1)
        return enhanced

    elif iteration == 2:
        # Aumentar contraste con CLAHE adicional sobre imagen ya binarizada
        # Convertir a escala de grises si es binaria
        if len(image.shape) == 2:
            # Aplicar filtro bilateral para suavizar pero mantener bordes
            smoothed = cv2.bilateralFilter(image, 5, 50, 50)
            return smoothed

    return image


def preprocess_image_best(image_bytes):
    """Procesa imagen con múltiples métodos y selecciona el mejor con validación de mejora"""
    # Convertir bytes a numpy array
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("No se pudo leer la imagen")

    # Convertir a escala de grises
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    # Calcular brightness original
    original_brightness = calculate_brightness_percentage(gray)

    # Aplicar todos los métodos (11 métodos, incluyendo optimización bancaria)
    methods = {
        "aggressive_clahe": method1_aggressive(gray.copy()),
        "adaptive_soft": method2_adaptive(gray.copy()),
        "unsharp_mask": method3_unsharp_mask(gray.copy()),
        "sauvola": method4_sauvola(gray.copy()),
        "wiener_deconv": method5_wiener_deconvolution(gray.copy()),
        "multi_scale": method6_multi_scale(gray.copy()),
        "morphological": method7_morphological(gray.copy()),
        "high_brightness": method8_high_brightness_contrast(gray.copy()),
        "edge_enhance": method9_edge_enhancement(gray.copy()),
        "gamma_correct": method10_gamma_correction(gray.copy()),
        "banking_optimized": method11_banking_documents(gray.copy())
    }

    # Evaluar cada método
    results = {}
    valid_methods = {}

    for name, processed in methods.items():
        metrics = evaluate_image_quality(processed, gray)

        # Calcular mejora de brightness
        processed_brightness = calculate_brightness_percentage(processed)
        brightness_improvement = processed_brightness - original_brightness

        # Agregar mejora de brightness a las métricas
        metrics["brightness_original"] = float(round(original_brightness, 2))
        metrics["brightness_processed"] = float(round(processed_brightness, 2))
        metrics["brightness_improvement"] = float(round(brightness_improvement, 2))

        results[name] = {
            "image": processed,
            "metrics": metrics
        }

        # Solo considerar métodos que mejoren el quality_score Y el brightness
        # Brightness debe mejorar al menos 10% o el quality_score debe ser > 80
        if (brightness_improvement >= 10 and metrics["quality_score"] > 70) or metrics["quality_score"] >= 85:
            valid_methods[name] = results[name]

    # Si hay métodos válidos, seleccionar el mejor
    if valid_methods:
        best_method = max(valid_methods.items(), key=lambda x: x[1]["metrics"]["quality_score"])
        return best_method[1]["image"], best_method[0], best_method[1]["metrics"], results

    # Si ningún método mejora suficientemente, buscar el que menos empeore
    # o devolver un método que al menos mantenga calidad aceptable
    best_available = max(results.items(), key=lambda x: x[1]["metrics"]["quality_score"])

    # Si el mejor disponible tiene quality_score aceptable (>60), usarlo
    if best_available[1]["metrics"]["quality_score"] >= 60:
        return best_available[1]["image"], best_available[0], best_available[1]["metrics"], results

    # Si todo falla, devolver la imagen original binarizada simple
    _, simple_binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if np.mean(simple_binary) < 127:
        simple_binary = cv2.bitwise_not(simple_binary)

    metrics = evaluate_image_quality(simple_binary, gray)
    processed_brightness = calculate_brightness_percentage(simple_binary)
    brightness_improvement = processed_brightness - original_brightness

    metrics["brightness_original"] = float(round(original_brightness, 2))
    metrics["brightness_processed"] = float(round(processed_brightness, 2))
    metrics["brightness_improvement"] = float(round(brightness_improvement, 2))

    results["simple_otsu"] = {
        "image": simple_binary,
        "metrics": metrics
    }

    return simple_binary, "simple_otsu", metrics, results


def iterative_quality_improvement(image, original_gray, current_score, current_metrics, max_iterations=3):
    """Mejora iterativa hasta alcanzar quality_score >= 75%"""
    iteration_history = []
    best_image = image.copy()
    best_score = current_score
    best_metrics = current_metrics.copy()  # Mantener métricas iniciales
    original_image = image.copy()  # Guardar imagen original del método

    original_brightness = calculate_brightness_percentage(original_gray)

    for iteration in range(max_iterations):
        # Aplicar post-procesamiento sobre la imagen ORIGINAL, no acumulativo
        enhanced = apply_post_processing_enhancement(original_image, iteration)

        # Evaluar mejora
        metrics = evaluate_image_quality(enhanced, original_gray)
        processed_brightness = calculate_brightness_percentage(enhanced)
        brightness_improvement = processed_brightness - original_brightness

        metrics["brightness_original"] = float(round(original_brightness, 2))
        metrics["brightness_processed"] = float(round(processed_brightness, 2))
        metrics["brightness_improvement"] = float(round(brightness_improvement, 2))

        iteration_history.append({
            "iteration": iteration,
            "method": f"post_processing_{iteration}",
            "score": float(round(metrics["quality_score"], 2)),
            "improvement": float(round(metrics["quality_score"] - current_score, 2))
        })

        # Solo actualizar si REALMENTE mejora (score Y brightness)
        if metrics["quality_score"] > best_score and brightness_improvement >= best_metrics.get("brightness_improvement", -999):
            best_image = enhanced
            best_score = metrics["quality_score"]
            best_metrics = metrics

            # Si alcanzamos 75%, terminar
            if best_score >= 75:
                return best_image, best_metrics, iteration_history

        # Si empeora, detener iteraciones
        elif metrics["quality_score"] < best_score - 2:
            break

    # SIEMPRE devolver la mejor imagen encontrada (puede ser la original)
    return best_image, best_metrics, iteration_history


def preprocess_with_iterative_improvement(image_bytes):
    """Procesa imagen con mejora iterativa adaptativa hasta alcanzar quality_score >= 75%"""
    # Paso 1: Analizar imagen original
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if len(img.shape) == 3:
        original_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        original_gray = img

    # Analizar calidad y detectar problemas
    analysis = analyze_image_quality_detailed(original_gray)

    improvement_log = {
        "image_analysis": {
            "brightness": analysis["brightness"],
            "contrast": analysis["contrast"],
            "sharpness": analysis["sharpness"],
            "problems": analysis["problems"],
            "recommendations": analysis["recommendations"]
        },
        "initial_method": "",
        "initial_score": 0,
        "iterations_applied": []
    }

    # Paso 2: Obtener mejor resultado inicial con métodos estándar
    initial_image, method_used, metrics, all_results = preprocess_image_best(image_bytes)

    improvement_log["initial_method"] = method_used
    improvement_log["initial_score"] = metrics["quality_score"]

    # Si ya está en 75% o más, devolver
    if metrics["quality_score"] >= 75:
        improvement_log["status"] = "APTO - No requiere mejora iterativa"
        metrics["improvement_log"] = improvement_log
        return initial_image, method_used, metrics, all_results

    # Paso 3: Si score < 85%, intentar métodos agresivos especializados
    best_alternative_image = initial_image
    best_alternative_metrics = metrics
    best_alternative_method = method_used

    if metrics["quality_score"] < 85:
        original_brightness = calculate_brightness_percentage(original_gray)

        # Método 1: Segmentación en 4 cuadrantes
        try:
            segmented_image = segment_and_enhance_regions(original_gray.copy())
            segmented_metrics = evaluate_image_quality(segmented_image, original_gray)
            seg_brightness = calculate_brightness_percentage(segmented_image)
            brightness_improvement = seg_brightness - original_brightness

            segmented_metrics["brightness_original"] = float(round(original_brightness, 2))
            segmented_metrics["brightness_processed"] = float(round(seg_brightness, 2))
            segmented_metrics["brightness_improvement"] = float(round(brightness_improvement, 2))

            improvement_log["iterations_applied"].append({
                "iteration": "segment_4_quadrants",
                "method": "segment_and_enhance_regions",
                "score": float(round(segmented_metrics["quality_score"], 2)),
                "improvement": float(round(segmented_metrics["quality_score"] - metrics["quality_score"], 2))
            })

            if segmented_metrics["quality_score"] > best_alternative_metrics["quality_score"]:
                best_alternative_image = segmented_image
                best_alternative_metrics = segmented_metrics
                best_alternative_method = f"{method_used}+segment_4q"
        except Exception as e:
            improvement_log["iterations_applied"].append({
                "iteration": "segment_4_quadrants",
                "method": "segment_and_enhance_regions",
                "error": str(e)
            })

        # Método 2: Procesamiento avanzado de texto
        try:
            advanced_image = advanced_text_enhancement(original_gray.copy())
            advanced_metrics = evaluate_image_quality(advanced_image, original_gray)
            adv_brightness = calculate_brightness_percentage(advanced_image)
            brightness_improvement = adv_brightness - original_brightness

            advanced_metrics["brightness_original"] = float(round(original_brightness, 2))
            advanced_metrics["brightness_processed"] = float(round(adv_brightness, 2))
            advanced_metrics["brightness_improvement"] = float(round(brightness_improvement, 2))

            improvement_log["iterations_applied"].append({
                "iteration": "advanced_enhancement",
                "method": "advanced_text_enhancement",
                "score": float(round(advanced_metrics["quality_score"], 2)),
                "improvement": float(round(advanced_metrics["quality_score"] - metrics["quality_score"], 2))
            })

            if advanced_metrics["quality_score"] > best_alternative_metrics["quality_score"]:
                best_alternative_image = advanced_image
                best_alternative_metrics = advanced_metrics
                best_alternative_method = f"{method_used}+advanced_text"
        except Exception as e:
            improvement_log["iterations_applied"].append({
                "iteration": "advanced_enhancement",
                "method": "advanced_text_enhancement",
                "error": str(e)
            })

        # Método 3: Procesamiento adaptativo por tiles
        try:
            height, width = original_gray.shape
            if height < 1800 or width < 1800:
                scale = max(2200 / height, 2200 / width)
                gray_upscaled = cv2.resize(original_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
            else:
                gray_upscaled = original_gray

            adaptive_image = adaptive_tile_processing(gray_upscaled, analysis)
            adaptive_metrics = evaluate_image_quality(adaptive_image, original_gray)
            adapt_brightness = calculate_brightness_percentage(adaptive_image)
            brightness_improvement = adapt_brightness - original_brightness

            adaptive_metrics["brightness_original"] = float(round(original_brightness, 2))
            adaptive_metrics["brightness_processed"] = float(round(adapt_brightness, 2))
            adaptive_metrics["brightness_improvement"] = float(round(brightness_improvement, 2))

            improvement_log["iterations_applied"].append({
                "iteration": "adaptive_tiling",
                "method": "adaptive_tile_processing",
                "score": float(round(adaptive_metrics["quality_score"], 2)),
                "improvement": float(round(adaptive_metrics["quality_score"] - metrics["quality_score"], 2))
            })

            if adaptive_metrics["quality_score"] > best_alternative_metrics["quality_score"]:
                best_alternative_image = adaptive_image
                best_alternative_metrics = adaptive_metrics
                best_alternative_method = f"{method_used}+adaptive_tile"
        except Exception as e:
            improvement_log["iterations_applied"].append({
                "iteration": "adaptive_tiling",
                "method": "adaptive_tile_processing",
                "error": str(e)
            })

        # Usar la mejor alternativa encontrada
        if best_alternative_metrics["quality_score"] > metrics["quality_score"]:
            initial_image = best_alternative_image
            metrics = best_alternative_metrics
            method_used = best_alternative_method

    # Paso 4: Aplicar mejora iterativa
    improved_image, improved_metrics, iteration_history = iterative_quality_improvement(
        initial_image, original_gray, metrics["quality_score"], metrics, max_iterations=3
    )

    improvement_log["iterations_applied"].extend(iteration_history)
    improvement_log["final_score"] = improved_metrics["quality_score"]
    improvement_log["total_improvement"] = float(round(improved_metrics["quality_score"] - improvement_log["initial_score"], 2))

    # Determinar status final
    if improved_metrics["quality_score"] >= 75:
        improvement_log["status"] = "APTO - Mejorado iterativamente"
        final_method = f"{method_used}+iterative"
    elif improved_metrics["quality_score"] > improvement_log["initial_score"]:
        improvement_log["status"] = "MEJORADO - Requiere revisión manual"
        final_method = f"{method_used}+iterative"
    else:
        improvement_log["status"] = "SIN MEJORA - Usar método base"
        final_method = method_used
        # No aplicar iteraciones si no mejoraron
        # Devolver la mejor imagen entre initial y adaptive
        if adaptive_metrics and adaptive_metrics["quality_score"] > improvement_log["initial_score"]:
            improved_image = adaptive_image
            improved_metrics = adaptive_metrics
        else:
            improved_image = initial_image
            improved_metrics = metrics

    improved_metrics["improvement_log"] = improvement_log

    return improved_image, final_method, improved_metrics, all_results


def extract_text(processed_image):
    """Extrae texto usando Tesseract"""
    try:
        custom_config = r'--oem 3 --psm 6 -l spa'
        text = pytesseract.image_to_string(processed_image, config=custom_config)
        return text.strip()
    except Exception as e:
        return f"Error en OCR: {str(e)}"


def split_image_vertically(gray):
    """Divide la imagen en 2 partes verticalmente (superior e inferior)"""
    h, w = gray.shape
    mid_point = h // 2

    top_half = gray[:mid_point, :]
    bottom_half = gray[mid_point:, :]

    return top_half, bottom_half


def split_image_horizontally(gray):
    """Divide la imagen en 2 partes horizontalmente (izquierda y derecha)"""
    h, w = gray.shape
    mid_point = w // 2

    left_half = gray[:, :mid_point]
    right_half = gray[:, mid_point:]

    return left_half, right_half


def split_image_in_quarters_horizontal(gray):
    """Divide la imagen en 4 partes horizontales (de izquierda a derecha)"""
    h, w = gray.shape
    quarter_w = w // 4

    q1 = gray[:, :quarter_w]
    q2 = gray[:, quarter_w:quarter_w*2]
    q3 = gray[:, quarter_w*2:quarter_w*3]
    q4 = gray[:, quarter_w*3:]

    return q1, q2, q3, q4


def split_image_in_half(gray):
    """
    Divide la imagen en 2 mitades verticales (izquierda y derecha)

    Args:
        gray: Imagen en escala de grises

    Returns:
        tuple: (mitad_izquierda, mitad_derecha)
    """
    h, w = gray.shape
    half_w = w // 2

    left_half = gray[:, :half_w]
    right_half = gray[:, half_w:]

    return left_half, right_half


def extract_top_region(gray, percentage=0.4):
    """
    Extrae la porción superior de la imagen (división horizontal)

    Args:
        gray: Imagen en escala de grises
        percentage: Porcentaje de altura a extraer (default 0.4 = 40%)

    Returns:
        numpy.ndarray: Región superior de la imagen
    """
    h, w = gray.shape
    top_h = int(h * percentage)

    top_region = gray[:top_h, :]

    return top_region


def extract_vertical_region(gray, start_percentage=0.0, end_percentage=0.6):
    """
    Extrae una región vertical de la imagen desde un punto de inicio hasta un punto final.

    Args:
        gray: Imagen en escala de grises
        start_percentage: Porcentaje de inicio vertical (0.0 = arriba)
        end_percentage: Porcentaje de fin vertical (0.6 = 60% desde arriba)

    Returns:
        numpy.ndarray: Región vertical extraída
    """
    h, w = gray.shape
    start_h = int(h * start_percentage)
    end_h = int(h * end_percentage)

    vertical_region = gray[start_h:end_h, :]

    return vertical_region


def match_colors_to_reference(img, reference_path="/home/juan/apps/python/image-ocr-api/base_good_bbva.jpg"):
    """
    Ajusta imagen usando estrategia de regiones basada en la referencia.

    Estrategia:
    1. Analiza la imagen de referencia para obtener estadísticas de fondo y texto
    2. Divide la imagen en regiones (fondo vs texto) usando threshold adaptativo
    3. Normaliza cada región por separado para igualar la referencia
    4. Aplica correcciones agresivas de brillo y contraste

    Args:
        img: Imagen BGR a ajustar
        reference_path: Path a la imagen de referencia

    Returns:
        Imagen con colores y tonos ajustados a la referencia
    """
    # Cargar imagen de referencia
    reference = cv2.imread(reference_path)
    if reference is None:
        return img

    # Convertir ambas a grayscale para análisis
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)

    # Análisis de la referencia (base_good_bbva.jpg tiene fondo blanco ~240+ y texto negro ~30-)
    ref_mean = np.mean(ref_gray)
    ref_std = np.std(ref_gray)

    # Análisis de la imagen de entrada (scan1.jpg es oscura ~140 y bajo contraste)
    img_mean = np.mean(img_gray)
    img_std = np.std(img_gray)

    # PASO 1: Corrección agresiva de brillo y contraste para igualar la referencia
    # Calculamos alpha (contraste) y beta (brillo) para transformar img->ref

    # Alpha: ajustar desviación estándar (contraste)
    alpha = ref_std / img_std if img_std > 0 else 1.5
    # Limitar alpha a un rango razonable
    alpha = np.clip(alpha, 1.2, 2.5)

    # Beta: ajustar media (brillo)
    beta = ref_mean - alpha * img_mean
    # Asegurar que beta sea suficiente para aclarar imágenes oscuras
    beta = np.clip(beta, 50, 150)

    # Aplicar corrección global
    img_final = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    # No aplicar ajuste por regiones - mantener solo el ajuste global
    # El ajuste global ya debería acercar la imagen a la referencia

    return img_final


def process_table_region(gray, x, y, w, h, zoom_factor=2, enhanced_mode=False):
    """
    Procesa una región específica (tabla) con parámetros optimizados para texto pequeño

    Args:
        gray: Imagen en escala de grises
        x, y, w, h: Coordenadas de la región
        zoom_factor: Factor de zoom a aplicar
        enhanced_mode: Si True, aplica procesamiento más agresivo para mejor legibilidad OCR

    Returns:
        Región procesada con zoom y mejoras
    """
    # Extraer región completa
    region = gray[y:y+h, x:x+w]

    # Aplicar zoom
    region_zoomed = cv2.resize(region, (w * zoom_factor, h * zoom_factor), interpolation=cv2.INTER_CUBIC)

    if enhanced_mode:
        # MODO MEJORADO PARA OCR - Región completa con manejo de recuadro oscuro

        # Paso 1: Denoising suave
        denoised = cv2.fastNlMeansDenoising(region_zoomed, h=3, templateWindowSize=7, searchWindowSize=21)

        # Paso 2: Ajuste de contraste
        alpha = 1.2
        beta = 15
        contrasted = cv2.convertScaleAbs(denoised, alpha=alpha, beta=beta)

        # Paso 3: CLAHE moderado
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
        enhanced = clahe.apply(contrasted)

        # Paso 4: Threshold adaptativo (mejor para manejar variaciones)
        binary = cv2.adaptiveThreshold(
            enhanced,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=11,
            C=5
        )

        # Paso 5: Morfología suave
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    else:
        # MODO NORMAL

        # Denoising suave para no perder detalles
        denoised = cv2.fastNlMeansDenoising(region_zoomed, h=2, templateWindowSize=7, searchWindowSize=21)

        # CLAHE suave
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        enhanced = clahe.apply(denoised)

        # Threshold adaptativo con parámetros suaves para texto pequeño
        binary = cv2.adaptiveThreshold(
            enhanced,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=11,
            C=5
        )

    # NO aplicar dilatación para evitar unir caracteres pequeños

    # Solo morfología muy suave para limpiar píxeles aislados
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Verificar orientación
    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)

    return binary


def validate_table_ocr(image):
    """
    Valida que la imagen de tabla contenga las palabras clave esperadas usando OCR.

    Palabras clave objetivo:
    - Periodo
    - Fecha de corte
    - No. de cuenta
    - No. cliente
    - R.F.C
    - No. cuenta CLABE

    Args:
        image: Imagen procesada (numpy array) en grayscale o binaria

    Returns:
        dict con:
        - score: porcentaje de palabras encontradas (0-100)
        - found_keywords: lista de palabras clave encontradas
        - missing_keywords: lista de palabras clave faltantes
        - extracted_text: texto completo extraído
        - is_valid: True si score >= 80%
    """
    # Palabras clave a buscar (normalizadas)
    keywords = [
        "periodo",
        "fecha de corte",
        "no. de cuenta",
        "no. cliente",
        "r.f.c",
        "no. cuenta clabe"
    ]

    # Extraer texto con Tesseract
    custom_config = r'--oem 3 --psm 6 -l spa'
    extracted_text = pytesseract.image_to_string(image, config=custom_config)

    # Normalizar texto extraído (minúsculas, quitar espacios extra)
    normalized_text = ' '.join(extracted_text.lower().split())

    # Buscar cada palabra clave
    found_keywords = []
    missing_keywords = []

    for keyword in keywords:
        # Normalizar keyword
        normalized_keyword = keyword.lower()

        # Fuzzy matching: buscar si la palabra clave está presente
        # Toleramos pequeñas variaciones (ej: "no.de cuenta" vs "no. de cuenta")
        keyword_parts = normalized_keyword.replace('.', '').split()

        # Verificar si todas las partes de la palabra clave están en el texto
        if all(part in normalized_text for part in keyword_parts):
            found_keywords.append(keyword)
        else:
            missing_keywords.append(keyword)

    # Calcular score
    score = (len(found_keywords) / len(keywords)) * 100

    # Es válida si encontramos al menos 80% de las palabras clave
    is_valid = score >= 80.0

    return {
        "score": round(score, 2),
        "found_keywords": found_keywords,
        "missing_keywords": missing_keywords,
        "extracted_text": extracted_text.strip(),
        "is_valid": is_valid,
        "total_keywords": len(keywords),
        "found_count": len(found_keywords)
    }


def validate_payroll_ocr(image):
    """
    Valida que la imagen contenga keywords esperadas en recibos de nómina/payroll.

    KEYWORDS OBLIGATORIAS:
    - percepciones (cabecero de tabla)
    - deducciones (cabecero de tabla)

    Si no se encuentran estas dos keywords, la validación FALLA automáticamente.

    Args:
        image: Imagen procesada (numpy array) en escala de grises o color

    Returns:
        dict con:
            - score: Porcentaje de keywords encontradas (0-100)
            - found_keywords: Lista de keywords encontradas
            - missing_keywords: Lista de keywords faltantes
            - extracted_text: Texto completo extraído
            - is_valid: True si score >= 70% Y percepciones/deducciones encontradas
            - total_keywords: Total de keywords buscadas
            - found_count: Cantidad de keywords encontradas
            - mandatory_found: True si se encontraron percepciones y deducciones
    """
    # Keywords esperadas en recibos de nómina
    keywords = [
        "fecha",
        "emisor",
        "receptor",
        "rfc",
        "curp",
        "regimen",
        "empleado",
        "estado",
        "fecha de pago",
        "percepciones",  # OBLIGATORIA
        "deducciones",   # OBLIGATORIA
        "tipo",
        "clave",
        "concepto",
        "importe",
        "gravado",
        "excento"
    ]

    # Keywords OBLIGATORIAS (cabeceros de tabla)
    mandatory_keywords = ["percepciones", "deducciones"]

    # Extraer texto de la imagen
    custom_config = r'--oem 3 --psm 6 -l spa'
    extracted_text = pytesseract.image_to_string(image, config=custom_config)

    # Normalizar el texto extraído
    text_normalized = extracted_text.lower()

    # Buscar keywords con fuzzy matching MEJORADO
    found_keywords = []
    missing_keywords = []
    mandatory_found_flags = {}

    for keyword in keywords:
        keyword_found = False

        # Variaciones mejoradas para PERCEPCIONES
        if keyword == "percepciones":
            variations = [
                "percepciones",
                "percepcion",
                "percepciones:",
                "percepción",
                "percepc",
                "total percepciones",
                "total de percepciones"
            ]
            for var in variations:
                if var in text_normalized:
                    found_keywords.append(keyword)
                    keyword_found = True
                    mandatory_found_flags["percepciones"] = True
                    print(f"✓ PERCEPCIONES encontrada (variación: '{var}')")
                    break

        # Variaciones mejoradas para DEDUCCIONES
        elif keyword == "deducciones":
            variations = [
                "deducciones",
                "deduccion",
                "deducciones:",
                "deducción",
                "deduc",
                "total deducciones",
                "total de deducciones"
            ]
            for var in variations:
                if var in text_normalized:
                    found_keywords.append(keyword)
                    keyword_found = True
                    mandatory_found_flags["deducciones"] = True
                    print(f"✓ DEDUCCIONES encontrada (variación: '{var}')")
                    break

        # Para otras keywords
        else:
            keyword_parts = keyword.split()

            # Si la keyword tiene múltiples palabras
            if len(keyword_parts) > 1:
                all_parts_found = all(part in text_normalized for part in keyword_parts)
                if all_parts_found:
                    found_keywords.append(keyword)
                    keyword_found = True
            else:
                # Para keywords de una sola palabra
                if keyword in text_normalized:
                    found_keywords.append(keyword)
                    keyword_found = True
                else:
                    # Verificar variaciones comunes
                    variations = []
                    if keyword == "empleado":
                        variations = ["no. empleado", "no.empleado", "num empleado", "número empleado", "num. empleado"]
                    elif keyword == "excento":
                        variations = ["exento", "excento", "exento:", "excento:"]
                    elif keyword == "gravado":
                        variations = ["gravado", "grabado", "gravado:", "gravable"]
                    elif keyword == "fecha":
                        variations = ["fecha", "fecha:", "fcha"]
                    elif keyword == "rfc":
                        variations = ["rfc", "r.f.c", "r.f.c.", "rfc:"]
                    elif keyword == "curp":
                        variations = ["curp", "c.u.r.p", "c.u.r.p.", "curp:"]
                    elif keyword == "importe":
                        variations = ["importe", "importe:", "imp", "monto"]
                    elif keyword == "tipo":
                        variations = ["tipo", "tipo:", "tp"]
                    elif keyword == "clave":
                        variations = ["clave", "clave:", "clv"]
                    elif keyword == "concepto":
                        variations = ["concepto", "concepto:", "descripción", "descripcion"]

                    for variation in variations:
                        if variation in text_normalized:
                            found_keywords.append(keyword)
                            keyword_found = True
                            break

        if not keyword_found:
            missing_keywords.append(keyword)

    # Verificar que se encontraron las keywords OBLIGATORIAS
    mandatory_percepciones = mandatory_found_flags.get("percepciones", False)
    mandatory_deducciones = mandatory_found_flags.get("deducciones", False)
    all_mandatory_found = mandatory_percepciones and mandatory_deducciones

    # Calcular score
    score = (len(found_keywords) / len(keywords)) * 100

    # VALIDACIÓN ESTRICTA: Requiere score >= 70% Y percepciones/deducciones obligatorias
    is_valid = score >= 70.0 and all_mandatory_found

    if not all_mandatory_found:
        print(f"⚠️ VALIDACIÓN FALLIDA: Falta keywords obligatorias")
        if not mandatory_percepciones:
            print(f"  ✗ PERCEPCIONES no encontrada")
        if not mandatory_deducciones:
            print(f"  ✗ DEDUCCIONES no encontrada")

    return {
        "score": round(score, 2),
        "found_keywords": found_keywords,
        "missing_keywords": missing_keywords,
        "extracted_text": extracted_text.strip(),
        "is_valid": is_valid,
        "total_keywords": len(keywords),
        "found_count": len(found_keywords),
        "mandatory_found": all_mandatory_found,
        "percepciones_found": mandatory_percepciones,
        "deducciones_found": mandatory_deducciones
    }


def process_right_half_with_zoom(img, zoom_factor=1, apply_color_matching=True):
    """
    Procesa los primeros 3/4 de la imagen con procesamiento especial para tabla superior derecha

    Args:
        img: Imagen BGR en color o escala de grises
        zoom_factor: Factor de zoom a aplicar (default 1x - sin zoom)
        apply_color_matching: Si True, aplica color matching con imagen de referencia

    Returns:
        Imagen procesada con mejoras
    """
    # Si la imagen es en color, aplicar color matching primero
    if len(img.shape) == 3 and apply_color_matching:
        img = match_colors_to_reference(img)

        # Denoising moderado en color
        img = cv2.fastNlMeansDenoisingColored(img, None, h=5, hColor=5, templateWindowSize=7, searchWindowSize=21)

    # Convertir a escala de grises
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    # Dividir imagen en 4 partes horizontales y tomar primeras 3
    q1, q2, q3, q4 = split_image_in_quarters_horizontal(gray)

    # Concatenar primeras 3 cuartas partes (75% de la imagen)
    three_quarters = np.concatenate([q1, q2, q3], axis=1)

    # Aplicar zoom (si es necesario)
    if zoom_factor != 1:
        h, w = three_quarters.shape
        new_w = int(w * zoom_factor)
        new_h = int(h * zoom_factor)
        processed = cv2.resize(three_quarters, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    else:
        processed = three_quarters.copy()

    # PASO 1: Filtro de mediana para eliminar ruido sal y pimienta
    processed = cv2.medianBlur(processed, 5)

    # PASO 2: Denoising más agresivo
    denoised = cv2.fastNlMeansDenoising(processed, h=6, templateWindowSize=7, searchWindowSize=21)

    # PASO 3: Bilateral filter adicional
    denoised = cv2.bilateralFilter(denoised, 9, 75, 75)

    # PASO 4: CLAHE moderado para mejorar contraste
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # PASO 5: Binarización adaptativa (mejor que Otsu para imágenes con fondos variables)
    binary = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=15,  # Tamaño de ventana para calcular threshold local
        C=10  # Constante de ajuste aumentada para ser más conservador
    )

    # PASO 6: Invertir temporalmente para hacer el texto más grueso
    # En la imagen binaria: fondo=blanco(255), texto=negro(0)
    # Invertir para que texto=blanco(255) y poder aplicar dilatación
    inverted = cv2.bitwise_not(binary)

    # Dilatación para hacer el texto más grueso/negrita
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    inverted = cv2.dilate(inverted, kernel_dilate, iterations=1)

    # Volver a invertir
    binary = cv2.bitwise_not(inverted)

    # PASO 7: Morfología balanceada para limpiar ruido preservando texto
    # Opening: elimina píxeles/líneas pequeñas de ruido
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=1)

    # Closing: rellena huecos pequeños en el texto
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    # PASO 7: Filtro de mediana final para suavizar
    binary = cv2.medianBlur(binary, 3)

    # Verificar orientación
    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)

    # PASO 8: Procesamiento especial para tabla superior derecha
    # La tabla está aproximadamente en el cuadrante superior derecho
    h_img, w_img = three_quarters.shape

    # Coordenadas de la región de la tabla (esquina superior derecha)
    # Ajustar según la ubicación real de la tabla
    table_x = int(w_img * 0.60)  # Comenzar al 60% del ancho
    table_y = 0  # Desde arriba
    table_w = int(w_img * 0.40)  # 40% del ancho
    table_h = int(h_img * 0.20)  # 20% de la altura

    # Procesar la región de la tabla con zoom 2x y modo mejorado
    table_region_processed = process_table_region(
        three_quarters,
        table_x,
        table_y,
        table_w,
        table_h,
        zoom_factor=2,
        enhanced_mode=True
    )

    # Redimensionar la región procesada al tamaño original
    table_region_resized = cv2.resize(
        table_region_processed,
        (table_w, table_h),
        interpolation=cv2.INTER_AREA
    )

    # Insertar la región procesada en la imagen binaria final
    binary[table_y:table_y+table_h, table_x:table_x+table_w] = table_region_resized

    return binary


def extract_clabe_number(text):
    """Extrae el número CLABE (18 dígitos) del texto"""
    import re
    # Buscar secuencias de 18 dígitos
    pattern = r'\b\d{18}\b'
    matches = re.findall(pattern, text.replace(' ', '').replace('\n', ''))
    return matches[0] if matches else None


def rotate_image(gray, angle):
    """Rota una imagen por el ángulo especificado en grados"""
    h, w = gray.shape
    center = (w // 2, h // 2)

    # Obtener matriz de rotación
    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    # Calcular nuevas dimensiones para que la imagen rotada quepa completa
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    # Ajustar la matriz de rotación para tener en cuenta la traslación
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]

    # Realizar la rotación
    rotated = cv2.warpAffine(gray, M, (new_w, new_h),
                             flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=255)

    return rotated


def process_rectangle_with_grayscale_enhancement(gray, x, y, w, h, upscale_target=8000):
    """
    Procesa un rectángulo específico con mejoras agresivas en escala de grises

    Optimizado para tablas con texto apenas visible
    """
    # Extraer región del rectángulo con margen
    margin = 10
    x_start = max(0, x - margin)
    y_start = max(0, y - margin)
    x_end = min(gray.shape[1], x + w + margin)
    y_end = min(gray.shape[0], y + h + margin)

    roi = gray[y_start:y_end, x_start:x_end].copy()

    if roi.size == 0:
        return None, None

    # Upscaling ultra agresivo para texto pequeño
    roi_h, roi_w = roi.shape
    current_max = max(roi_h, roi_w)

    if current_max < upscale_target:
        scale = upscale_target / current_max
        roi = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)

    # Gamma correction muy fuerte para oscurecer texto
    gamma = 0.55
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in range(256)]).astype("uint8")
    roi = cv2.LUT(roi, table)

    # CLAHE super agresivo
    clahe = cv2.createCLAHE(clipLimit=10.0, tileGridSize=(8, 8))
    roi = clahe.apply(roi)

    # Sharpening extremo para bordes de texto
    kernel = np.array([[-3, -4, -3],
                       [-4, 21, -4],
                       [-3, -4, -3]])
    roi = cv2.filter2D(roi, -1, kernel)

    # Denoising mínimo para preservar detalle
    roi = cv2.fastNlMeansDenoising(roi, h=1)

    # Binarización triple combinada
    _, otsu = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold_low = np.percentile(roi, 30)
    _, percentile = cv2.threshold(roi, threshold_low, 255, cv2.THRESH_BINARY)
    threshold_adaptive = cv2.adaptiveThreshold(roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                               cv2.THRESH_BINARY, 21, 5)

    # Combinar las tres binarizaciones
    binary = cv2.bitwise_or(otsu, percentile)
    binary = cv2.bitwise_or(binary, threshold_adaptive)

    # Verificar orientación
    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)

    # Morfología muy ligera
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    return binary, roi


def process_with_rotation_and_table_detection(gray, target_quality=75, max_rotations=4):
    """
    Procesa la imagen con rotación y detección de rectángulos/tablas específicos

    1. Prueba múltiples rotaciones (0, 45, -45, 90 grados)
    2. Para cada rotación, detecta rectángulos (tablas)
    3. Procesa cada rectángulo con mejoras agresivas en escala de grises
    4. Busca CLABE en cada rectángulo procesado
    5. Retorna el mejor resultado

    Args:
        gray: Imagen en escala de grises
        target_quality: Calidad mínima OCR (default 75%)
        max_rotations: Número de ángulos a probar (default 4)

    Returns:
        dict con resultados del mejor procesamiento
    """
    results = {
        "rotations_tested": [],
        "best_rotation": None,
        "best_rectangle": None,
        "clabe_found": False,
        "clabe_number": None,
        "final_quality": 0,
        "final_text": "",
        "success": False
    }

    # Primero trabajar con mitad superior (donde suele estar CLABE)
    top_half, _ = split_image_vertically(gray)

    # Ángulos a probar
    rotation_angles = [0, 45, -45, 90][:max_rotations]

    for angle in rotation_angles:
        rotation_result = {
            "angle": angle,
            "rectangles_processed": [],
            "clabe_found_in_rotation": False,
            "best_rectangle_quality": 0
        }

        # Rotar imagen
        if angle != 0:
            rotated = rotate_image(top_half, angle)
        else:
            rotated = top_half.copy()

        # Detectar rectángulos/tablas en la imagen rotada
        rectangles = detect_rectangles(rotated)

        print(f"\nRotación {angle}°: {len(rectangles)} rectángulos detectados")

        # Filtrar rectángulos que podrían ser tablas
        # Tablas bancarias suelen tener aspect ratio entre 2:1 y 10:1 (más anchas que altas)
        table_rectangles = []
        for rect in rectangles:
            if len(rect) >= 5:
                x, y, w, h, area = rect[:5]
                aspect_ratio = w / h if h > 0 else 0

                # Filtrar por tamaño y aspect ratio de tabla
                if 1.5 < aspect_ratio < 15 and area > 0.01 * (rotated.shape[0] * rotated.shape[1]):
                    table_rectangles.append(rect)

        print(f"  -> {len(table_rectangles)} rectángulos tipo tabla detectados")

        # Procesar cada rectángulo detectado
        for idx, rect in enumerate(table_rectangles[:20]):  # Limitar a 20 rectángulos por rotación
            if len(rect) >= 5:
                x, y, w, h, area = rect[:5]
                method = rect[5] if len(rect) > 5 else "unknown"
            else:
                continue

            rect_result = {
                "rectangle_index": idx,
                "position": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
                "area": int(area),
                "method": method,
                "clabe_found": False,
                "quality": 0
            }

            # Procesar rectángulo con mejoras en escala de grises
            binary, processed = process_rectangle_with_grayscale_enhancement(rotated, x, y, w, h)

            if binary is None:
                continue

            # Extraer texto del rectángulo procesado
            try:
                # Configuración normal
                text = pytesseract.image_to_string(binary, lang='spa')

                # Configuración optimizada para números
                config_digits = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789CLABE '
                text_digits = pytesseract.image_to_string(binary, lang='spa', config=config_digits)

                # Combinar textos
                combined_text = text + "\n" + text_digits

                # Calcular confianza
                data = pytesseract.image_to_data(binary, lang='spa', output_type=pytesseract.Output.DICT)
                confidences = [float(conf) for conf in data['conf'] if conf != '-1']
                ocr_confidence = sum(confidences) / len(confidences) if confidences else 0.0

                # Buscar palabra CLABE
                text_upper = combined_text.upper()
                clabe_word_found = any(variant in text_upper for variant in [
                    "CLABE", "CLA BE", "C LABE", "CLAVE", "CL ABE", "C L A B E"
                ])

                # Buscar número CLABE
                clabe_number = extract_clabe_number(combined_text)
                clabe_number_found = clabe_number is not None

                rect_result["quality"] = float(round(ocr_confidence, 2))
                rect_result["text_preview"] = text.strip()[:200]
                rect_result["clabe_word_found"] = clabe_word_found
                rect_result["clabe_number_found"] = clabe_number_found
                rect_result["clabe_number"] = clabe_number

                # Actualizar mejor resultado de esta rotación
                if ocr_confidence > rotation_result["best_rectangle_quality"]:
                    rotation_result["best_rectangle_quality"] = ocr_confidence

                # Si encontramos CLABE
                if clabe_word_found or clabe_number_found:
                    rect_result["clabe_found"] = True
                    rotation_result["clabe_found_in_rotation"] = True

                    print(f"    ¡CLABE encontrada en rectángulo {idx}! Calidad: {ocr_confidence:.2f}%")

                    # Si cumple con la calidad mínima, es éxito total
                    if ocr_confidence >= target_quality:
                        results["success"] = True
                        results["clabe_found"] = True
                        results["clabe_number"] = clabe_number
                        results["final_quality"] = ocr_confidence
                        results["final_text"] = text.strip()
                        results["best_rotation"] = angle
                        results["best_rectangle"] = rect_result
                        results["processed_image"] = binary
                        results["rotations_tested"].append(rotation_result)

                        # Éxito completo, retornar inmediatamente
                        return results

                    # Si no cumple calidad pero es mejor que lo anterior, guardar
                    if ocr_confidence > results["final_quality"]:
                        results["clabe_found"] = True
                        results["clabe_number"] = clabe_number
                        results["final_quality"] = ocr_confidence
                        results["final_text"] = text.strip()
                        results["best_rotation"] = angle
                        results["best_rectangle"] = rect_result
                        results["processed_image"] = binary

                # Si no hay CLABE pero es el mejor resultado hasta ahora
                elif ocr_confidence > results["final_quality"]:
                    results["final_quality"] = ocr_confidence
                    results["final_text"] = text.strip()
                    results["best_rotation"] = angle
                    results["best_rectangle"] = rect_result
                    results["processed_image"] = binary

            except Exception as e:
                rect_result["error"] = str(e)

            rotation_result["rectangles_processed"].append(rect_result)

        results["rotations_tested"].append(rotation_result)

    # Determinar status final
    if results["clabe_found"] and results["final_quality"] >= target_quality:
        results["success"] = True
        if results["clabe_number"]:
            results["status"] = f"ÉXITO - CLABE {results['clabe_number']} encontrada en rotación {results['best_rotation']}° (calidad {results['final_quality']:.2f}%)"
        else:
            results["status"] = f"ÉXITO - Palabra CLABE encontrada en rotación {results['best_rotation']}° (calidad {results['final_quality']:.2f}%)"
    elif results["clabe_found"]:
        results["success"] = False
        if results["clabe_number"]:
            results["status"] = f"PARCIAL - CLABE {results['clabe_number']} encontrada en rotación {results['best_rotation']}° pero calidad {results['final_quality']:.2f}% < {target_quality}%"
        else:
            results["status"] = f"PARCIAL - Palabra CLABE encontrada en rotación {results['best_rotation']}° pero calidad {results['final_quality']:.2f}% < {target_quality}%"
    else:
        results["success"] = False
        results["status"] = f"FALLO - CLABE no encontrada. Mejor calidad: {results['final_quality']:.2f}% en rotación {results['best_rotation']}°"

    return results


def process_top_half_with_clabe_detection(gray, target_quality=75, max_attempts=3):
    """
    Procesa la mitad superior de la imagen buscando la palabra CLABE y el número
    Aplica zoom agresivo y mejoras especializadas para detectar rectángulos con texto poco claro

    Args:
        gray: Imagen en escala de grises
        target_quality: Porcentaje mínimo de calidad OCR (default 75%)
        max_attempts: Número máximo de intentos de mejora (default 3)

    Returns:
        dict con resultados del procesamiento
    """
    top_half, _ = split_image_vertically(gray)

    results = {
        "attempts": [],
        "clabe_found": False,
        "clabe_number": None,
        "final_quality": 0,
        "final_text": "",
        "best_result": None
    }

    # Métodos de mejora progresivos (zoom agresivo para texto poco claro)
    improvement_methods = [
        {
            "name": "zoom_ultra_high",
            "gamma": 0.70,
            "upscale": 6000,
            "clahe_clip": 5.0,
            "sharpen": "high",
            "denoise": 3
        },
        {
            "name": "zoom_extreme_clarity",
            "gamma": 0.65,
            "upscale": 7000,
            "clahe_clip": 6.5,
            "sharpen": "very_high",
            "denoise": 2
        },
        {
            "name": "zoom_maximum_detail",
            "gamma": 0.62,
            "upscale": 8000,
            "clahe_clip": 8.0,
            "sharpen": "ultra_high",
            "denoise": 1
        }
    ]

    for attempt in range(max_attempts):
        method = improvement_methods[min(attempt, len(improvement_methods) - 1)]

        # Aplicar mejoras progresivas a mitad superior
        processed = top_half.copy()

        # Auto-crop
        processed = auto_crop_borders(processed)

        # Upscale agresivo
        h, w = processed.shape
        current_max = max(h, w)
        target_size = method["upscale"]

        if current_max < target_size:
            scale = target_size / current_max
            processed = cv2.resize(processed, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)

        # Detección de texto débil
        weak_mask = detect_weak_text_regions(processed)

        # Contrast enhancement adaptativo
        processed = adaptive_contrast_enhancement(processed, weak_mask)

        # Gamma correction
        gamma = method["gamma"]
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255 for i in range(256)]).astype("uint8")
        processed = cv2.LUT(processed, table)

        # CLAHE
        clahe = cv2.createCLAHE(clipLimit=method["clahe_clip"], tileGridSize=(8, 8))
        processed = clahe.apply(processed)

        # Sharpening adaptativo progresivo
        if method["sharpen"] == "medium":
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        elif method["sharpen"] == "high":
            kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        elif method["sharpen"] == "very_high":
            kernel = np.array([[-1, -2, -1], [-2, 13, -2], [-1, -2, -1]])
        else:  # ultra_high
            kernel = np.array([[-2, -3, -2], [-3, 17, -3], [-2, -3, -2]])

        processed = cv2.filter2D(processed, -1, kernel)

        # Denoising adaptativo (menos denoise = más detalle)
        denoise_strength = method.get("denoise", 3)
        processed = cv2.fastNlMeansDenoising(processed, h=denoise_strength)

        # Binarización multi-threshold
        _, otsu = cv2.threshold(processed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        threshold_low = np.percentile(processed, 35)
        _, percentile = cv2.threshold(processed, threshold_low, 255, cv2.THRESH_BINARY)
        binary = cv2.bitwise_or(otsu, percentile)

        # Verificar orientación
        if np.mean(binary) < 127:
            binary = cv2.bitwise_not(binary)

        # Morfología ligera
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

        # Extraer texto con mejor configuración para números
        try:
            # Primero intentar con configuración normal
            text = pytesseract.image_to_string(binary, lang='spa')

            # También intentar con configuración optimizada para números
            config_digits = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789CLABE '
            text_digits = pytesseract.image_to_string(binary, lang='spa', config=config_digits)

            # Combinar ambos textos para mejor detección
            combined_text = text + "\n" + text_digits

            data = pytesseract.image_to_data(binary, lang='spa', output_type=pytesseract.Output.DICT)

            confidences = [float(conf) for conf in data['conf'] if conf != '-1']
            ocr_confidence = sum(confidences) / len(confidences) if confidences else 0.0

            # Buscar palabra CLABE (case insensitive, con variaciones)
            text_upper = combined_text.upper()
            clabe_word_found = any(variant in text_upper for variant in [
                "CLABE", "CLA BE", "C LABE", "CLAVE", "CL ABE"
            ])

            # Buscar número CLABE (18 dígitos)
            clabe_number = extract_clabe_number(combined_text)
            clabe_number_found = clabe_number is not None

            attempt_result = {
                "attempt_number": attempt + 1,
                "method": method["name"],
                "ocr_confidence": float(round(ocr_confidence, 2)),
                "clabe_word_found": clabe_word_found,
                "clabe_number_found": clabe_number_found,
                "clabe_number": clabe_number,
                "text_length": len(text.strip()),
                "text_preview": text.strip()[:300] if text.strip() else ""
            }

            results["attempts"].append(attempt_result)

            # Actualizar mejor resultado
            if (clabe_word_found or clabe_number_found) and ocr_confidence >= target_quality:
                results["clabe_found"] = True
                results["clabe_number"] = clabe_number
                results["final_quality"] = ocr_confidence
                results["final_text"] = text.strip()
                results["best_result"] = attempt_result
                results["success"] = True
                results["processed_image"] = binary
                break  # Éxito, detener intentos

            # Guardar mejor resultado hasta ahora
            if ocr_confidence > results["final_quality"]:
                results["final_quality"] = ocr_confidence
                results["final_text"] = text.strip()
                results["best_result"] = attempt_result
                results["processed_image"] = binary

                if clabe_word_found or clabe_number_found:
                    results["clabe_found"] = True
                    results["clabe_number"] = clabe_number

        except Exception as e:
            results["attempts"].append({
                "attempt_number": attempt + 1,
                "method": method["name"],
                "error": str(e)
            })

    # Determinar status final
    if results["clabe_found"] and results["final_quality"] >= target_quality:
        results["success"] = True
        if results["clabe_number"]:
            results["status"] = f"ÉXITO - CLABE encontrada: {results['clabe_number']} (calidad {results['final_quality']:.2f}%)"
        else:
            results["status"] = f"ÉXITO - Palabra CLABE encontrada (calidad {results['final_quality']:.2f}%)"
    elif results["clabe_found"]:
        results["success"] = False
        if results["clabe_number"]:
            results["status"] = f"PARCIAL - CLABE {results['clabe_number']} encontrada pero calidad {results['final_quality']:.2f}% < {target_quality}%"
        else:
            results["status"] = f"PARCIAL - Palabra CLABE encontrada pero calidad {results['final_quality']:.2f}% < {target_quality}%"
    else:
        results["success"] = False
        results["status"] = f"FALLO - CLABE no encontrada. Mejor calidad: {results['final_quality']:.2f}%"

    return results


def extract_text_with_confidence(processed_image):
    """Extrae texto con datos de confianza"""
    try:
        custom_config = r'--oem 3 --psm 6 -l spa'
        data = pytesseract.image_to_data(processed_image, config=custom_config, output_type=pytesseract.Output.DICT)

        # Filtrar palabras con baja confianza
        words = []
        confidences = []
        for i in range(len(data['text'])):
            if int(data['conf'][i]) > 0:
                words.append(data['text'][i])
                confidences.append(int(data['conf'][i]))

        text = pytesseract.image_to_string(processed_image, config=custom_config).strip()

        avg_confidence = sum(confidences) / len(confidences) if confidences else 0

        return {
            "text": text,
            "average_confidence": float(round(avg_confidence, 2)),
            "word_count": int(len([w for w in words if w.strip()])),
            "low_confidence_words": int(len([c for c in confidences if c < 60]))
        }
    except Exception as e:
        return {
            "text": f"Error en OCR: {str(e)}",
            "average_confidence": 0.0,
            "word_count": 0,
            "low_confidence_words": 0
        }


@app.get("/")
def root():
    return {
        "message": "Image OCR API with Quality Verification",
        "endpoints": {
            "/process": "POST - Upload image, get best processed image",
            "/extract": "POST - Upload image, get extracted text with quality metrics",
            "/process-and-extract": "POST - Upload image, get both with full analysis",
            "/compare": "POST - Upload image, get before/after comparison with clarity analysis",
            "/test-all-methods": "POST - Test all methods and compare results",
            "/analyze-brightness": "POST - Analyze image brightness/clarity without processing",
            "/extract-by-rectangles": "POST - Detect rectangles and extract text from each one",
            "/count-rectangles": "POST - Count rectangles, visualize them and extract text content (includes CLABE detection)",
            "/debug-detection": "POST - Debug rectangle detection with detailed analysis",
            "/process-top-half-clabe": "POST - Process top half with aggressive zoom to find CLABE (3 progressive attempts)",
            "/process-rotation-table-clabe": "POST - Apply rotation (0°,45°,-45°,90°) + table detection + grayscale enhancement for CLABE",
            "/process-right-zoom": "POST - Process first 3/4 of image (no zoom) + noise reduction, very soft blacks, no morphology to avoid word overlap",
            "/process-right-zoom-download": "POST - Process first 3/4 of image (no zoom) + very soft blacks and download PNG directly"
        }
    }


@app.post("/process")
async def process_image(file: UploadFile = File(...)):
    """Retorna la mejor imagen mejorada"""
    try:
        contents = await file.read()
        processed, method_used, metrics, _ = preprocess_image_best(contents)

        # Convertir a bytes
        success, buffer = cv2.imencode('.png', processed)
        if not success:
            raise HTTPException(status_code=500, detail="Error al codificar imagen")

        io_buf = BytesIO(buffer.tobytes())

        return StreamingResponse(
            io_buf,
            media_type="image/png",
            headers={
                "Content-Disposition": f"attachment; filename=processed_{file.filename}",
                "X-Method-Used": method_used,
                "X-Quality-Score": str(metrics["quality_score"]),
                "X-Is-Good-Quality": str(metrics["is_good_quality"])
            }
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/extract")
async def extract_text_from_image(file: UploadFile = File(...)):
    """Extrae texto con métricas de calidad y mejora iterativa"""
    try:
        contents = await file.read()
        # Usar mejora iterativa para alcanzar quality_score >= 90%
        processed, method_used, quality_metrics, _ = preprocess_with_iterative_improvement(contents)
        ocr_result = extract_text_with_confidence(processed)

        return JSONResponse(content={
            "filename": file.filename,
            "method_used": method_used,
            "quality_metrics": quality_metrics,
            "extracted_text": ocr_result["text"],
            "ocr_confidence": ocr_result["average_confidence"],
            "word_count": ocr_result["word_count"],
            "low_confidence_words": ocr_result["low_confidence_words"],
            "meets_quality_threshold": quality_metrics["is_good_quality"],
            "recommendation": "APTO para extracción" if quality_metrics["is_good_quality"] else "REQUIERE revisión manual"
        })

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/process-and-extract")
async def process_and_extract(file: UploadFile = File(...)):
    """Retorna imagen mejorada y texto con análisis completo y mejora iterativa"""
    try:
        contents = await file.read()
        # Usar mejora iterativa para alcanzar quality_score >= 90%
        processed, method_used, quality_metrics, _ = preprocess_with_iterative_improvement(contents)
        ocr_result = extract_text_with_confidence(processed)

        # Convertir imagen a base64
        success, buffer = cv2.imencode('.png', processed)
        if not success:
            raise HTTPException(status_code=500, detail="Error al codificar imagen")

        import base64
        img_base64 = base64.b64encode(buffer.tobytes()).decode('utf-8')

        return JSONResponse(content={
            "filename": file.filename,
            "method_used": method_used,
            "quality_metrics": quality_metrics,
            "extracted_text": ocr_result["text"],
            "ocr_confidence": ocr_result["average_confidence"],
            "word_count": ocr_result["word_count"],
            "low_confidence_words": ocr_result["low_confidence_words"],
            "meets_quality_threshold": quality_metrics["is_good_quality"],
            "recommendation": "APTO para extracción" if quality_metrics["is_good_quality"] else "REQUIERE revisión manual",
            "processed_image_base64": img_base64
        })

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/test-all-methods")
async def test_all_methods(file: UploadFile = File(...)):
    """Prueba todos los métodos y retorna comparación"""
    try:
        contents = await file.read()
        _, best_method, _, all_results = preprocess_image_best(contents)

        comparison = {}
        for method_name, result in all_results.items():
            comparison[method_name] = {
                "metrics": result["metrics"],
                "is_best": method_name == best_method
            }

        # Ordenar por quality_score
        comparison = dict(sorted(
            comparison.items(),
            key=lambda x: x[1]["metrics"]["quality_score"],
            reverse=True
        ))

        return JSONResponse(content={
            "filename": file.filename,
            "best_method": best_method,
            "all_methods": comparison,
            "summary": {
                "best_score": comparison[best_method]["metrics"]["quality_score"],
                "worst_score": min(m["metrics"]["quality_score"] for m in comparison.values()),
                "meets_threshold": comparison[best_method]["metrics"]["is_good_quality"]
            }
        })

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


def calculate_brightness_percentage(image):
    """Calcula el % de claridad de la imagen"""
    return float((np.mean(image) / 255.0) * 100)


def is_image_dark(image, threshold=40):
    """Detecta si la imagen es oscura"""
    brightness = calculate_brightness_percentage(image)
    return brightness < threshold, brightness


def analyze_image_quality_detailed(image):
    """Analiza calidad de imagen y detecta problemas específicos"""
    brightness = calculate_brightness_percentage(image)
    contrast = float(image.std())

    # Calcular histograma
    hist = cv2.calcHist([image], [0], None, [256], [0, 256]).flatten()

    # Detectar picos en histograma
    peaks = []
    for i in range(10, 246):
        if hist[i] > hist[i-5] and hist[i] > hist[i+5]:
            peaks.append(i)

    # Calcular contraste local promedio
    laplacian_var = cv2.Laplacian(image, cv2.CV_64F).var()

    # Detectar tipo de problema
    problems = []
    recommendations = []

    if brightness > 85:
        problems.append("IMAGEN_MUY_CLARA")
        recommendations.append("Usar gamma correction o threshold alto")

    if brightness < 30:
        problems.append("IMAGEN_MUY_OSCURA")
        recommendations.append("Usar eliminación de sombras agresiva")

    if contrast < 30:
        problems.append("BAJO_CONTRASTE")
        recommendations.append("Usar CLAHE agresivo")

    if laplacian_var < 100:
        problems.append("IMAGEN_BORROSA")
        recommendations.append("Usar sharpening intenso o deconvolución")

    # Detectar si tiene fondo no uniforme
    rows, cols = image.shape
    corner_tl = image[0:rows//10, 0:cols//10].mean()
    corner_tr = image[0:rows//10, -cols//10:].mean()
    corner_bl = image[-rows//10:, 0:cols//10].mean()
    corner_br = image[-rows//10:, -cols//10:].mean()

    corner_diff = max([corner_tl, corner_tr, corner_bl, corner_br]) - min([corner_tl, corner_tr, corner_bl, corner_br])

    if corner_diff > 30:
        problems.append("FONDO_NO_UNIFORME")
        recommendations.append("Usar eliminación de fondo o procesamiento por regiones")

    if len(peaks) < 2:
        problems.append("DISTRIBUCION_PIXEL_POBRE")
        recommendations.append("Usar equalización o CLAHE")

    return {
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": laplacian_var,
        "histogram_peaks": len(peaks),
        "corner_variation": corner_diff,
        "problems": problems,
        "recommendations": recommendations,
        "needs_regional_processing": "FONDO_NO_UNIFORME" in problems or contrast < 25
    }


@app.post("/analyze-brightness")
async def analyze_brightness(file: UploadFile = File(...)):
    """Analiza claridad de la imagen sin procesarla"""
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise ValueError("No se pudo leer la imagen")

        is_dark, brightness_pct = is_image_dark(image, threshold=45)

        # Calcular histograma
        hist = cv2.calcHist([image], [0], None, [256], [0, 256])
        hist = hist.flatten()

        # Calcular percentiles
        pixels_flat = image.flatten()
        p25 = float(np.percentile(pixels_flat, 25))
        p50 = float(np.percentile(pixels_flat, 50))
        p75 = float(np.percentile(pixels_flat, 75))

        # Determinar nivel de recomendación de procesamiento
        if brightness_pct < 30:
            processing_level = "ALTO"
            recommendation = "Se recomienda procesamiento agresivo (aggressive_clahe o unsharp_mask)"
        elif brightness_pct < 45:
            processing_level = "MEDIO"
            recommendation = "Se recomienda procesamiento moderado (adaptive_soft o sauvola)"
        else:
            processing_level = "BAJO"
            recommendation = "Imagen clara, procesamiento ligero suficiente"

        return JSONResponse(content={
            "filename": file.filename,
            "brightness_percentage": round(brightness_pct, 2),
            "is_dark": is_dark,
            "status": "OSCURA" if is_dark else "CLARA",
            "percentiles": {
                "p25": round(p25, 2),
                "p50_median": round(p50, 2),
                "p75": round(p75, 2)
            },
            "processing_level": processing_level,
            "recommendation": recommendation,
            "interpretation": {
                "0-30%": "Muy oscura - Requiere procesamiento intensivo",
                "30-45%": "Oscura - Requiere procesamiento moderado",
                "45-60%": "Normal - Procesamiento ligero",
                "60-100%": "Clara - Mínimo procesamiento necesario"
            }
        })

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


def draw_text_with_background(image, text, position, font_scale=1.0, thickness=2,
                                text_color=(0, 0, 0), bg_color=(255, 255, 255),
                                padding=10, border_color=(0, 0, 0), border_thickness=2):
    """Dibuja texto con fondo y borde para mejor visibilidad"""
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Obtener tamaño del texto
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    x, y = position

    # Coordenadas del rectángulo de fondo
    rect_x1 = x - padding
    rect_y1 = y - text_height - padding
    rect_x2 = x + text_width + padding
    rect_y2 = y + baseline + padding

    # Dibujar fondo blanco
    cv2.rectangle(image, (rect_x1, rect_y1), (rect_x2, rect_y2), bg_color, -1)

    # Dibujar borde
    if border_thickness > 0:
        cv2.rectangle(image, (rect_x1, rect_y1), (rect_x2, rect_y2), border_color, border_thickness)

    # Dibujar texto
    cv2.putText(image, text, (x, y), font, font_scale, text_color, thickness, cv2.LINE_AA)

    return rect_y2 + 10  # Retorna posición Y para siguiente elemento


@app.post("/compare")
async def compare_images(file: UploadFile = File(...)):
    """Retorna comparación antes/después con análisis de claridad"""
    try:
        contents = await file.read()

        # Imagen original
        nparr = np.frombuffer(contents, np.uint8)
        original = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)

        # Calcular claridad de imagen original
        is_dark, brightness_pct = is_image_dark(original, threshold=45)

        # Imagen procesada (ahora incluye brightness en métricas)
        processed, method_used, metrics, all_results = preprocess_image_best(contents)

        # Obtener brightness de las métricas
        processed_brightness = metrics.get("brightness_processed", brightness_pct)
        brightness_improvement = metrics.get("brightness_improvement", 0)

        # Ajustar tamaños
        h1, w1 = original.shape
        h2, w2 = processed.shape
        max_h = max(h1, h2)

        if h1 != max_h:
            original = cv2.resize(original, (int(w1 * max_h / h1), max_h))
        if h2 != max_h:
            processed = cv2.resize(processed, (int(w2 * max_h / h2), max_h))

        # Añadir espacio superior para información
        header_height = 180
        total_width = original.shape[1] + processed.shape[1]
        total_height = max_h + header_height

        # Crear canvas blanco
        comparison = np.full((total_height, total_width), 255, dtype=np.uint8)

        # Pegar imágenes
        comparison[header_height:header_height + max_h, 0:original.shape[1]] = original
        comparison[header_height:header_height + max_h, original.shape[1]:] = processed

        # Dibujar línea divisoria vertical
        cv2.line(comparison, (original.shape[1], 0), (original.shape[1], total_height), 128, 3)

        # LADO IZQUIERDO - ORIGINAL
        y_pos = draw_text_with_background(
            comparison, 'ORIGINAL', (20, 40),
            font_scale=1.2, thickness=3,
            text_color=(0, 0, 0), bg_color=(255, 255, 255)
        )

        # Estado de claridad
        clarity_text = f'Claridad: {brightness_pct:.1f}%'
        clarity_status = 'OSCURA' if is_dark else 'CLARA'
        clarity_color = (180, 180, 180) if is_dark else (220, 220, 220)

        y_pos = draw_text_with_background(
            comparison, clarity_text, (20, y_pos + 25),
            font_scale=0.8, thickness=2,
            text_color=(0, 0, 0), bg_color=clarity_color
        )

        draw_text_with_background(
            comparison, f'Estado: {clarity_status}', (20, y_pos + 25),
            font_scale=0.7, thickness=2,
            text_color=(255, 255, 255) if is_dark else (0, 0, 0),
            bg_color=(200, 0, 0) if is_dark else (0, 200, 0)
        )

        # LADO DERECHO - PROCESADA
        right_x = original.shape[1] + 20

        y_pos = draw_text_with_background(
            comparison, 'PROCESADA', (right_x, 40),
            font_scale=1.2, thickness=3,
            text_color=(0, 0, 0), bg_color=(255, 255, 255)
        )

        # Método usado
        method_display = method_used.replace('_', ' ').title()
        y_pos = draw_text_with_background(
            comparison, f'Metodo: {method_display}', (right_x, y_pos + 25),
            font_scale=0.7, thickness=2,
            text_color=(0, 0, 0), bg_color=(230, 230, 255)
        )

        # Quality score
        score = metrics["quality_score"]
        score_color = (0, 200, 0) if score >= 75 else (255, 165, 0) if score >= 60 else (200, 0, 0)
        y_pos = draw_text_with_background(
            comparison, f'Score: {score:.1f}%', (right_x, y_pos + 25),
            font_scale=0.8, thickness=2,
            text_color=(255, 255, 255),
            bg_color=score_color
        )

        # Mejora de claridad (ya calculada en métricas)
        improvement_text = f'Mejora: {brightness_improvement:+.1f}%' if brightness_improvement != 0 else 'Sin cambio'
        improvement_color = (200, 255, 200) if brightness_improvement > 0 else (255, 200, 200)

        # Si la mejora es negativa, mostrar advertencia
        if brightness_improvement < 0:
            improvement_text = f'EMPEORÓ: {brightness_improvement:.1f}%'
            improvement_color = (255, 100, 100)

        draw_text_with_background(
            comparison, improvement_text, (right_x, y_pos + 25),
            font_scale=0.7, thickness=2,
            text_color=(255, 255, 255) if brightness_improvement < 0 else (0, 0, 0),
            bg_color=improvement_color
        )

        # Convertir a bytes
        success, buffer = cv2.imencode('.png', comparison)
        if not success:
            raise HTTPException(status_code=500, detail="Error al codificar imagen")

        io_buf = BytesIO(buffer.tobytes())

        return StreamingResponse(
            io_buf,
            media_type="image/png",
            headers={
                "Content-Disposition": f"attachment; filename=comparison_{file.filename}",
                "X-Original-Brightness": str(round(brightness_pct, 2)),
                "X-Is-Dark": str(is_dark),
                "X-Quality-Score": str(round(score, 2))
            }
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/extract-by-rectangles")
async def extract_by_rectangles(file: UploadFile = File(...)):
    """
    Detecta rectángulos en la imagen y extrae texto de cada uno independientemente.
    Optimizado para mejor rendimiento.
    """
    try:
        # Leer imagen
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        # Convertir a escala de grises
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        # Optimización: redimensionar si es muy grande
        h, w = gray.shape
        max_size = 2000
        if h > max_size or w > max_size:
            scale = max_size / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            gray_small = cv2.resize(gray, (new_w, new_h))
            scale_factor = 1/scale
        else:
            gray_small = gray
            scale_factor = 1.0

        # Detectar rectángulos con imagen redimensionada
        rectangles = detect_rectangles(gray_small)
        
        # Ajustar coordenadas al tamaño original
        if scale_factor != 1.0:
            adjusted_rectangles = []
            for rect in rectangles:
                if len(rect) >= 6:
                    x, y, w, h, area, method = rect
                else:
                    x, y, w, h, area = rect[:5]
                    method = "contour"
                
                x = int(x * scale_factor)
                y = int(y * scale_factor) 
                w = int(w * scale_factor)
                h = int(h * scale_factor)
                area = w * h
                adjusted_rectangles.append((x, y, w, h, area, method))
            rectangles = adjusted_rectangles
        
        # Crear visualización simple
        visualization = create_simple_rectangle_visualization(gray, rectangles)
        
        # Convertir visualización a base64
        success, buffer = cv2.imencode('.png', visualization)
        visualization_base64 = base64.b64encode(buffer.tobytes()).decode('utf-8') if success else None

        # Extraer texto por rectángulos si hay suficientes (máximo 10 para evitar lentitud)
        if len(rectangles) >= 1:
            # Limitar procesamiento a primeros 10 rectángulos
            rectangles_to_process = rectangles[:10]
            
            rectangles_data = []
            
            for idx, rect in enumerate(rectangles_to_process):
                try:
                    if len(rect) >= 5:
                        x, y, w, h, area = rect[:5]
                    else:
                        continue
                    
                    # Extraer región con margen
                    margin = 5
                    x1 = max(0, x - margin)
                    y1 = max(0, y - margin)
                    x2 = min(gray.shape[1], x + w + margin)
                    y2 = min(gray.shape[0], y + h + margin)
                    
                    rect_region = gray[y1:y2, x1:x2]
                    
                    if rect_region.size == 0:
                        continue
                    
                    # Procesar región para OCR (versión simplificada)
                    processed_region = process_rectangle_for_ocr_simple(rect_region)
                    
                    # Extraer texto
                    custom_config = r'--oem 3 --psm 6 -l spa'
                    text = pytesseract.image_to_string(processed_region, config=custom_config)
                    
                    # Obtener confianza
                    data = pytesseract.image_to_data(processed_region, config=custom_config, output_type=pytesseract.Output.DICT)
                    confidences = [int(conf) for conf in data['conf'] if conf != '-1']
                    avg_confidence = sum(confidences) / len(confidences) if confidences else 0
                    
                    word_count = len([w for w in text.split() if w.strip()])
                    
                    rectangles_data.append({
                        "rectangle_id": idx + 1,
                        "position": {"x": x, "y": y},
                        "size": {"width": w, "height": h},
                        "text": text.strip(),
                        "word_count": word_count,
                        "ocr_confidence": round(avg_confidence, 2)
                    })
                    
                except Exception as e:
                    print(f"Error procesando rectángulo {idx}: {e}")
                    continue
            
            # Combinar todos los textos
            all_text = "\n\n".join([
                f"[Rectángulo {rect['rectangle_id']}]\n{rect.get('text', '')}"
                for rect in rectangles_data
                if rect.get('text', '').strip()
            ])

            # Calcular estadísticas
            confidences = [rect["ocr_confidence"] for rect in rectangles_data if "ocr_confidence" in rect]
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0
            total_words = sum([rect.get("word_count", 0) for rect in rectangles_data])

            return {
                "filename": file.filename,
                "rectangles_detected": len(rectangles),
                "rectangles_processed": len(rectangles_data),
                "rectangle_details": [
                    {
                        "id": i+1,
                        "position": {"x": x, "y": y},
                        "size": {"width": w, "height": h},
                        "area": area,
                        "detection_method": method if len(rect) > 5 else "contour"
                    }
                    for i, rect in enumerate(rectangles)
                    for x, y, w, h, area, *method in [rect]
                ],
                "rectangles_data": rectangles_data,
                "combined_text": all_text,
                "total_words": total_words,
                "average_ocr_confidence": float(round(avg_confidence, 2)),
                "visualization_base64": visualization_base64,
                "summary": {
                    "high_confidence_rectangles": len([r for r in rectangles_data if r.get("ocr_confidence", 0) >= 70]),
                    "medium_confidence_rectangles": len([r for r in rectangles_data if 50 <= r.get("ocr_confidence", 0) < 70]),
                    "low_confidence_rectangles": len([r for r in rectangles_data if r.get("ocr_confidence", 0) < 50])
                },
                "detection_stats": analyze_rectangle_detection_simple(rectangles, gray.shape)
            }
        
        # Si no hay suficientes rectángulos, procesar imagen completa pero devolver info de detección
        processed_image, method_used, metrics, all_results = preprocess_with_iterative_improvement(image_bytes)

        text = pytesseract.image_to_string(processed_image, lang='spa')
        data = pytesseract.image_to_data(processed_image, lang='spa', output_type=pytesseract.Output.DICT)

        confidences = [float(conf) for conf in data['conf'] if conf != '-1']
        ocr_confidence = sum(confidences) / len(confidences) if confidences else 0.0

        return {
            "filename": file.filename,
            "rectangles_detected": len(rectangles),
            "rectangles_processed": 0,
            "rectangle_details": [
                {
                    "id": i+1,
                    "position": {"x": x, "y": y},
                    "size": {"width": w, "height": h},
                    "area": area,
                    "detection_method": method if len(rect) > 5 else "contour"
                }
                for i, rect in enumerate(rectangles)
                for x, y, w, h, area, *method in [rect]
            ],
            "method": "full_image",
            "full_text": text.strip(),
            "ocr_confidence": float(round(ocr_confidence, 2)),
            "quality_score": metrics["quality_score"],
            "visualization_base64": visualization_base64,
            "detection_stats": analyze_rectangle_detection_simple(rectangles, gray.shape),
            "note": "No se detectaron suficientes rectángulos válidos. Se procesó la imagen completa."
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


def process_rectangle_for_ocr_simple(rect_region):
    """Procesamiento simple y rápido para OCR en rectángulos"""
    try:
        # Upscale solo si es muy pequeño
        h, w = rect_region.shape
        if h < 100 or w < 100:
            scale = max(150/h, 150/w)
            rect_region = cv2.resize(rect_region, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        
        # CLAHE ligero
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(rect_region)
        
        # Threshold simple
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        if np.mean(binary) < 127:
            binary = cv2.bitwise_not(binary)
        
        # Limpieza mínima
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        
        return binary
        
    except Exception:
        # Si falla, devolver threshold simple
        _, binary = cv2.threshold(rect_region, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.mean(binary) < 127:
            binary = cv2.bitwise_not(binary)
        return binary


@app.post("/debug-detection")
async def debug_detection(file: UploadFile = File(...)):
    """
    Endpoint de debug para analizar detección de rectángulos paso a paso
    """
    try:
        # Leer imagen
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        # Convertir a escala de grises
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        debug_info = {
            "filename": file.filename,
            "image_info": {
                "width": gray.shape[1],
                "height": gray.shape[0],
                "total_pixels": gray.shape[0] * gray.shape[1],
                "brightness_avg": float(np.mean(gray)),
                "contrast_std": float(np.std(gray))
            },
            "detection_methods": {}
        }
        
        # Debug método 1: Threshold básico
        try:
            _, binary_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            edges_basic = cv2.Canny(binary_otsu, 50, 150)
            contours_basic, _ = cv2.findContours(edges_basic, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            debug_info["detection_methods"]["basic_otsu"] = {
                "contours_found": len(contours_basic),
                "edge_pixels": int(np.sum(edges_basic > 0)),
                "binary_white_pixels": int(np.sum(binary_otsu > 0))
            }
        except Exception as e:
            debug_info["detection_methods"]["basic_otsu"] = {"error": str(e)}
        
        # Debug método 2: OCR directo
        try:
            custom_config = r'--oem 3 --psm 6 -l spa'
            ocr_data = pytesseract.image_to_data(gray, config=custom_config, output_type=pytesseract.Output.DICT)
            
            # Contar palabras detectadas
            words_detected = len([text for text in ocr_data['text'] if text.strip()])
            high_conf_words = len([conf for conf in ocr_data['conf'] if int(conf) > 60])
            clabe_detected = any("CLABE" in text.upper() for text in ocr_data['text'])
            
            debug_info["detection_methods"]["ocr_direct"] = {
                "total_words": words_detected,
                "high_confidence_words": high_conf_words,
                "clabe_detected": clabe_detected,
                "sample_text": " ".join([text for text in ocr_data['text'] if text.strip()][:10])
            }
        except Exception as e:
            debug_info["detection_methods"]["ocr_direct"] = {"error": str(e)}
        
        # Debug método 3: Análisis de intensidad
        try:
            # Histograma
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
            peaks = []
            for i in range(10, 246):
                if hist[i] > hist[i-5] and hist[i] > hist[i+5]:
                    peaks.append(i)
            
            debug_info["detection_methods"]["intensity_analysis"] = {
                "histogram_peaks": len(peaks),
                "darkest_peak": min(peaks) if peaks else 0,
                "brightest_peak": max(peaks) if peaks else 255,
                "dominant_intensity": int(np.argmax(hist))
            }
        except Exception as e:
            debug_info["detection_methods"]["intensity_analysis"] = {"error": str(e)}
        
        # Ejecutar detección normal
        rectangles = detect_rectangles(gray)
        
        debug_info["final_detection"] = {
            "rectangles_count": len(rectangles),
            "rectangles_summary": [
                {
                    "id": i+1,
                    "area": rect[4],
                    "size": f"{rect[2]}x{rect[3]}",
                    "method": rect[5] if len(rect) > 5 else "unknown"
                }
                for i, rect in enumerate(rectangles[:10])
            ]
        }
        
        # Crear visualización de debug
        vis = create_simple_rectangle_visualization(gray, rectangles)
        success, buffer = cv2.imencode('.png', vis)
        visualization_base64 = base64.b64encode(buffer.tobytes()).decode('utf-8') if success else None
        
        debug_info["visualization_base64"] = visualization_base64
        
        return debug_info

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/count-rectangles")
async def count_rectangles(file: UploadFile = File(...)):
    """
    Cuenta, visualiza rectángulos y extrae texto de cada uno para análisis.
    Optimizado para respuesta rápida con contenido de texto.
    """
    try:
        # Leer imagen
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        # Convertir a escala de grises
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        # Redimensionar imagen si es muy grande (optimización)
        h, w = gray.shape
        max_size = 1500
        scale_factor = 1.0
        
        if h > max_size or w > max_size:
            scale = max_size / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            gray_small = cv2.resize(gray, (new_w, new_h))
            scale_factor = 1/scale
        else:
            gray_small = gray

        # Detectar rectángulos (función optimizada)
        rectangles = detect_rectangles(gray_small)
        
        # Ajustar coordenadas si se redimensionó
        if scale_factor != 1.0:
            adjusted_rectangles = []
            for rect in rectangles:
                if len(rect) >= 6:
                    x, y, w, h, area, method = rect
                    x = int(x * scale_factor)
                    y = int(y * scale_factor)
                    w = int(w * scale_factor)
                    h = int(h * scale_factor)
                    area = w * h
                    adjusted_rectangles.append((x, y, w, h, area, method))
                else:
                    x, y, w, h, area = rect
                    x = int(x * scale_factor)
                    y = int(y * scale_factor)
                    w = int(w * scale_factor)
                    h = int(h * scale_factor)
                    area = w * h
                    adjusted_rectangles.append((x, y, w, h, area, "unknown"))
            rectangles = adjusted_rectangles
        
        # Extraer texto de cada rectángulo
        rectangles_with_text = []
        clabe_found_in = []
        
        for i, rect in enumerate(rectangles):
            try:
                if len(rect) >= 6:
                    x, y, w, h, area, method = rect
                else:
                    x, y, w, h, area = rect[:5]
                    method = "unknown"
                
                # Extraer región con margen
                margin = 5
                x1 = max(0, x - margin)
                y1 = max(0, y - margin)
                x2 = min(gray.shape[1], x + w + margin)
                y2 = min(gray.shape[0], y + h + margin)
                
                rect_region = gray[y1:y2, x1:x2]
                
                if rect_region.size == 0:
                    continue
                
                # Procesar región para OCR (versión simple y rápida)
                processed_region = process_rectangle_for_ocr_simple(rect_region)
                
                # Extraer texto
                custom_config = r'--oem 3 --psm 6 -l spa'
                text = pytesseract.image_to_string(processed_region, config=custom_config)
                text_clean = text.strip()
                
                # Obtener confianza básica
                try:
                    data = pytesseract.image_to_data(processed_region, config=custom_config, output_type=pytesseract.Output.DICT)
                    confidences = [int(conf) for conf in data['conf'] if conf != '-1' and int(conf) > 0]
                    avg_confidence = sum(confidences) / len(confidences) if confidences else 0
                except:
                    avg_confidence = 0
                
                word_count = len([w for w in text_clean.split() if w.strip()])
                
                # Verificar si contiene CLABE
                contains_clabe = "CLABE" in text_clean.upper()
                if contains_clabe:
                    clabe_found_in.append(i + 1)
                
                rectangles_with_text.append({
                    "id": i + 1,
                    "position": {"x": x, "y": y},
                    "size": {"width": w, "height": h},
                    "area": area,
                    "area_percentage": round((area / (gray.shape[0] * gray.shape[1])) * 100, 2),
                    "aspect_ratio": round(max(w, h) / min(w, h), 2),
                    "detection_method": method,
                    "text_content": text_clean,
                    "word_count": word_count,
                    "ocr_confidence": round(avg_confidence, 2),
                    "contains_clabe": contains_clabe,
                    "text_preview": text_clean[:100] + "..." if len(text_clean) > 100 else text_clean
                })
                
            except Exception as e:
                print(f"Error procesando rectángulo {i}: {e}")
                rectangles_with_text.append({
                    "id": i + 1,
                    "position": {"x": x, "y": y},
                    "size": {"width": w, "height": h},
                    "area": area,
                    "detection_method": method,
                    "text_content": "",
                    "word_count": 0,
                    "ocr_confidence": 0,
                    "contains_clabe": False,
                    "error": f"Error extrayendo texto: {str(e)}"
                })
        
        # Crear visualización
        visualization = create_simple_rectangle_visualization(gray, rectangles, clabe_found_in)
        
        # Convertir visualización a base64
        success, buffer = cv2.imencode('.png', visualization)
        if not success:
            raise HTTPException(status_code=500, detail="Error al crear visualización")
        
        visualization_base64 = base64.b64encode(buffer.tobytes()).decode('utf-8')

        # Análisis de contenido
        total_words = sum([rect.get("word_count", 0) for rect in rectangles_with_text])
        high_confidence_rects = len([r for r in rectangles_with_text if r.get("ocr_confidence", 0) >= 70])
        
        return {
            "filename": file.filename,
            "image_dimensions": {
                "width": gray.shape[1],
                "height": gray.shape[0],
                "total_pixels": gray.shape[0] * gray.shape[1]
            },
            "rectangles_count": len(rectangles),
            "rectangles_with_content": rectangles_with_text,
            "clabe_analysis": {
                "clabe_found": len(clabe_found_in) > 0,
                "clabe_in_rectangles": clabe_found_in,
                "total_rectangles_with_clabe": len(clabe_found_in)
            },
            "content_summary": {
                "total_words_extracted": total_words,
                "rectangles_with_text": len([r for r in rectangles_with_text if r.get("word_count", 0) > 0]),
                "high_confidence_rectangles": high_confidence_rects,
                "average_confidence": round(sum([r.get("ocr_confidence", 0) for r in rectangles_with_text]) / len(rectangles_with_text), 2) if rectangles_with_text else 0
            },
            "detection_stats": analyze_rectangle_detection_simple(rectangles, gray.shape),
            "visualization_base64": visualization_base64,
            "success": True
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/process-top-half-clabe")
async def process_top_half_clabe(file: UploadFile = File(...)):
    """
    Procesa la mitad superior de la imagen buscando específicamente la palabra CLABE y el número.

    Optimizado para detectar texto en rectángulos poco claros con zoom agresivo.

    Workflow:
    1. Recorta la imagen verticalmente a la mitad (superior/inferior)
    2. Trabaja con la parte SUPERIOR aplicando zoom ultra agresivo (6000-8000px)
    3. Aplica mejoras especializadas para texto poco claro en rectángulos
    4. Busca la palabra CLABE y el número de 18 dígitos en el texto extraído
    5. Si no encuentra CLABE o calidad < 75%, aplica mejoras más agresivas (hasta 3 intentos)

    Returns:
        JSON con resultados del procesamiento, intentos realizados, texto extraído y número CLABE
    """
    try:
        # Leer imagen
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        # Convertir a escala de grises
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        # Procesar mitad superior con detección de CLABE
        results = process_top_half_with_clabe_detection(
            gray,
            target_quality=75,
            max_attempts=3
        )

        # Crear visualización si hay imagen procesada
        visualization_base64 = None
        if "processed_image" in results:
            success, buffer = cv2.imencode('.png', results["processed_image"])
            if success:
                visualization_base64 = base64.b64encode(buffer.tobytes()).decode('utf-8')

        # Preparar respuesta
        response = {
            "filename": file.filename,
            "success": results.get("success", False),
            "status": results.get("status", ""),
            "clabe_found": results.get("clabe_found", False),
            "clabe_number": results.get("clabe_number", None),
            "final_quality": results.get("final_quality", 0),
            "attempts_made": len(results.get("attempts", [])),
            "attempts_detail": results.get("attempts", []),
            "extracted_text": results.get("final_text", ""),
            "text_length": len(results.get("final_text", "")),
            "best_attempt": results.get("best_result", None),
            "visualization_base64": visualization_base64
        }

        return response

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


def create_simple_rectangle_visualization(gray, rectangles, clabe_rectangles=None):
    """Crea visualización simple y rápida de los rectángulos detectados"""
    # Convertir a color para visualización
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    
    # Colores para diferentes métodos de detección
    colors = {
        "contour": (0, 255, 0),           # Verde
        "table_lines": (255, 0, 0),      # Azul  
        "gradient": (0, 0, 255),         # Rojo
        "banking_text_block": (255, 165, 0),  # Naranja
        "banking_subtle_border": (255, 0, 255),  # Magenta
        "default": (0, 255, 255)         # Cian
    }
    
    # Color especial para rectángulos con CLABE
    clabe_color = (0, 255, 255)  # Amarillo brillante
    
    # Dibujar rectángulos
    for i, rect in enumerate(rectangles):
        if len(rect) >= 6:
            x, y, w, h, area, method = rect
            # Obtener color basado en método
            method_key = method.split('_')[0] if '_' in method else method
            color = colors.get(method_key, colors.get(method, colors["default"]))
        else:
            x, y, w, h, area = rect[:5]
            color = colors["default"]
            method = "unknown"
        
        # Si este rectángulo contiene CLABE, usar color especial
        if clabe_rectangles and (i + 1) in clabe_rectangles:
            color = clabe_color
            thickness = 4  # Más grueso para destacar
        else:
            # Grosor según importancia
            thickness = 3 if "banking" in method or "table" in method else 2
        
        # Dibujar rectángulo
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, thickness)
        
        # Dibujar número de rectángulo
        font_scale = 1.0 if clabe_rectangles and (i + 1) in clabe_rectangles else 0.8
        cv2.putText(vis, f"{i+1}", (x + 5, y + 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 2)
        
        # Marcar con "CLABE" si contiene esa palabra
        if clabe_rectangles and (i + 1) in clabe_rectangles:
            cv2.putText(vis, "CLABE", (x + 5, y + 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, clabe_color, 2)
        
        # Dibujar tipo de detección abreviado
        method_short = method[:6] if len(method) > 6 else method
        cv2.putText(vis, method_short, (x + 5, y + h - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    # Agregar contador y leyenda
    cv2.putText(vis, f"Rectangulos: {len(rectangles)}", 
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    
    # Mostrar si se encontró CLABE
    if clabe_rectangles:
        clabe_text = f"CLABE encontrado en: {clabe_rectangles}"
        cv2.putText(vis, clabe_text, 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, clabe_color, 2)
    
    # Agregar leyenda de métodos usados
    legend_y = 90 if clabe_rectangles else 60
    methods_used = set()
    for rect in rectangles:
        if len(rect) >= 6:
            method = rect[5]
            method_key = method.split('_')[0] if '_' in method else method
            methods_used.add(method_key)
    
    for method in methods_used:
        color = colors.get(method, colors["default"])
        count = len([r for r in rectangles if len(r) >= 6 and method in r[5]])
        cv2.putText(vis, f"{method}: {count}", 
                   (10, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        legend_y += 20
    
    return vis


def analyze_rectangle_detection_simple(rectangles, img_shape):
    """Análisis simple y rápido de detección de rectángulos"""
    if not rectangles:
        return {
            "total_rectangles": 0,
            "analysis": "No se detectaron rectángulos",
            "status": "sin_rectangulos"
        }
    
    h, w = img_shape
    img_area = h * w
    
    # Análisis básico
    areas = []
    for rect in rectangles:
        if len(rect) >= 5:
            areas.append(rect[4])
    
    if not areas:
        return {
            "total_rectangles": len(rectangles),
            "analysis": "Rectángulos detectados sin área válida",
            "status": "detectados"
        }
    
    avg_area_percent = (sum(areas) / len(areas) / img_area) * 100
    
    # Clasificación simple
    if len(rectangles) > 10:
        status = "muchos_rectangulos"
        analysis = "Se detectaron muchos rectángulos"
    elif len(rectangles) < 3:
        status = "pocos_rectangulos" 
        analysis = "Se detectaron pocos rectángulos"
    else:
        status = "cantidad_normal"
        analysis = "Cantidad normal de rectángulos detectados"
    
    return {
        "total_rectangles": len(rectangles),
        "average_area_percent": round(avg_area_percent, 2),
        "analysis": analysis,
        "status": status
    }


@app.post("/process-rotation-table-clabe")
async def process_rotation_table_clabe(file: UploadFile = File(...)):
    """
    Procesa imagen con rotación y detección de tablas específicas para encontrar CLABE.

    Aplica zoom, rotación (0°, 45°, -45°, 90°) y mejoras en escala de grises a rectángulos específicos.

    Workflow:
    1. Recorta la imagen verticalmente (trabaja con mitad superior)
    2. Prueba múltiples rotaciones de la imagen
    3. Para cada rotación, detecta rectángulos tipo tabla
    4. Procesa cada rectángulo con mejoras agresivas en escala de grises:
       - Upscaling ultra agresivo (8000px)
       - Gamma correction fuerte (0.55)
       - CLAHE extremo (clipLimit=10.0)
       - Sharpening extremo
       - Binarización triple (OTSU + percentil + adaptativo)
    5. Busca palabra CLABE y número de 18 dígitos en cada rectángulo
    6. Retorna el mejor resultado (calidad > 75%)

    Optimizado para tablas bancarias con texto apenas visible.

    Returns:
        JSON con resultados detallados por rotación, rectángulo procesado y texto extraído
    """
    try:
        # Leer imagen
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        # Convertir a escala de grises
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        # Procesar con rotación y detección de tablas
        results = process_with_rotation_and_table_detection(
            gray,
            target_quality=75,
            max_rotations=4
        )

        # Crear visualización si hay imagen procesada
        visualization_base64 = None
        if "processed_image" in results:
            success, buffer = cv2.imencode('.png', results["processed_image"])
            if success:
                visualization_base64 = base64.b64encode(buffer.tobytes()).decode('utf-8')

        # Preparar respuesta completa
        response = {
            "filename": file.filename,
            "success": results.get("success", False),
            "status": results.get("status", ""),
            "clabe_found": results.get("clabe_found", False),
            "clabe_number": results.get("clabe_number", None),
            "final_quality": results.get("final_quality", 0),
            "best_rotation_angle": results.get("best_rotation", None),
            "best_rectangle": results.get("best_rectangle", None),
            "extracted_text": results.get("final_text", ""),
            "text_length": len(results.get("final_text", "")),
            "rotations_tested": results.get("rotations_tested", []),
            "total_rotations": len(results.get("rotations_tested", [])),
            "visualization_base64": visualization_base64
        }

        return response

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/process-right-zoom")
async def process_right_zoom(file: UploadFile = File(...), zoom: int = 1):
    """
    Procesa los primeros 3/4 de la imagen sin zoom.

    Workflow:
    1. Divide la imagen en 4 partes horizontales
    2. Toma las primeras 3 partes (75% de la imagen, descarta último 25%)
    3. Sin zoom (default 1x)
    4. Aplica mejoras:
       - Bilateral filter + denoising moderado (reducción de ruido)
       - Gamma correction (1.2 - negros muy claros/grises)
       - CLAHE muy suave (clipLimit=2.0)
       - Ajuste de contraste/brillo muy suave (alpha=1.05, beta=20)
       - Sharpening muy suave (evita empalme de palabras)
       - Binarización muy suave (threshold 55% para negros menos intensos)
       - Sin morfología (evita empalme de palabras)

    Args:
        file: Imagen a procesar
        zoom: Factor de zoom (default 1)

    Returns:
        Imagen mejorada en base64
    """
    try:
        # Leer imagen
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        # Convertir a escala de grises
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        # Procesar mitad derecha con zoom
        processed = process_right_half_with_zoom(gray, zoom_factor=zoom)

        # Codificar imagen a base64
        success, buffer = cv2.imencode('.png', processed)
        if not success:
            raise HTTPException(status_code=500, detail="Error al codificar imagen")

        image_base64 = base64.b64encode(buffer.tobytes()).decode('utf-8')

        # Información de la imagen procesada
        h, w = processed.shape
        original_h, original_w = gray.shape

        return {
            "filename": file.filename,
            "zoom_factor": zoom,
            "original_size": {"width": original_w, "height": original_h},
            "right_half_size": {"width": original_w // 2, "height": original_h},
            "processed_size": {"width": w, "height": h},
            "image_base64": image_base64
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/process-right-zoom-download")
async def process_right_zoom_download(file: UploadFile = File(...), zoom: int = 1):
    """
    Procesa SOLO LA MITAD DERECHA (50%) de la imagen con mejoras optimizadas para OCR.

    Workflow mejorado:
    1. Color matching con contraste mejorado
    2. Denoising conservador (preserva detalles de texto)
    3. Convierte a escala de grises
    4. Divide imagen en 2 mitades y toma MITAD DERECHA (50%)
    5. Denoising ligero en escala de grises
    6. Sharpening para bordes de texto más nítidos
    7. CLAHE agresivo (contraste máximo)
    8. Gaussian blur pre-threshold
    9. Threshold adaptativo optimizado (blockSize 21)
    10. Dilatación agresiva (texto más grueso y legible)
    11. Morfología opening y closing
    12. Suavizado final

    Args:
        file: Imagen a procesar
        zoom: Factor de zoom (default 1)

    Returns:
        Imagen PNG como descarga directa con texto mejorado para OCR
    """
    try:
        # Leer imagen
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        # PASO 1: Color matching con contraste mejorado
        img = match_colors_to_reference(img)

        # PASO 2: Denoising conservador en color (preservar detalles)
        img = cv2.fastNlMeansDenoisingColored(img, None, h=3, hColor=3, templateWindowSize=7, searchWindowSize=21)

        # PASO 3: Convertir a grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # PASO 4: Dividir en 2 mitades y tomar SOLO LA MITAD DERECHA
        left_half, right_half = split_image_in_half(gray)
        processed = right_half.copy()

        # PASO 5: Aplicar zoom si es necesario
        if zoom != 1:
            h, w = processed.shape
            new_w = int(w * zoom)
            new_h = int(h * zoom)
            processed = cv2.resize(processed, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        # PASO 6: Denoising ligero en escala de grises
        processed = cv2.fastNlMeansDenoising(processed, h=7, templateWindowSize=7, searchWindowSize=21)

        # PASO 7: Sharpening para mejorar bordes de texto
        kernel_sharpen = np.array([[-1,-1,-1],
                                   [-1, 9,-1],
                                   [-1,-1,-1]])
        sharpened = cv2.filter2D(processed, -1, kernel_sharpen)
        processed = cv2.addWeighted(processed, 0.5, sharpened, 0.5, 0)

        # PASO 8: CLAHE agresivo para máximo contraste
        clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(processed)

        # PASO 9: Gaussian blur antes de threshold (mejor binarización)
        blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)

        # PASO 10: Threshold adaptativo con parámetros optimizados
        binary = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=21,
            C=8
        )

        # PASO 11: Invertir temporalmente para dilatar el texto
        inverted = cv2.bitwise_not(binary)

        # PASO 12: Dilatación más agresiva para texto más grueso y legible
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        inverted = cv2.dilate(inverted, kernel_dilate, iterations=2)

        # PASO 13: Volver a invertir
        binary = cv2.bitwise_not(inverted)

        # PASO 14: Morfología opening para eliminar ruido pequeño
        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=1)

        # PASO 15: Closing para conectar componentes de texto
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=1)

        # PASO 16: Filtro de mediana final para suavizar resultado
        binary = cv2.medianBlur(binary, 3)

        # PASO 17: Verificar orientación
        if np.mean(binary) < 127:
            binary = cv2.bitwise_not(binary)

        # Codificar imagen a PNG
        success, buffer = cv2.imencode('.png', binary)
        if not success:
            raise HTTPException(status_code=500, detail="Error al codificar imagen")

        # Retornar como descarga
        return Response(
            content=buffer.tobytes(),
            media_type="image/png",
            headers={
                "Content-Disposition": f"attachment; filename=processed_right_half_zoom{zoom}x.png"
            }
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/process-right-zoom-with-validation")
async def process_right_zoom_with_validation(file: UploadFile = File(...), zoom: int = 1):
    """
    Procesa MITAD DERECHA (50%) con mejoras optimizadas y valida OCR con palabras clave.

    Palabras clave validadas:
    - Periodo
    - Fecha de corte
    - No. de cuenta
    - No. cliente
    - R.F.C
    - No. cuenta CLABE

    Workflow mejorado:
    1. Color matching con contraste mejorado
    2. Denoising conservador (preserva detalles)
    3. Divide imagen y toma MITAD DERECHA (50%)
    4. Sharpening para bordes nítidos
    5. CLAHE agresivo para máximo contraste
    6. Threshold adaptativo optimizado
    7. Dilatación agresiva para texto legible
    8. Morfología para limpieza
    9. OCR con Tesseract
    10. Validación de palabras clave

    Args:
        file: Imagen a procesar
        zoom: Factor de zoom (default 1)

    Returns:
        JSON con score, keywords encontradas/faltantes, texto extraído e imagen base64
    """
    try:
        # Leer imagen
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        # PASO 1: Color matching con contraste mejorado
        img = match_colors_to_reference(img)

        # PASO 2: Denoising conservador en color (preservar detalles)
        img = cv2.fastNlMeansDenoisingColored(img, None, h=3, hColor=3, templateWindowSize=7, searchWindowSize=21)

        # PASO 3: Convertir a grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # PASO 4: Dividir en 2 mitades y tomar SOLO LA MITAD DERECHA
        left_half, right_half = split_image_in_half(gray)
        processed = right_half.copy()

        # PASO 5: Aplicar zoom si es necesario
        if zoom != 1:
            h, w = processed.shape
            new_w = int(w * zoom)
            new_h = int(h * zoom)
            processed = cv2.resize(processed, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        # PASO 6: Denoising ligero en escala de grises
        processed = cv2.fastNlMeansDenoising(processed, h=7, templateWindowSize=7, searchWindowSize=21)

        # PASO 7: Sharpening para mejorar bordes de texto
        kernel_sharpen = np.array([[-1,-1,-1],
                                   [-1, 9,-1],
                                   [-1,-1,-1]])
        sharpened = cv2.filter2D(processed, -1, kernel_sharpen)
        processed = cv2.addWeighted(processed, 0.5, sharpened, 0.5, 0)

        # PASO 8: CLAHE agresivo para máximo contraste
        clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(processed)

        # PASO 9: Gaussian blur antes de threshold (mejor binarización)
        blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)

        # PASO 10: Threshold adaptativo con parámetros optimizados
        binary = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=21,
            C=8
        )

        # PASO 11: Invertir temporalmente para dilatar el texto
        inverted = cv2.bitwise_not(binary)

        # PASO 12: Dilatación más agresiva para texto más grueso y legible
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        inverted = cv2.dilate(inverted, kernel_dilate, iterations=2)

        # PASO 13: Volver a invertir
        binary = cv2.bitwise_not(inverted)

        # PASO 14: Morfología opening para eliminar ruido pequeño
        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=1)

        # PASO 15: Closing para conectar componentes de texto
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=1)

        # PASO 16: Filtro de mediana final para suavizar resultado
        binary = cv2.medianBlur(binary, 3)

        # PASO 17: Verificar orientación
        if np.mean(binary) < 127:
            binary = cv2.bitwise_not(binary)

        # PASO 18: Validar con OCR
        validation_result = validate_table_ocr(binary)

        # PASO 19: Convertir imagen a base64
        success, buffer = cv2.imencode('.png', binary)
        if success:
            import base64
            img_base64 = base64.b64encode(buffer.tobytes()).decode('utf-8')
        else:
            img_base64 = None

        # PASO 20: Preparar respuesta
        response = {
            "score": validation_result["score"],
            "is_valid": validation_result["is_valid"],
            "found_keywords": validation_result["found_keywords"],
            "missing_keywords": validation_result["missing_keywords"],
            "extracted_text": validation_result["extracted_text"],
            "total_keywords": validation_result["total_keywords"],
            "found_count": validation_result["found_count"],
            "zoom_used": zoom,
            "region": "right_half_50_percent",
            "recommendation": "APTO para procesamiento" if validation_result["is_valid"] else "REQUIERE ajustes o zoom diferente",
            "image_base64": img_base64
        }

        return JSONResponse(content=response)

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/process-table-region-download")
async def process_table_region_download(file: UploadFile = File(...), zoom: int = 1, vertical_end: float = 0.4):
    """
    Extrae región de tabla combinando corte horizontal (mitad derecha 50%) y vertical (40% desde arriba).

    Workflow optimizado para texto legible:
    1. Color matching con contraste mejorado
    2. Denoising conservador (preserva detalles)
    3. Convierte a escala de grises
    4. CORTE HORIZONTAL: Extrae mitad derecha (50%)
    5. CORTE VERTICAL: Extrae región desde arriba hasta 40% de altura
    6. Aplicar zoom (configurable, útil para texto pequeño)
    7. Denoising muy ligero (preserva detalles)
    8. CLAHE para contraste
    9. Threshold adaptativo para texto pequeño
    10. Dilatación mínima (evita manchas)
    11. Morfología opening ligera

    Args:
        file: Imagen a procesar
        zoom: Factor de zoom para ampliar región (default 1, recomendado 2-3 para texto pequeño)
        vertical_end: Porcentaje vertical final desde arriba (default 0.4 = 40%)

    Returns:
        PNG binario de la región de tabla procesada con texto legible
    """
    try:
        # Leer imagen
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        # PASO 1: Color matching con contraste mejorado
        img = match_colors_to_reference(img)

        # PASO 2: Denoising conservador en color (preservar detalles)
        img = cv2.fastNlMeansDenoisingColored(img, None, h=3, hColor=3, templateWindowSize=7, searchWindowSize=21)

        # PASO 3: Convertir a grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # PASO 4: CORTE HORIZONTAL - Dividir y tomar mitad derecha (50%)
        left_half, right_half = split_image_in_half(gray)

        # PASO 5: CORTE VERTICAL - Extraer región desde arriba hasta 60% de altura
        table_region = extract_vertical_region(right_half, start_percentage=0.0, end_percentage=vertical_end)
        processed = table_region.copy()

        # PASO 6: Aplicar zoom si es necesario
        if zoom != 1:
            h, w = processed.shape
            new_w = int(w * zoom)
            new_h = int(h * zoom)
            processed = cv2.resize(processed, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        # PASO 7: Denoising muy ligero (preservar detalles de texto)
        processed = cv2.fastNlMeansDenoising(processed, h=5, templateWindowSize=7, searchWindowSize=21)

        # PASO 8: CLAHE para mejorar contraste
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(processed)

        # PASO 9: Threshold adaptativo con parámetros para texto pequeño
        binary = cv2.adaptiveThreshold(
            enhanced,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=11,
            C=5
        )

        # PASO 10: Invertir temporalmente para dilatar el texto
        inverted = cv2.bitwise_not(binary)

        # PASO 11: Dilatación muy ligera para engrosar texto sin crear manchas
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
        inverted = cv2.dilate(inverted, kernel_dilate, iterations=1)

        # PASO 12: Volver a invertir
        binary = cv2.bitwise_not(inverted)

        # PASO 13: Morfología opening ligera (solo eliminar píxeles aislados)
        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=1)

        # PASO 14: Verificar orientación
        if np.mean(binary) < 127:
            binary = cv2.bitwise_not(binary)

        # Codificar imagen a PNG
        success, buffer = cv2.imencode('.png', binary)
        if not success:
            raise HTTPException(status_code=500, detail="Error al codificar imagen")

        # Retornar como descarga
        return Response(
            content=buffer.tobytes(),
            media_type="image/png",
            headers={
                "Content-Disposition": f"attachment; filename=table_region_vertical{int(vertical_end*100)}pct_zoom{zoom}x.png"
            }
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/process-table-region-with-validation")
async def process_table_region_with_validation(file: UploadFile = File(...), zoom: int = 1, vertical_end: float = 0.75):
    """
    Extrae región de tabla (mitad derecha + 75% vertical) y valida con OCR.

    Palabras clave validadas (normalización a minúsculas automática):
    - Periodo
    - Fecha de corte
    - No. de cuenta
    - No. cliente
    - R.F.C
    - No. cuenta CLABE

    Workflow optimizado para texto legible y OCR:
    1. Color matching mejorado
    2. Denoising conservador
    3. CORTE HORIZONTAL: Mitad derecha (50%)
    4. CORTE VERTICAL: Región desde arriba hasta 75% de altura
    5. Aplicar zoom (configurable, recomendado 2-3 para texto pequeño)
    6. Denoising muy ligero (preserva detalles)
    7. CLAHE para contraste
    8. Threshold adaptativo para texto pequeño
    9. Dilatación mínima (evita manchas)
    10. Morfología opening ligera
    11. OCR con Tesseract (español)
    12. Validación de keywords con normalización automática a minúsculas

    Args:
        file: Imagen a procesar
        zoom: Factor de zoom para ampliar región (default 1, recomendado 2-3 para OCR)
        vertical_end: Porcentaje vertical final desde arriba (default 0.75 = 75%)

    Returns:
        JSON con score, keywords encontradas/faltantes, texto extraído e imagen base64
    """
    try:
        # Leer imagen
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        # PASO 1: Color matching con contraste mejorado
        img = match_colors_to_reference(img)

        # PASO 2: Denoising conservador en color (preservar detalles)
        img = cv2.fastNlMeansDenoisingColored(img, None, h=3, hColor=3, templateWindowSize=7, searchWindowSize=21)

        # PASO 3: Convertir a grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # PASO 4: CORTE HORIZONTAL - Dividir y tomar mitad derecha (50%)
        left_half, right_half = split_image_in_half(gray)

        # PASO 5: CORTE VERTICAL - Extraer región desde arriba hasta 60% de altura
        table_region = extract_vertical_region(right_half, start_percentage=0.0, end_percentage=vertical_end)
        processed = table_region.copy()

        # PASO 6: Aplicar zoom si es necesario
        if zoom != 1:
            h, w = processed.shape
            new_w = int(w * zoom)
            new_h = int(h * zoom)
            processed = cv2.resize(processed, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        # PASO 7: Denoising muy ligero (preservar detalles de texto)
        processed = cv2.fastNlMeansDenoising(processed, h=5, templateWindowSize=7, searchWindowSize=21)

        # PASO 8: CLAHE para mejorar contraste
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(processed)

        # PASO 9: Threshold adaptativo con parámetros para texto pequeño
        binary = cv2.adaptiveThreshold(
            enhanced,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=11,
            C=5
        )

        # PASO 10: Invertir temporalmente para dilatar el texto
        inverted = cv2.bitwise_not(binary)

        # PASO 11: Dilatación muy ligera para engrosar texto sin crear manchas
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
        inverted = cv2.dilate(inverted, kernel_dilate, iterations=1)

        # PASO 12: Volver a invertir
        binary = cv2.bitwise_not(inverted)

        # PASO 13: Morfología opening ligera (solo eliminar píxeles aislados)
        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=1)

        # PASO 14: Verificar orientación
        if np.mean(binary) < 127:
            binary = cv2.bitwise_not(binary)

        # PASO 15: Validar con OCR
        validation_result = validate_table_ocr(binary)

        # PASO 16: Convertir imagen a base64
        success, buffer = cv2.imencode('.png', binary)
        if success:
            import base64
            img_base64 = base64.b64encode(buffer.tobytes()).decode('utf-8')
        else:
            img_base64 = None

        # PASO 17: Preparar respuesta
        response = {
            "score": validation_result["score"],
            "is_valid": validation_result["is_valid"],
            "found_keywords": validation_result["found_keywords"],
            "missing_keywords": validation_result["missing_keywords"],
            "extracted_text": validation_result["extracted_text"],
            "total_keywords": validation_result["total_keywords"],
            "found_count": validation_result["found_count"],
            "zoom_used": zoom,
            "vertical_end": vertical_end,
            "region": f"right_half_50pct_vertical_{int(vertical_end*100)}pct",
            "recommendation": "APTO para procesamiento" if validation_result["is_valid"] else "REQUIERE ajustes o zoom diferente",
            "image_base64": img_base64
        }

        return JSONResponse(content=response)

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/process-payroll-ocr")
async def process_payroll_ocr(
    file: UploadFile = File(...),
    zoom: int = 2,
    apply_table_detection: bool = True,
    vertical_crop: float = 0.6
):
    """
    Procesa recibos de nómina/payroll con mejoras de color y detección automática de tablas.

    Pipeline de procesamiento optimizado para recibos de nómina:
    1. Carga de imagen
    2. Evaluación de calidad inicial (target: >= 70%)
    3. Preprocesamiento agresivo si calidad < 70%
    4. Mejora de color con imagen de referencia
    5. Denoising conservador en color
    6. Oscurecimiento de texto en 5% (mejora de legibilidad)
    7. Conversión a escala de grises
    8. Corte horizontal (60% superior por defecto)
    9. Detección y procesamiento automático de tablas (opcional)
       9a. Si apply_table_detection=True: Aplicar tono negro agresivo al texto (25% más oscuro)
    10. Aplicación de zoom
    11. Denoising ligero en escala de grises
    12. CLAHE para contraste local
    13. Adaptive thresholding
    14. Operaciones morfológicas (dilation + opening)
    15. Validación OCR con keywords de nómina (mejorada con tono negro)
    16. Generación de imagen procesada para descarga

    Keywords validadas: Fecha, Emisor, Receptor, RFC, CURP, Regimen, No.empleado,
    Estado, Fecha de Pago, Percepciones, Deducciones, Tipo, Clave, Concepto,
    Importe, Gravado, Excento

    MEJORA DE DETECCIÓN:
    Cuando apply_table_detection=True, se aplica un tono negro agresivo (25% más oscuro)
    al texto después del procesamiento de tablas. Esto mejora significativamente la
    detección de keywords por OCR al aumentar el contraste texto/fondo.

    Args:
        file: Imagen de recibo de nómina a procesar
        zoom: Factor de zoom (default 2x, optimizado para texto pequeño)
        apply_table_detection: Si True, aplica detección automática de tablas + tono negro (default True)
        vertical_crop: Porcentaje vertical a conservar desde arriba (0.6 = 60% superior, 1.0 = sin corte)

    Returns:
        Imagen PNG procesada como descarga
        Nombre del archivo: payroll_processed_q{quality}_zoom{zoom}_crop{pct}.png
    """
    try:
        # Paso 1: Leer imagen
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        print(f"Imagen original: {img.shape[1]}x{img.shape[0]}")

        # Paso 2: Evaluación de calidad inicial
        gray_temp = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        quality_metrics = evaluate_image_quality(gray_temp, None)
        initial_quality = quality_metrics["quality_score"]

        print(f"Calidad inicial: {initial_quality:.2f}%")

        # Paso 3: Si calidad < 70%, aplicar preprocesamiento agresivo
        if initial_quality < 70.0:
            print("Calidad < 70%, aplicando preprocesamiento agresivo")
            # Aplicar mejora de brillo y texto
            gray_temp = enhance_brightness_and_text(gray_temp)

            # Upscaling si la imagen es pequeña
            height, width = gray_temp.shape
            if height < 1500 or width < 1500:
                scale = max(2000 / height, 2000 / width)
                gray_temp = cv2.resize(gray_temp, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
                # Recrear imagen en color del mismo tamaño
                img = cv2.resize(img, (gray_temp.shape[1], gray_temp.shape[0]), interpolation=cv2.INTER_LANCZOS4)
                print(f"Imagen escalada a: {img.shape[1]}x{img.shape[0]}")

        # Paso 4: Mejora de color con imagen de referencia
        img = match_colors_to_reference(img)
        print("Color matching aplicado")

        # Paso 5: Denoising conservador en color
        img = cv2.fastNlMeansDenoisingColored(
            img, None, h=3, hColor=3,
            templateWindowSize=7, searchWindowSize=21
        )
        print("Denoising en color aplicado")

        # Paso 6: Oscurecer texto 5% ANTES de conversión a escala de grises
        # Convertir a escala de grises primero para aplicar oscurecimiento
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = darken_text_5_percent(gray)
        print("Texto oscurecido en 5%")

        # Paso 7: Conversión a escala de grises (ya convertido en paso 6)
        # gray ya está en escala de grises

        # Paso 8: Corte horizontal (conservar porcentaje superior)
        if vertical_crop < 1.0:
            original_height = gray.shape[0]
            gray = extract_vertical_region(gray, start_percentage=0.0, end_percentage=vertical_crop)
            new_height = gray.shape[0]
            print(f"Corte horizontal aplicado: {int(vertical_crop*100)}% superior ({original_height}px -> {new_height}px)")
        else:
            print("Sin corte horizontal (vertical_crop = 1.0)")

        # Paso 9: Detección y procesamiento automático de tablas
        if apply_table_detection:
            print("Aplicando detección automática de tablas...")
            gray = process_table_regions_auto(gray)
            print("Procesamiento de tablas completado")

            # Aplicar tono negro agresivo al texto para mejorar detección de keywords
            print("Aplicando tono negro al texto para mejor OCR...")
            gray = apply_black_tone_to_text(gray)
            print("Tono negro aplicado - mejora de contraste texto/fondo")

        # Paso 10: Aplicar zoom si especificado
        if zoom != 1:
            h, w = gray.shape
            new_w = int(w * zoom)
            new_h = int(h * zoom)
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
            print(f"Zoom {zoom}x aplicado: {new_w}x{new_h}")

        # Paso 11: Denoising ligero en escala de grises
        gray = cv2.fastNlMeansDenoising(
            gray, None, h=5,
            templateWindowSize=7, searchWindowSize=21
        )
        print("Denoising en escala de grises aplicado")

        # Paso 12: CLAHE para contraste local
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        print("CLAHE aplicado")

        # Paso 13: Adaptive thresholding
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 5
        )
        print("Adaptive threshold aplicado")

        # Paso 14: Operaciones morfológicas
        # Invertir para dilatar texto
        binary = cv2.bitwise_not(binary)

        # Dilation ligera
        kernel_dil = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
        binary = cv2.dilate(binary, kernel_dil, iterations=1)

        # Invertir de vuelta
        binary = cv2.bitwise_not(binary)

        # Opening para limpiar
        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=1)
        print("Operaciones morfológicas aplicadas")

        # Asegurar fondo blanco
        mean_val = np.mean(binary)
        if mean_val < 127:
            binary = cv2.bitwise_not(binary)
            print("Imagen invertida para fondo blanco")

        # Paso 15: Validación OCR con keywords de nómina
        validation_result = validate_payroll_ocr(binary)

        print(f"Validación OCR: {validation_result['score']:.2f}% ({validation_result['found_count']}/{validation_result['total_keywords']} keywords)")
        print(f"Keywords encontradas: {', '.join(validation_result['found_keywords'])}")

        if validation_result['missing_keywords']:
            print(f"Keywords faltantes: {', '.join(validation_result['missing_keywords'])}")

        # Re-evaluar calidad final
        final_quality = evaluate_image_quality(binary, gray_temp)["quality_score"]
        print(f"Calidad final: {final_quality:.2f}%")

        # Paso 16: Generar imagen procesada para descarga
        # Convertir imagen procesada a bytes PNG
        success, img_encoded = cv2.imencode('.png', binary)

        if not success:
            raise HTTPException(status_code=500, detail="Error al codificar imagen")

        img_bytes = img_encoded.tobytes()

        # Generar nombre de archivo descriptivo
        crop_pct = int(vertical_crop * 100)
        filename = f"payroll_processed_q{int(final_quality)}_zoom{zoom}_crop{crop_pct}.png"

        # Retornar como descarga
        return Response(
            content=img_bytes,
            media_type="image/png",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Quality-Score": str(round(final_quality, 2)),
                "X-OCR-Score": str(round(validation_result['score'], 2)),
                "X-Keywords-Found": str(validation_result['found_count']),
                "X-Keywords-Total": str(validation_result['total_keywords']),
                "X-Is-Valid": str(validation_result['is_valid']),
                "X-Vertical-Crop": str(vertical_crop),
                "X-Zoom": str(zoom)
            }
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/process-payroll-ocr-text")
async def process_payroll_ocr_text(
    file: UploadFile = File(...),
    zoom: int = 2,
    apply_table_detection: bool = True,
    vertical_crop: float = 0.6,
    include_image: bool = False
):
    """
    Procesa recibos de nómina y retorna el texto extraído en formato JSON.

    Usa el MISMO pipeline de procesamiento que /process-payroll-ocr pero en lugar
    de retornar la imagen PNG, extrae y retorna el texto completo en JSON.

    Pipeline de procesamiento optimizado (igual que /process-payroll-ocr):
    1. Carga de imagen
    2. Evaluación de calidad inicial (target: >= 70%)
    3. Preprocesamiento agresivo si calidad < 70%
    4. Mejora de color con imagen de referencia
    5. Denoising conservador en color
    6. Oscurecimiento de texto en 5% (mejora de legibilidad)
    7. Conversión a escala de grises
    8. Corte horizontal (60% superior por defecto)
    9. Detección y procesamiento automático de tablas (opcional)
       9a. Si apply_table_detection=True: Aplicar tono negro agresivo al texto (25% más oscuro)
    10. Aplicación de zoom
    11. Denoising ligero en escala de grises
    12. CLAHE para contraste local
    13. Adaptive thresholding
    14. Operaciones morfológicas (dilation + opening)
    15. Validación OCR con keywords de nómina (mejorada con tono negro)
    16. Extracción de texto completo con Tesseract
    17. Generación de respuesta JSON

    Keywords validadas: Fecha, Emisor, Receptor, RFC, CURP, Regimen, No.empleado,
    Estado, Fecha de Pago, Percepciones, Deducciones, Tipo, Clave, Concepto,
    Importe, Gravado, Excento

    Args:
        file: Imagen de recibo de nómina a procesar
        zoom: Factor de zoom (default 2x, optimizado para texto pequeño)
        apply_table_detection: Si True, aplica detección automática de tablas + tono negro (default True)
        vertical_crop: Porcentaje vertical a conservar desde arriba (0.6 = 60% superior, 1.0 = sin corte)
        include_image: Si True, incluye la imagen procesada en base64 en la respuesta (default False)

    Returns:
        JSON con:
        - extracted_text: Texto completo extraído
        - validation: Resultado de validación de keywords
        - quality_metrics: Métricas de calidad de la imagen
        - processing_params: Parámetros usados en el procesamiento
        - image_base64: Imagen procesada en base64 (solo si include_image=True)
    """
    try:
        # ====== MISMO PIPELINE QUE /process-payroll-ocr ======

        # Paso 1: Leer imagen
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        print(f"Imagen original: {img.shape[1]}x{img.shape[0]}")

        # Paso 2: Evaluación de calidad inicial
        gray_temp = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        quality_metrics = evaluate_image_quality(gray_temp, None)
        initial_quality = quality_metrics["quality_score"]

        print(f"Calidad inicial: {initial_quality:.2f}%")

        # Paso 3: Si calidad < 70%, aplicar preprocesamiento agresivo
        if initial_quality < 70.0:
            print("Calidad < 70%, aplicando preprocesamiento agresivo")
            gray_temp = enhance_brightness_and_text(gray_temp)
            height, width = gray_temp.shape
            if height < 1500 or width < 1500:
                scale = max(2000 / height, 2000 / width)
                gray_temp = cv2.resize(gray_temp, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
                img = cv2.resize(img, (gray_temp.shape[1], gray_temp.shape[0]), interpolation=cv2.INTER_LANCZOS4)
                print(f"Imagen escalada a: {img.shape[1]}x{img.shape[0]}")

        # Paso 4: Mejora de color con imagen de referencia
        img = match_colors_to_reference(img)
        print("Color matching aplicado")

        # Paso 5: Denoising conservador en color
        img = cv2.fastNlMeansDenoisingColored(
            img, None, h=3, hColor=3,
            templateWindowSize=7, searchWindowSize=21
        )
        print("Denoising en color aplicado")

        # Paso 6: Oscurecer texto 5%
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = darken_text_5_percent(gray)
        print("Texto oscurecido en 5%")

        # Paso 8: Corte horizontal
        if vertical_crop < 1.0:
            original_height = gray.shape[0]
            gray = extract_vertical_region(gray, start_percentage=0.0, end_percentage=vertical_crop)
            new_height = gray.shape[0]
            print(f"Corte horizontal aplicado: {int(vertical_crop*100)}% superior ({original_height}px -> {new_height}px)")
        else:
            print("Sin corte horizontal (vertical_crop = 1.0)")

        # Paso 9: Detección y procesamiento automático de tablas
        if apply_table_detection:
            print("Aplicando detección automática de tablas...")
            gray = process_table_regions_auto(gray)
            print("Procesamiento de tablas completado")

            # Aplicar tono negro agresivo
            print("Aplicando tono negro al texto para mejor OCR...")
            gray = apply_black_tone_to_text(gray)
            print("Tono negro aplicado - mejora de contraste texto/fondo")

        # Paso 10: Aplicar zoom
        if zoom != 1:
            h, w = gray.shape
            new_w = int(w * zoom)
            new_h = int(h * zoom)
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
            print(f"Zoom {zoom}x aplicado: {new_w}x{new_h}")

        # Paso 11: Denoising ligero
        gray = cv2.fastNlMeansDenoising(
            gray, None, h=5,
            templateWindowSize=7, searchWindowSize=21
        )
        print("Denoising en escala de grises aplicado")

        # Paso 12: CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        print("CLAHE aplicado")

        # Paso 13: Adaptive thresholding
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 5
        )
        print("Adaptive threshold aplicado")

        # Paso 14: Operaciones morfológicas
        binary = cv2.bitwise_not(binary)
        kernel_dil = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
        binary = cv2.dilate(binary, kernel_dil, iterations=1)
        binary = cv2.bitwise_not(binary)
        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=1)
        print("Operaciones morfológicas aplicadas")

        # Asegurar fondo blanco
        mean_val = np.mean(binary)
        if mean_val < 127:
            binary = cv2.bitwise_not(binary)
            print("Imagen invertida para fondo blanco")

        # Paso 15: Validación OCR con keywords de nómina
        validation_result = validate_payroll_ocr(binary)

        print(f"Validación OCR: {validation_result['score']:.2f}% ({validation_result['found_count']}/{validation_result['total_keywords']} keywords)")
        print(f"Keywords encontradas: {', '.join(validation_result['found_keywords'])}")

        if validation_result['missing_keywords']:
            print(f"Keywords faltantes: {', '.join(validation_result['missing_keywords'])}")

        # Re-evaluar calidad final
        final_quality = evaluate_image_quality(binary, gray_temp)["quality_score"]
        print(f"Calidad final: {final_quality:.2f}%")

        # ====== DIFERENCIA: EXTRAER TEXTO COMPLETO ======

        # Paso 16: Extraer texto completo con Tesseract
        custom_config = r'--oem 3 --psm 6 -l spa'
        extracted_text_full = pytesseract.image_to_string(binary, config=custom_config)
        print(f"Texto extraído: {len(extracted_text_full)} caracteres")

        # Paso 17: Generar respuesta JSON
        response_data = {
            "success": True,
            "extracted_text": extracted_text_full.strip(),
            "validation": {
                "score": round(validation_result['score'], 2),
                "is_valid": validation_result['is_valid'],
                "found_keywords": validation_result['found_keywords'],
                "missing_keywords": validation_result['missing_keywords'],
                "total_keywords": validation_result['total_keywords'],
                "found_count": validation_result['found_count'],
                "mandatory_found": validation_result['mandatory_found'],
                "percepciones_found": validation_result['percepciones_found'],
                "deducciones_found": validation_result['deducciones_found']
            },
            "quality_metrics": {
                "initial_quality": round(initial_quality, 2),
                "final_quality": round(final_quality, 2),
                "improvement": round(final_quality - initial_quality, 2)
            },
            "processing_params": {
                "zoom": zoom,
                "vertical_crop": vertical_crop,
                "apply_table_detection": apply_table_detection,
                "table_enhancement": "tono negro 35% (cabeceros) + 25% (otras regiones)" if apply_table_detection else "ninguno"
            },
            "image_dimensions": {
                "original": f"{img.shape[1]}x{img.shape[0]}",
                "final": f"{binary.shape[1]}x{binary.shape[0]}"
            }
        }

        # Incluir imagen en base64 si se solicita
        if include_image:
            success, img_encoded = cv2.imencode('.png', binary)
            if success:
                img_base64 = base64.b64encode(img_encoded.tobytes()).decode('utf-8')
                response_data["image_base64"] = img_base64
                print("Imagen incluida en base64")

        return JSONResponse(content=response_data)

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/extract-table-region")
async def extract_table_region(file: UploadFile = File(...), zoom: int = 2, enhanced: bool = True):
    """
    Extrae y procesa solo la región de la tabla superior derecha con zoom.

    Args:
        file: Imagen a procesar
        zoom: Factor de zoom para la tabla (default 2x)
        enhanced: Si True, aplica procesamiento mejorado para OCR (default True)

    Returns:
        Imagen PNG de la tabla procesada con zoom
    """
    try:
        # Leer imagen
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        # Aplicar color matching
        img = match_colors_to_reference(img)
        img = cv2.fastNlMeansDenoisingColored(img, None, h=5, hColor=5, templateWindowSize=7, searchWindowSize=21)

        # Convertir a grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Dividir y tomar 3/4
        q1, q2, q3, q4 = split_image_in_quarters_horizontal(gray)
        three_quarters = np.concatenate([q1, q2, q3], axis=1)

        h_img, w_img = three_quarters.shape

        # Coordenadas de la tabla (esquina superior derecha)
        table_x = int(w_img * 0.60)
        table_y = 0
        table_w = int(w_img * 0.40)
        table_h = int(h_img * 0.20)

        # Procesar la región con zoom y modo mejorado
        table_processed = process_table_region(
            three_quarters,
            table_x,
            table_y,
            table_w,
            table_h,
            zoom_factor=zoom,
            enhanced_mode=enhanced
        )

        # Codificar como PNG
        success, buffer = cv2.imencode('.png', table_processed)
        if not success:
            raise HTTPException(status_code=500, detail="Error al codificar imagen")

        # Retornar como descarga
        return Response(
            content=buffer.tobytes(),
            media_type="image/png",
            headers={
                "Content-Disposition": f"attachment; filename=table_region_zoom{zoom}x.png"
            }
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/extract-table-with-validation")
async def extract_table_with_validation(file: UploadFile = File(...), zoom: int = 2, enhanced: bool = True):
    """
    Extrae tabla, aplica OCR y valida que contenga las palabras clave esperadas.

    Palabras clave validadas:
    - Periodo
    - Fecha de corte
    - No. de cuenta
    - No. cliente
    - R.F.C
    - No. cuenta CLABE

    Args:
        file: Imagen a procesar
        zoom: Factor de zoom para la tabla (default 2x)
        enhanced: Si True, aplica procesamiento mejorado para OCR (default True)

    Returns:
        JSON con:
        - score: porcentaje de validación (0-100)
        - is_valid: True si score >= 80%
        - found_keywords: lista de palabras encontradas
        - missing_keywords: lista de palabras faltantes
        - extracted_text: texto completo extraído
        - recommendation: mensaje de recomendación
        - image_base64: imagen procesada en base64 (opcional)
    """
    try:
        # Leer imagen
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        # Aplicar color matching
        img = match_colors_to_reference(img)
        img = cv2.fastNlMeansDenoisingColored(img, None, h=5, hColor=5, templateWindowSize=7, searchWindowSize=21)

        # Convertir a grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Dividir y tomar 3/4
        q1, q2, q3, q4 = split_image_in_quarters_horizontal(gray)
        three_quarters = np.concatenate([q1, q2, q3], axis=1)

        h_img, w_img = three_quarters.shape

        # Coordenadas de la tabla (esquina superior derecha)
        table_x = int(w_img * 0.60)
        table_y = 0
        table_w = int(w_img * 0.40)
        table_h = int(h_img * 0.20)

        # Procesar la región con zoom y modo mejorado
        table_processed = process_table_region(
            three_quarters,
            table_x,
            table_y,
            table_w,
            table_h,
            zoom_factor=zoom,
            enhanced_mode=enhanced
        )

        # Validar con OCR
        validation_result = validate_table_ocr(table_processed)

        # Convertir imagen a base64
        success, buffer = cv2.imencode('.png', table_processed)
        if success:
            import base64
            img_base64 = base64.b64encode(buffer.tobytes()).decode('utf-8')
        else:
            img_base64 = None

        # Preparar respuesta
        response = {
            "score": validation_result["score"],
            "is_valid": validation_result["is_valid"],
            "found_keywords": validation_result["found_keywords"],
            "missing_keywords": validation_result["missing_keywords"],
            "extracted_text": validation_result["extracted_text"],
            "total_keywords": validation_result["total_keywords"],
            "found_count": validation_result["found_count"],
            "zoom_used": zoom,
            "enhanced_mode": enhanced,
            "recommendation": "APTO para procesamiento" if validation_result["is_valid"] else "REQUIERE ajustes o zoom diferente",
            "image_base64": img_base64
        }

        return JSONResponse(content=response)

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/test-table-zooms")
async def test_table_zooms(file: UploadFile = File(...), enhanced: bool = True):
    """
    Prueba diferentes niveles de zoom (2x, 3x, 4x) y compara resultados de validación OCR.

    Útil para encontrar el zoom óptimo para una imagen específica.

    Args:
        file: Imagen a procesar
        enhanced: Si True, aplica procesamiento mejorado para OCR (default True)

    Returns:
        JSON con resultados de cada zoom:
        - zoom_2x, zoom_3x, zoom_4x
        - Cada uno con: score, is_valid, found_keywords, missing_keywords
        - best_zoom: el zoom con mayor score
        - recommendation: zoom recomendado para esta imagen
    """
    try:
        # Leer imagen una sola vez
        image_bytes = await file.read()

        results = {}
        best_score = 0
        best_zoom = 2

        # Probar diferentes zooms
        for zoom in [2, 3, 4]:
            # Procesar imagen
            nparr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if img is None:
                continue

            # Aplicar color matching
            img = match_colors_to_reference(img)
            img = cv2.fastNlMeansDenoisingColored(img, None, h=5, hColor=5, templateWindowSize=7, searchWindowSize=21)

            # Convertir a grayscale
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # Dividir y tomar 3/4
            q1, q2, q3, q4 = split_image_in_quarters_horizontal(gray)
            three_quarters = np.concatenate([q1, q2, q3], axis=1)

            h_img, w_img = three_quarters.shape

            # Coordenadas de la tabla
            table_x = int(w_img * 0.60)
            table_y = 0
            table_w = int(w_img * 0.40)
            table_h = int(h_img * 0.20)

            # Procesar la región con este zoom
            table_processed = process_table_region(
                three_quarters,
                table_x,
                table_y,
                table_w,
                table_h,
                zoom_factor=zoom,
                enhanced_mode=enhanced
            )

            # Validar con OCR
            validation_result = validate_table_ocr(table_processed)

            # Guardar resultado
            results[f"zoom_{zoom}x"] = {
                "zoom": zoom,
                "score": validation_result["score"],
                "is_valid": validation_result["is_valid"],
                "found_keywords": validation_result["found_keywords"],
                "missing_keywords": validation_result["missing_keywords"],
                "found_count": validation_result["found_count"],
                "total_keywords": validation_result["total_keywords"]
            }

            # Actualizar best zoom
            if validation_result["score"] > best_score:
                best_score = validation_result["score"]
                best_zoom = zoom

        # Preparar respuesta final
        response = {
            "results": results,
            "best_zoom": best_zoom,
            "best_score": best_score,
            "recommendation": f"Usar zoom {best_zoom}x para mejor resultado (score: {best_score}%)",
            "enhanced_mode": enhanced
        }

        return JSONResponse(content=response)

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/analyze-images")
async def analyze_images():
    """
    Analiza y compara las características de base_good_bbva.jpg y scan1.jpg
    """
    try:
        # Cargar imágenes
        base_img = cv2.imread("/home/juan/apps/python/image-ocr-api/base_good_bbva.jpg")
        test_img = cv2.imread("/home/juan/apps/python/image-ocr-api/scan1.jpg")

        if base_img is None or test_img is None:
            raise HTTPException(status_code=400, detail="No se pudieron cargar las imágenes")

        # Convertir a grayscale
        base_gray = cv2.cvtColor(base_img, cv2.COLOR_BGR2GRAY)
        test_gray = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)

        # Estadísticas de la imagen base
        base_stats = {
            "name": "base_good_bbva.jpg",
            "shape": base_img.shape,
            "gray_mean": float(np.mean(base_gray)),
            "gray_median": float(np.median(base_gray)),
            "gray_std": float(np.std(base_gray)),
            "gray_min": int(np.min(base_gray)),
            "gray_max": int(np.max(base_gray)),
            "percentiles": {
                "10": float(np.percentile(base_gray, 10)),
                "25": float(np.percentile(base_gray, 25)),
                "50": float(np.percentile(base_gray, 50)),
                "75": float(np.percentile(base_gray, 75)),
                "90": float(np.percentile(base_gray, 90)),
                "95": float(np.percentile(base_gray, 95))
            },
            "bright_pixels_pct": float(100 * np.sum(base_gray > 200) / base_gray.size),
            "dark_pixels_pct": float(100 * np.sum(base_gray < 50) / base_gray.size)
        }

        # Estadísticas de la imagen de test
        test_stats = {
            "name": "scan1.jpg",
            "shape": test_img.shape,
            "gray_mean": float(np.mean(test_gray)),
            "gray_median": float(np.median(test_gray)),
            "gray_std": float(np.std(test_gray)),
            "gray_min": int(np.min(test_gray)),
            "gray_max": int(np.max(test_gray)),
            "percentiles": {
                "10": float(np.percentile(test_gray, 10)),
                "25": float(np.percentile(test_gray, 25)),
                "50": float(np.percentile(test_gray, 50)),
                "75": float(np.percentile(test_gray, 75)),
                "90": float(np.percentile(test_gray, 90)),
                "95": float(np.percentile(test_gray, 95))
            },
            "bright_pixels_pct": float(100 * np.sum(test_gray > 200) / test_gray.size),
            "dark_pixels_pct": float(100 * np.sum(test_gray < 50) / test_gray.size)
        }

        # Calcular factores de corrección
        alpha_suggested = base_stats["gray_std"] / test_stats["gray_std"] if test_stats["gray_std"] > 0 else 1.0
        beta_suggested = base_stats["gray_mean"] - alpha_suggested * test_stats["gray_mean"]
        gamma_suggested = np.log(base_stats["gray_mean"] / 255.0) / np.log(test_stats["gray_mean"] / 255.0) if test_stats["gray_mean"] > 0 else 1.0

        corrections = {
            "alpha": float(alpha_suggested),
            "beta": float(beta_suggested),
            "gamma": float(gamma_suggested)
        }

        return {
            "base": base_stats,
            "test": test_stats,
            "corrections": corrections,
            "differences": {
                "mean": test_stats["gray_mean"] - base_stats["gray_mean"],
                "median": test_stats["gray_median"] - base_stats["gray_median"],
                "std": test_stats["gray_std"] - base_stats["gray_std"]
            }
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/detect-and-crop-tables")
async def detect_and_crop_tables(
    file: UploadFile = File(...),
    zoom: int = 2,
    min_tables: int = 4,
    border_percentage: float = 0.1
):
    """
    Detecta tablas/rectángulos en la imagen, las recorta con borde adicional,
    aplica ajustes de color y zoom, y retorna una imagen con las tablas apiladas verticalmente.

    Pipeline de procesamiento:
    1. Carga y preprocesamiento de imagen (color matching, denoising)
    2. Detección de tablas/rectángulos usando múltiples métodos
    3. Para cada tabla detectada:
       - Extracción con borde del 10% (configurable)
       - Ajuste de color (CLAHE + sharpening)
       - Aplicación de zoom (Lanczos4)
    4. Apilamiento vertical de todas las tablas
    5. Retorno de imagen combinada

    Args:
        file: Imagen de documento/nómina a procesar
        zoom: Factor de zoom para cada tabla (default: 2)
        min_tables: Número mínimo de tablas requeridas (default: 4)
        border_percentage: Porcentaje de borde adicional (default: 0.1 = 10%)

    Returns:
        Imagen PNG con tablas apiladas verticalmente
        Headers incluyen: número de tablas, dimensiones, calidad
    """
    try:
        # PASO 1: Cargar imagen
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        print(f"Imagen original: {img.shape[1]}x{img.shape[0]}")

        # PASO 2: Preprocesamiento - Evaluación de calidad inicial
        gray_temp = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        quality_metrics = evaluate_image_quality(gray_temp, None)
        initial_quality = quality_metrics["quality_score"]
        print(f"Calidad inicial: {initial_quality:.2f}%")

        # PASO 3: Preprocesamiento agresivo si calidad < 70%
        if initial_quality < 70.0:
            print("Calidad < 70%, aplicando preprocesamiento agresivo")
            gray_temp = enhance_brightness_and_text(gray_temp)

            # Upscaling si necesario
            height, width = gray_temp.shape
            if height < 1500 or width < 1500:
                scale = max(2000 / height, 2000 / width)
                gray_temp = cv2.resize(gray_temp, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
                img = cv2.resize(img, (gray_temp.shape[1], gray_temp.shape[0]), interpolation=cv2.INTER_LANCZOS4)
                print(f"Imagen escalada a: {img.shape[1]}x{img.shape[0]}")

        # PASO 4: Mejora de color con imagen de referencia
        img = match_colors_to_reference(img)
        print("Color matching aplicado")

        # PASO 5: Denoising en color
        img = cv2.fastNlMeansDenoisingColored(
            img, None, h=3, hColor=3,
            templateWindowSize=7, searchWindowSize=21
        )
        print("Denoising en color aplicado")

        # PASO 6: Convertir a escala de grises para detección
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        print("Conversión a escala de grises completada")

        # PASO 7: Detectar rectángulos/tablas usando estrategia agresiva
        print("\n" + "="*60)
        print("INICIANDO DETECCIÓN DE TABLAS CON ESTRATEGIA AGRESIVA")
        print("="*60)
        rectangles = detect_tables_aggressive(gray, min_tables=min_tables)
        print("="*60 + "\n")

        # La función detect_tables_aggressive ya ordena y filtra,
        # y garantiza al menos min_tables regiones
        print(f"RESUMEN: {len(rectangles)} tablas detectadas y listas para procesar")

        # PASO 8: Procesar cada tabla
        processed_tables = []

        for idx, rect in enumerate(rectangles):
            x, y, w, h = rect[0], rect[1], rect[2], rect[3]
            print(f"Procesando tabla {idx + 1}/{len(rectangles)}: pos=({x},{y}), size=({w}x{h})")

            # Extraer región con borde
            table_region = add_border_to_region(img, x, y, w, h, border_percentage)
            print(f"  - Región extraída con borde {int(border_percentage*100)}%: {table_region.shape[1]}x{table_region.shape[0]}")

            # Convertir a escala de grises
            if len(table_region.shape) == 3:
                table_gray = cv2.cvtColor(table_region, cv2.COLOR_BGR2GRAY)
            else:
                table_gray = table_region

            # Aplicar ajustes de color y contraste
            # CLAHE para mejorar contraste
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            table_enhanced = clahe.apply(table_gray)
            print(f"  - CLAHE aplicado")

            # Sharpening
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
            table_sharpened = cv2.filter2D(table_enhanced, -1, kernel)
            print(f"  - Sharpening aplicado")

            # Aplicar zoom si especificado
            if zoom != 1:
                h_region, w_region = table_sharpened.shape
                new_w = int(w_region * zoom)
                new_h = int(h_region * zoom)
                table_zoomed = cv2.resize(table_sharpened, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
                print(f"  - Zoom {zoom}x aplicado: {new_w}x{new_h}")
            else:
                table_zoomed = table_sharpened

            # Denoising ligero
            table_denoised = cv2.fastNlMeansDenoising(table_zoomed, h=5, templateWindowSize=7, searchWindowSize=21)
            print(f"  - Denoising aplicado")

            # Agregar tabla procesada a la lista
            processed_tables.append(table_denoised)
            print(f"  - Tabla {idx + 1} completada")

        # PASO 9: Apilar tablas verticalmente
        print(f"\nApilando {len(processed_tables)} tablas verticalmente...")
        combined_image = stack_tables_vertically(processed_tables, padding=30)
        print(f"Imagen combinada creada: {combined_image.shape[1]}x{combined_image.shape[0]}")

        # PASO 10: Evaluar calidad final
        final_quality = evaluate_image_quality(combined_image, None)["quality_score"]
        print(f"Calidad final: {final_quality:.2f}%")

        # PASO 11: Codificar imagen a PNG
        success, img_encoded = cv2.imencode('.png', combined_image)

        if not success:
            raise HTTPException(status_code=500, detail="Error al codificar imagen")

        img_bytes = img_encoded.tobytes()

        # Generar nombre de archivo descriptivo
        filename = f"tables_detected_{len(rectangles)}_zoom{zoom}_border{int(border_percentage*100)}pct.png"

        # PASO 12: Retornar imagen con metadata
        return Response(
            content=img_bytes,
            media_type="image/png",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Tables-Found": str(len(rectangles)),
                "X-Tables-Required": str(min_tables),
                "X-Quality-Score": str(round(final_quality, 2)),
                "X-Zoom": str(zoom),
                "X-Border-Percentage": str(border_percentage),
                "X-Image-Width": str(combined_image.shape[1]),
                "X-Image-Height": str(combined_image.shape[0])
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/detect-and-crop-tables-text")
async def detect_and_crop_tables_text(
    file: UploadFile = File(...),
    zoom: int = Form(2),
    min_tables: int = Form(4),
    border_percentage: float = Form(0.1),
    use_advanced_processing: bool = Form(True),
    use_multi_engine_ocr: bool = Form(True),
    apply_text_correction: bool = Form(True)
):
    """
    Detecta tablas/rectángulos en la imagen usando estrategia agresiva,
    las procesa y extrae el texto OCR de cada tabla con algoritmos avanzados.

    NUEVO: Incluye procesamiento avanzado de imágenes, multi-engine OCR,
    y post-procesamiento de texto con validación de patrones.

    Pipeline de procesamiento mejorado:
    1. Carga y preprocesamiento avanzado (corrección perspectiva, dewarping, super-resolution)
    2. Detección agresiva de tablas (garantiza al menos min_tables)
    3. Para cada tabla detectada:
       - Extracción con borde configurable
       - Preprocesamiento avanzado con binarización multi-escala
       - Multi-engine OCR (PaddleOCR + EasyOCR + Tesseract con voting)
       - Post-procesamiento y corrección de errores comunes
       - Validación de patrones (CLABE, RFC, montos, fechas)
    4. Detección automática de tipo de documento
    5. Validación de completitud del documento
    6. Retorno de JSON con texto y metadatos enriquecidos

    Args:
        file: Imagen de documento/nómina a procesar
        zoom: Factor de zoom para cada tabla (default: 2)
        min_tables: Número mínimo de tablas requeridas (default: 4)
        border_percentage: Porcentaje de borde adicional (default: 0.1 = 10%)
        use_advanced_processing: Si True, usa preprocesamiento avanzado (default: True)
        use_multi_engine_ocr: Si True, usa múltiples motores OCR con voting (default: True)
        apply_text_correction: Si True, aplica corrección y validación de texto (default: True)

    Returns:
        JSON con:
        - tables: Array con texto y metadatos de cada tabla
        - metadata: Información detallada sobre el procesamiento
        - document_analysis: Tipo de documento, campos extraídos, validación
    """
    try:
        # PASO 1: Cargar imagen
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        print(f"Imagen original: {img.shape[1]}x{img.shape[0]}")

        # PASO 2: Preprocesamiento - Evaluación de calidad inicial
        gray_temp = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        quality_metrics = evaluate_image_quality(gray_temp, None)
        initial_quality = quality_metrics["quality_score"]
        print(f"Calidad inicial: {initial_quality:.2f}%")

        # PASO 3: Preprocesamiento agresivo si calidad < 70%
        if initial_quality < 70.0:
            print("Calidad < 70%, aplicando preprocesamiento agresivo")
            gray_temp = enhance_brightness_and_text(gray_temp)

            # Upscaling si necesario
            height, width = gray_temp.shape
            if height < 1500 or width < 1500:
                scale = max(2000 / height, 2000 / width)
                gray_temp = cv2.resize(gray_temp, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
                img = cv2.resize(img, (gray_temp.shape[1], gray_temp.shape[0]), interpolation=cv2.INTER_LANCZOS4)
                print(f"Imagen escalada a: {img.shape[1]}x{img.shape[0]}")

        # PASO 4: Mejora de color con imagen de referencia
        img = match_colors_to_reference(img)
        print("Color matching aplicado")

        # PASO 5: Denoising en color
        img = cv2.fastNlMeansDenoisingColored(
            img, None, h=3, hColor=3,
            templateWindowSize=7, searchWindowSize=21
        )
        print("Denoising en color aplicado")

        # PASO 6: Convertir a escala de grises para detección
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        print("Conversión a escala de grises completada")

        # PASO 7: Detectar rectángulos/tablas usando estrategia agresiva
        print("\n" + "="*60)
        print("INICIANDO DETECCIÓN DE TABLAS CON ESTRATEGIA AGRESIVA")
        print("="*60)
        rectangles = detect_tables_aggressive(gray, min_tables=min_tables)
        print("="*60 + "\n")

        print(f"RESUMEN: {len(rectangles)} tablas detectadas y listas para procesar")

        # PASO 8: Procesar cada tabla y extraer texto con algoritmos avanzados
        tables_data = []
        all_text_combined = ""  # Para análisis de documento completo

        for idx, rect in enumerate(rectangles):
            x, y, w, h = rect[0], rect[1], rect[2], rect[3]
            method = rect[5] if len(rect) > 5 else "unknown"
            print(f"\nProcesando tabla {idx + 1}/{len(rectangles)}: pos=({x},{y}), size=({w}x{h}), method={method}")

            # Extraer región con borde
            table_region = add_border_to_region(img, x, y, w, h, border_percentage)
            print(f"  - Región extraída con borde {int(border_percentage*100)}%: {table_region.shape[1]}x{table_region.shape[0]}")

            # NUEVO: Preprocesamiento avanzado si está habilitado
            if use_advanced_processing:
                print(f"  - Aplicando preprocesamiento avanzado...")
                # Aplicar pipeline completo de mejora
                try:
                    # Convertir a grayscale si es necesario
                    if len(table_region.shape) == 3:
                        table_gray = cv2.cvtColor(table_region, cv2.COLOR_BGR2GRAY)
                    else:
                        table_gray = table_region

                    # Aplicar preprocesamiento avanzado (incluye binarización multi-escala)
                    processed_table = preprocess_image_advanced(table_region, enhance_quality=True)
                    print(f"  - Preprocesamiento avanzado completado")
                except Exception as e:
                    print(f"  ⚠ Error en preprocesamiento avanzado: {e}, usando método estándar")
                    # Fallback a procesamiento estándar
                    if len(table_region.shape) == 3:
                        table_gray = cv2.cvtColor(table_region, cv2.COLOR_BGR2GRAY)
                    else:
                        table_gray = table_region

                    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
                    processed_table = clahe.apply(table_gray)
            else:
                # Procesamiento estándar (método anterior)
                if len(table_region.shape) == 3:
                    table_gray = cv2.cvtColor(table_region, cv2.COLOR_BGR2GRAY)
                else:
                    table_gray = table_region

                clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
                table_enhanced = clahe.apply(table_gray)

                kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
                processed_table = cv2.filter2D(table_enhanced, -1, kernel)
                print(f"  - Procesamiento estándar aplicado")

            # Aplicar zoom si especificado
            if zoom != 1:
                h_region, w_region = processed_table.shape
                new_w = int(w_region * zoom)
                new_h = int(h_region * zoom)
                table_zoomed = cv2.resize(processed_table, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
                print(f"  - Zoom {zoom}x aplicado: {new_w}x{new_h}")
            else:
                table_zoomed = processed_table

            # NUEVO: Extraer texto con Multi-Engine OCR si está habilitado
            try:
                if use_multi_engine_ocr:
                    print(f"  - Ejecutando Multi-Engine OCR...")
                    # Usar múltiples motores OCR con voting
                    ocr_result = extract_text_multi_engine(
                        table_zoomed,
                        engines=['paddle', 'easy', 'tesseract']
                    )

                    text = ocr_result['text']
                    avg_confidence = ocr_result['confidence']
                    ocr_method = f"Multi-Engine ({ocr_result['best_engine']})"
                    ocr_engines_used = [r['method'] for r in ocr_result['results']]

                    print(f"  - Multi-Engine OCR completado:")
                    print(f"    • Motores usados: {', '.join(ocr_engines_used)}")
                    print(f"    • Mejor motor: {ocr_result['best_engine']}")
                    print(f"    • Confianza: {avg_confidence:.1f}%")
                else:
                    # Usar método estándar (PaddleOCR con fallback a Tesseract)
                    text, avg_confidence, ocr_method = extract_text_paddle(table_zoomed, use_paddle=True)
                    ocr_engines_used = [ocr_method]
                    print(f"  - OCR estándar [{ocr_method}]: {len(text.strip())} caracteres, confianza: {avg_confidence:.1f}%")

                # NUEVO: Post-procesamiento y validación de texto si está habilitado
                text_analysis = None
                corrected_text = text

                if apply_text_correction and text.strip():
                    print(f"  - Aplicando corrección y validación de texto...")
                    text_analysis = post_process_ocr_text(text, apply_fuzzy_match=True)
                    corrected_text = text_analysis['corrected_text']

                    print(f"    • Texto corregido: {len(corrected_text)} caracteres")
                    if text_analysis['clabes']:
                        print(f"    • CLABEs detectadas: {len(text_analysis['clabes'])}")
                    if text_analysis['amounts']:
                        print(f"    • Montos detectados: {len(text_analysis['amounts'])}")
                    if text_analysis['dates']:
                        print(f"    • Fechas detectadas: {len(text_analysis['dates'])}")

                # Evaluar calidad de esta tabla
                table_quality = evaluate_image_quality(table_zoomed, None)["quality_score"]

                # Acumular texto para análisis de documento completo
                all_text_combined += "\n" + corrected_text

            except Exception as e:
                print(f"  - Error en OCR: {e}")
                text = ""
                corrected_text = ""
                avg_confidence = 0.0
                table_quality = 0.0
                ocr_method = "Error"
                ocr_engines_used = []
                text_analysis = None

            # Guardar datos de esta tabla con información enriquecida
            table_info = {
                "table_number": idx + 1,
                "position": {"x": x, "y": y, "width": w, "height": h},
                "detection_method": method,
                "ocr_method": ocr_method,
                "ocr_engines_used": ocr_engines_used if use_multi_engine_ocr else [ocr_method],
                "text_raw": text.strip(),  # Texto original
                "text": corrected_text.strip(),  # Texto corregido
                "text_length": len(corrected_text.strip()),
                "ocr_confidence": round(avg_confidence, 2),
                "quality_score": round(table_quality, 2),
                "processed_size": {
                    "width": table_zoomed.shape[1],
                    "height": table_zoomed.shape[0]
                }
            }

            # Agregar análisis de texto si está disponible
            if text_analysis:
                table_info["text_analysis"] = {
                    "clabes": text_analysis['clabes'],
                    "rfcs": text_analysis['rfcs'],
                    "amounts": text_analysis['amounts'],
                    "dates": text_analysis['dates']
                }

            tables_data.append(table_info)
            print(f"  - Tabla {idx + 1} completada")

        # PASO 9: Análisis de documento completo
        print(f"\nProcesamiento completado: {len(tables_data)} tablas procesadas")

        # NUEVO: Análisis de documento completo
        document_analysis = {}
        if apply_text_correction and all_text_combined.strip():
            print("\nAnalizando documento completo...")

            # Detectar tipo de documento
            doc_type = detect_document_type(all_text_combined)
            print(f"  • Tipo de documento detectado: {doc_type}")

            # Análisis completo del texto del documento
            full_doc_analysis = post_process_ocr_text(all_text_combined, apply_fuzzy_match=True)

            # Validar completitud del documento
            completeness = validate_banking_document_completeness(full_doc_analysis)

            document_analysis = {
                "document_type": doc_type,
                "extracted_data": {
                    "clabes": full_doc_analysis['clabes'],
                    "rfcs": full_doc_analysis['rfcs'],
                    "amounts": full_doc_analysis['amounts'],
                    "dates": full_doc_analysis['dates']
                },
                "validation": {
                    "is_complete": completeness['is_complete'],
                    "missing_fields": completeness['missing_fields'],
                    "confidence_score": round(completeness['confidence_score'], 2),
                    "required_fields_present": completeness['required_fields_present'],
                    "optional_fields_present": completeness['optional_fields_present']
                }
            }

            print(f"  • Completitud del documento: {completeness['confidence_score']:.1f}%")
            if not completeness['is_complete']:
                print(f"  ⚠ Campos faltantes: {', '.join(completeness['missing_fields'])}")

        # Calcular estadísticas generales
        total_text_length = sum(t["text_length"] for t in tables_data)
        avg_confidence_all = sum(t["ocr_confidence"] for t in tables_data) / len(tables_data) if tables_data else 0.0
        avg_quality_all = sum(t["quality_score"] for t in tables_data) / len(tables_data) if tables_data else 0.0

        # Contar métodos de OCR usados
        ocr_methods_used = {}
        for table in tables_data:
            method = table.get("ocr_method", "Unknown")
            ocr_methods_used[method] = ocr_methods_used.get(method, 0) + 1

        response = {
            "success": True,
            "tables": tables_data,
            "metadata": {
                "total_tables": len(tables_data),
                "tables_required": min_tables,
                "initial_quality": round(initial_quality, 2),
                "average_ocr_confidence": round(avg_confidence_all, 2),
                "average_table_quality": round(avg_quality_all, 2),
                "total_text_length": total_text_length,
                "zoom_used": zoom,
                "border_percentage": border_percentage,
                "ocr_methods_used": ocr_methods_used,
                "original_image_size": {
                    "width": img.shape[1],
                    "height": img.shape[0]
                },
                "advanced_features_used": {
                    "advanced_processing": use_advanced_processing,
                    "multi_engine_ocr": use_multi_engine_ocr,
                    "text_correction": apply_text_correction
                }
            }
        }

        # Agregar análisis de documento si está disponible
        if document_analysis:
            response["document_analysis"] = document_analysis

        return JSONResponse(content=response)

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/detect-and-crop-tables-debug")
async def detect_and_crop_tables_debug(
    file: UploadFile = File(...),
    min_tables: int = 4,
    border_thickness: int = 10,
    show_labels: bool = True,
    keywords: str = ""
):
    """
    Endpoint de DEBUG: Detecta tablas, filtra por palabras clave (opcional),
    y retorna la imagen original con bordes ROJOS solo en las tablas que coincidan.

    Útil para visualizar qué tablas contienen información específica.

    Pipeline:
    1. Carga y preprocesamiento de imagen
    2. Detección agresiva de tablas (garantiza al menos min_tables)
    3. Si se proporcionan keywords, extrae texto OCR de cada tabla
    4. Filtra tablas que contengan al menos una palabra clave
    5. Dibuja bordes rojos gruesos SOLO en tablas que coincidan
    6. Agrega etiquetas con número, método y keywords encontradas
    7. Retorna imagen anotada

    Args:
        file: Imagen de documento/nómina a procesar
        min_tables: Número mínimo de tablas requeridas (default: 4)
        border_thickness: Grosor del borde en píxeles (default: 10)
        show_labels: Si True, muestra número y método de detección (default: True)
        keywords: Palabras clave separadas por comas para filtrar tablas (opcional).
                  Ej: "percepciones,deducciones,total" - solo dibuja bordes en tablas
                  que contengan al menos una de estas palabras (case insensitive)

    Returns:
        Imagen PNG con tablas delimitadas en rojo (solo las que coincidan con keywords)
        Headers incluyen: tablas totales, tablas coincidentes, keywords usadas
    """
    try:
        # PASO 1: Cargar imagen
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Imagen inválida")

        print(f"\n{'='*60}")
        print(f"DEBUG MODE - Visualización de detección de tablas")
        print(f"{'='*60}")
        print(f"Imagen original: {img.shape[1]}x{img.shape[0]}")

        # PASO 2: Preprocesamiento básico
        gray_temp = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        quality_metrics = evaluate_image_quality(gray_temp, None)
        initial_quality = quality_metrics["quality_score"]
        print(f"Calidad inicial: {initial_quality:.2f}%")

        # PASO 3: Preprocesamiento si es necesario
        if initial_quality < 70.0:
            print("Calidad < 70%, aplicando preprocesamiento agresivo")
            gray_temp = enhance_brightness_and_text(gray_temp)

            height, width = gray_temp.shape
            if height < 1500 or width < 1500:
                scale = max(2000 / height, 2000 / width)
                gray_temp = cv2.resize(gray_temp, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
                img = cv2.resize(img, (gray_temp.shape[1], gray_temp.shape[0]), interpolation=cv2.INTER_LANCZOS4)
                print(f"Imagen escalada a: {img.shape[1]}x{img.shape[0]}")

        # PASO 4: Convertir a escala de grises para detección
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # PASO 5: Detectar tablas usando estrategia agresiva
        print(f"\n{'='*60}")
        print("INICIANDO DETECCIÓN DE TABLAS CON ESTRATEGIA AGRESIVA")
        print(f"{'='*60}")
        rectangles = detect_tables_aggressive(gray, min_tables=min_tables)
        print(f"{'='*60}\n")

        print(f"RESUMEN: {len(rectangles)} tablas detectadas")

        # PASO 6: Filtrar por palabras clave (si se proporcionaron)
        filtered_rectangles = rectangles
        keywords_list = []
        tables_with_keywords = {}  # dict: table_index -> [keywords_found]

        if keywords and keywords.strip():
            # Parsear keywords
            keywords_list = [k.strip().lower() for k in keywords.split(",") if k.strip()]
            print(f"\n{'='*60}")
            print(f"FILTRADO POR PALABRAS CLAVE")
            print(f"{'='*60}")
            print(f"Keywords buscadas: {', '.join(keywords_list)}")
            print(f"Extrayendo texto de {len(rectangles)} tablas...\n")

            matching_rectangles = []

            for idx, rect in enumerate(rectangles):
                x, y, w, h = rect[0], rect[1], rect[2], rect[3]
                method = rect[5] if len(rect) > 5 else "unknown"

                print(f"  Tabla {idx + 1}/{len(rectangles)}: pos=({x},{y}), size=({w}x{h})")

                # Extraer región con borde para mejor OCR
                table_region = add_border_to_region(img, x, y, w, h, 0.05)

                # Convertir a escala de grises
                if len(table_region.shape) == 3:
                    table_gray = cv2.cvtColor(table_region, cv2.COLOR_BGR2GRAY)
                else:
                    table_gray = table_region

                # Preprocesar para OCR
                clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
                table_enhanced = clahe.apply(table_gray)

                # Binarización
                binary = cv2.adaptiveThreshold(
                    table_enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY, 11, 5
                )

                if np.mean(binary) < 127:
                    binary = cv2.bitwise_not(binary)

                # Extraer texto
                try:
                    text = pytesseract.image_to_string(
                        binary,
                        config=r'--oem 3 --psm 6 -l spa'
                    )
                    text_lower = text.lower()

                    # Buscar keywords
                    found_keywords = []
                    for keyword in keywords_list:
                        if keyword in text_lower:
                            found_keywords.append(keyword)

                    if found_keywords:
                        matching_rectangles.append(rect)
                        tables_with_keywords[idx] = found_keywords
                        print(f"    ✓ COINCIDE - Keywords: {', '.join(found_keywords)}")
                    else:
                        print(f"    ✗ No coincide")

                except Exception as e:
                    print(f"    ✗ Error OCR: {e}")

            filtered_rectangles = matching_rectangles
            print(f"\n{'='*60}")
            print(f"FILTRADO COMPLETADO")
            print(f"  - Tablas analizadas: {len(rectangles)}")
            print(f"  - Tablas con keywords: {len(filtered_rectangles)}")
            print(f"{'='*60}\n")

        # PASO 7: Dibujar bordes rojos SOLO en tablas filtradas
        if filtered_rectangles:
            print(f"Dibujando bordes rojos (grosor={border_thickness}px) en {len(filtered_rectangles)} tablas...")
            img_with_borders = draw_table_borders(
                img,
                filtered_rectangles,
                border_color=(0, 0, 255),  # Rojo en BGR
                border_thickness=border_thickness,
                add_labels=show_labels
            )
            print("Bordes dibujados completamente")
        else:
            # Si no hay tablas filtradas, mostrar imagen original
            print("⚠ No hay tablas que coincidan con las palabras clave")
            img_with_borders = img.copy()

        # PASO 8: Agregar información general en la imagen
        font = cv2.FONT_HERSHEY_SIMPLEX

        # Título principal
        if keywords_list:
            title = f"TABLAS CON KEYWORDS: {len(filtered_rectangles)}/{len(rectangles)}"
        else:
            title = f"TABLAS DETECTADAS: {len(rectangles)}"

        cv2.putText(
            img_with_borders,
            title,
            (20, 40),
            font,
            1.2,
            (0, 0, 255),
            3
        )

        # Subtítulo con keywords buscadas
        if keywords_list:
            keywords_text = f"Keywords: {', '.join(keywords_list[:5])}"  # Limitar a 5 para que quepa
            if len(keywords_list) > 5:
                keywords_text += "..."

            cv2.putText(
                img_with_borders,
                keywords_text,
                (20, 80),
                font,
                0.7,
                (0, 128, 0),
                2
            )

        # PASO 9: Codificar imagen a PNG
        success, img_encoded = cv2.imencode('.png', img_with_borders)

        if not success:
            raise HTTPException(status_code=500, detail="Error al codificar imagen")

        img_bytes = img_encoded.tobytes()

        # Generar nombre de archivo
        if keywords_list:
            filename = f"tables_debug_filtered_{len(filtered_rectangles)}of{len(rectangles)}.png"
        else:
            filename = f"tables_debug_{len(rectangles)}_detected.png"

        # Recopilar métodos usados
        methods_used = list(set([rect[5] for rect in filtered_rectangles if len(rect) > 5]))
        methods_str = ", ".join(methods_used) if methods_used else "none"

        print(f"\n{'='*60}")
        print(f"DEBUG COMPLETADO")
        print(f"  - Tablas totales detectadas: {len(rectangles)}")
        if keywords_list:
            print(f"  - Tablas con keywords: {len(filtered_rectangles)}")
            print(f"  - Keywords buscadas: {', '.join(keywords_list)}")
        print(f"  - Métodos usados: {methods_str}")
        print(f"  - Archivo: {filename}")
        print(f"{'='*60}\n")

        # PASO 10: Retornar imagen con metadata
        return Response(
            content=img_bytes,
            media_type="image/png",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Tables-Total": str(len(rectangles)),
                "X-Tables-Matching": str(len(filtered_rectangles)),
                "X-Tables-Required": str(min_tables),
                "X-Keywords-Used": ", ".join(keywords_list) if keywords_list else "none",
                "X-Detection-Methods": methods_str,
                "X-Border-Thickness": str(border_thickness),
                "X-Labels-Shown": str(show_labels),
                "X-Image-Width": str(img_with_borders.shape[1]),
                "X-Image-Height": str(img_with_borders.shape[0]),
                "X-Initial-Quality": str(round(initial_quality, 2))
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================================
# FUNCIONES AUXILIARES PARA DETECCIÓN DE TABLAS (detect-cuu-payment)
# ============================================================================

def crop_top_60_percent(image: np.ndarray) -> np.ndarray:
    """
    Recorta la imagen manteniendo solo el 60% superior.

    Args:
        image: Imagen numpy array (BGR o grayscale)

    Returns:
        Imagen recortada (60% superior)
    """
    height = image.shape[0]
    crop_height = int(height * 0.6)
    return image[0:crop_height, :]


def analyze_edge_quality(image: np.ndarray) -> float:
    """
    Analiza la calidad de los bordes usando la varianza del Laplaciano.
    Mayor varianza = bordes más nítidos.

    Args:
        image: Imagen numpy array (BGR o grayscale)

    Returns:
        Score de calidad (0-100)
    """
    # Convertir a escala de grises si es necesario
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Calcular varianza del Laplaciano
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Normalizar a escala 0-100 (valores típicos: 0-2000)
    # Valores > 500 indican bordes nítidos
    quality_score = min(100, (laplacian_var / 10))

    return quality_score


def apply_adaptive_zoom(image: np.ndarray, quality_score: float) -> Tuple[np.ndarray, float]:
    """
    Aplica zoom adaptativo basado en la calidad de bordes.

    Args:
        image: Imagen numpy array
        quality_score: Score de calidad de bordes (0-100)

    Returns:
        Tupla (imagen con zoom, factor de zoom aplicado)
    """
    # Determinar factor de zoom según calidad
    if quality_score < 50:
        zoom_factor = 3.0
    elif quality_score < 70:
        zoom_factor = 2.0
    elif quality_score < 85:
        zoom_factor = 1.5
    else:
        zoom_factor = 1.0  # Sin zoom

    if zoom_factor == 1.0:
        return image, zoom_factor

    # Aplicar zoom con interpolación bicúbica
    height, width = image.shape[:2]
    new_height = int(height * zoom_factor)
    new_width = int(width * zoom_factor)

    zoomed = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)

    return zoomed, zoom_factor


def correct_ocr_text(text: str) -> str:
    """
    Corrige texto OCR reemplazando palabras semi-legibles con versiones correctas.

    Args:
        text: Texto original del OCR

    Returns:
        Texto corregido
    """
    corrections = {
        # Cabeceros principales
        "percepciones": "Percepciones",
        "percepclones": "Percepciones",
        "percepción": "Percepciones",
        "deducciones": "Deducciones",
        "deducclones": "Deducciones",
        "deducción": "Deducciones",

        # Sub-cabeceros
        "tipo": "Tipo",
        "tlpo": "Tipo",
        "clave": "Clave",
        "c1ave": "Clave",
        "concepto": "Concepto",
        "concepte": "Concepto",
        "importe": "Importe",
        "lmporte": "Importe",
        "gravado": "Gravado",
        "gravade": "Gravado",
        "exento": "Exento",
        "exente": "Exento",

        # Otros términos comunes
        "receptor": "Receptor",
        "recepter": "Receptor",
        "gobierno": "Gobierno",
        "goblerno": "Gobierno",
    }

    corrected = text
    for wrong, correct in corrections.items():
        # Case insensitive replacement
        corrected = re.sub(re.escape(wrong), correct, corrected, flags=re.IGNORECASE)

    return corrected


def analyze_image_quality(image: np.ndarray) -> Dict:
    """
    Analiza la calidad de la imagen (contraste, brillo, nitidez).

    Returns:
        Dict con métricas: contrast, brightness, needs_enhancement
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Calcular contraste (desviación estándar)
    contrast = np.std(gray)

    # Calcular brillo promedio
    brightness = np.mean(gray)

    # Determinar si necesita mejora
    needs_enhancement = contrast < 50 or brightness > 200 or brightness < 50

    print(f"DEBUG Calidad: contraste={contrast:.1f}, brillo={brightness:.1f}, necesita_mejora={needs_enhancement}")

    return {
        'contrast': contrast,
        'brightness': brightness,
        'needs_enhancement': needs_enhancement
    }


def enhance_low_quality_image(image: np.ndarray) -> np.ndarray:
    """
    Mejora imágenes de baja calidad aplicando CLAHE y ajuste de contraste.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        is_color = True
    else:
        gray = image.copy()
        is_color = False

    # Aplicar CLAHE para mejorar contraste local
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)

    # Ajustar brillo si es muy claro o muy oscuro
    brightness = np.mean(enhanced)
    if brightness > 200:  # Imagen muy clara
        enhanced = cv2.convertScaleAbs(enhanced, alpha=1.2, beta=-30)
    elif brightness < 50:  # Imagen muy oscura
        enhanced = cv2.convertScaleAbs(enhanced, alpha=1.3, beta=20)

    # Convertir de vuelta a color si era color
    if is_color:
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    print(f"DEBUG: Imagen mejorada con CLAHE y ajuste de brillo")
    return enhanced


def load_reference_image(reference_path: str = "reference_images/salud_cuu_reference.png") -> Optional[np.ndarray]:
    """
    Carga la imagen de referencia de alta calidad para recibos de salud CUU.

    Args:
        reference_path: Ruta a la imagen de referencia

    Returns:
        Imagen de referencia como array numpy o None si no existe
    """
    try:
        if not os.path.exists(reference_path):
            print(f"⚠ Imagen de referencia no encontrada: {reference_path}")
            return None

        ref_image = cv2.imread(reference_path)
        if ref_image is None:
            print(f"⚠ Error al cargar imagen de referencia: {reference_path}")
            return None

        print(f"✓ Imagen de referencia cargada: {ref_image.shape}")
        return ref_image
    except Exception as e:
        print(f"⚠ Error al cargar imagen de referencia: {e}")
        return None


def analyze_reference_characteristics(image: np.ndarray) -> Dict:
    """
    Analiza las características de calidad de la imagen de referencia.

    Args:
        image: Imagen de referencia

    Returns:
        Dict con métricas: contrast, brightness, sharpness
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Contraste (desviación estándar)
    contrast = np.std(gray)

    # Brillo promedio
    brightness = np.mean(gray)

    # Nitidez (varianza del Laplaciano)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    print(f"DEBUG Ref: contraste={contrast:.1f}, brillo={brightness:.1f}, nitidez={laplacian_var:.1f}")

    return {
        'contrast': contrast,
        'brightness': brightness,
        'sharpness': laplacian_var
    }


def adapt_image_to_reference(input_image: np.ndarray, reference_image: np.ndarray) -> np.ndarray:
    """
    Adapta la imagen de entrada a las características de calidad de la imagen de referencia.

    Args:
        input_image: Imagen a procesar
        reference_image: Imagen de referencia de alta calidad

    Returns:
        Imagen adaptada con características similares a la referencia
    """
    # Analizar ambas imágenes
    ref_chars = analyze_reference_characteristics(reference_image)
    input_chars = analyze_reference_characteristics(input_image)

    # Convertir a grayscale si es necesario
    if len(input_image.shape) == 3:
        gray = cv2.cvtColor(input_image, cv2.COLOR_BGR2GRAY)
        is_color = True
    else:
        gray = input_image.copy()
        is_color = False

    adapted = gray.copy()

    # 1. Ajustar contraste usando CLAHE con parámetros basados en referencia
    contrast_ratio = ref_chars['contrast'] / max(input_chars['contrast'], 1)
    clip_limit = min(4.0, max(2.0, 3.0 * contrast_ratio))
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8,8))
    adapted = clahe.apply(adapted)

    # 2. Ajustar brillo para que coincida con la referencia
    brightness_diff = ref_chars['brightness'] - input_chars['brightness']
    if abs(brightness_diff) > 10:
        alpha = 1.0 + (brightness_diff / 255.0) * 0.5
        beta = brightness_diff * 0.3
        adapted = cv2.convertScaleAbs(adapted, alpha=alpha, beta=beta)

    # 3. Ajustar nitidez si la imagen de entrada es menos nítida
    sharpness_ratio = ref_chars['sharpness'] / max(input_chars['sharpness'], 1)
    if sharpness_ratio > 1.5:
        # Aplicar sharpening
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        adapted = cv2.filter2D(adapted, -1, kernel)
        print(f"DEBUG: Aplicando sharpening (ratio={sharpness_ratio:.2f})")

    # Convertir de vuelta a color si era color
    if is_color:
        adapted = cv2.cvtColor(adapted, cv2.COLOR_GRAY2BGR)

    print(f"DEBUG: Imagen adaptada a referencia (contraste: {input_chars['contrast']:.1f}->{ref_chars['contrast']:.1f})")
    return adapted


def detect_and_enhance_headers(image: np.ndarray, header_region_height: int = None) -> np.ndarray:
    """
    Detecta cabeceros en toda la tabla y los sobrescribe
    con texto renderizado más grueso y visible.

    Args:
        image: Imagen de la tabla completa
        header_region_height: Ignorado, se procesa toda la imagen

    Returns:
        Imagen con cabeceros mejorados
    """
    try:
        # Analizar calidad de imagen
        quality = analyze_image_quality(image)

        # Si la calidad es baja, aplicar mejoras
        if quality['needs_enhancement']:
            image = enhance_low_quality_image(image)

        # Usar toda la imagen en lugar de solo una región
        # Convertir a grayscale si es necesario
        if len(image.shape) == 3:
            gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray_image = image.copy()

        # Preprocesamiento: Aplicar INVERSIÓN DE COLORES (negativo)
        # Esto convierte texto blanco sobre fondo negro en texto negro sobre blanco
        inverted = 255 - gray_image
        print(f"DEBUG: Aplicando inversión de colores para mejorar OCR")

        # Ejecutar OCR con imagen invertida para mejor detección
        data = pytesseract.image_to_data(
            inverted,
            config=r'--oem 3 --psm 6 -l spa',
            output_type=pytesseract.Output.DICT
        )

        print(f"DEBUG enhance_headers: Imagen tamaño {image.shape}, OCR detectó {len(data['text'])} palabras")

        # Keywords de cabeceros a buscar y mejorar (principales + sub-headers)
        keywords = ["percepciones", "deducciones", "gravado", "exento", "percep", "deduc", "tipo", "clave", "concepto", "importe"]
        detected_headers = []

        n_boxes = len(data['text'])
        for i in range(n_boxes):
            text = data['text'][i].strip().lower()
            if text and len(text) > 2:  # Ignorar texto muy corto
                # Verificar si contiene alguna keyword (con tolerancia a errores pero evitando falsos positivos)
                matched = False
                matched_keyword = None

                for keyword in keywords:
                    # Para keywords largas: matching exacto o muy similar
                    if keyword in ["percepciones", "deducciones"]:
                        if (text == keyword or
                            (len(text) >= 7 and keyword in text) or
                            (len(text) >= 7 and text in keyword and len(text)/len(keyword) > 0.6)):
                            matched = True
                            matched_keyword = keyword
                            break
                    # Para sub-headers: matching más estricto
                    elif keyword == "tipo":
                        if text in ["tipo", "tip", "tpo", "lipo"]:
                            matched = True
                            matched_keyword = keyword
                            break
                    elif keyword == "clave":
                        if text in ["clave", "clav", "ciave", "cla"]:
                            matched = True
                            matched_keyword = keyword
                            break
                    elif keyword == "concepto":
                        if text in ["concepto", "concep", "concept", "conc"]:
                            matched = True
                            matched_keyword = keyword
                            break
                    elif keyword == "importe":
                        if text in ["importe", "import", "impor"]:
                            matched = True
                            matched_keyword = keyword
                            break
                    # Para otros keywords
                    elif keyword in text or text in keyword:
                        if len(text) >= 4:  # Al menos 4 caracteres para otros
                            matched = True
                            matched_keyword = keyword
                            break

                if matched and matched_keyword:
                    x = data['left'][i]
                    y = data['top'][i]
                    w = data['width'][i]
                    h = data['height'][i]

                    # Usar el keyword original en lugar del texto detectado
                    detected_headers.append({
                        'text': matched_keyword.capitalize(),
                        'x': x,
                        'y': y,
                        'w': w,
                        'h': h
                    })
                    print(f"DEBUG: Detectado cabecero '{text}' -> '{matched_keyword}' en ({x},{y})")

        # Buscar barras blancas/claras debajo de headers principales para agregar sub-headers
        img_width = image.shape[1]
        img_height = image.shape[0]

        # Detectar si hay headers principales (Percepciones/Deducciones) O si la imagen es grande (>150px)
        has_main_headers = any(h['text'].lower() in ['percepciones', 'deducciones'] for h in detected_headers)

        # Para tablas grandes, siempre intentar buscar barra blanca
        if img_height > 100:  # Umbral reducido para capturar tablas más pequeñas
            print(f"DEBUG: Headers principales detectados, buscando barra blanca para sub-headers")

            # Convertir a grayscale
            if len(image.shape) == 3:
                gray_check = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray_check = image.copy()

            # Buscar filas con píxeles mayormente blancos (>200)
            bright_mask = gray_check > 200
            rows_with_white = np.sum(bright_mask, axis=1)

            # ESTRATEGIA: Buscar solo la PRIMERA barra negra con umbral adaptativo
            # Calcular umbral dinámico basado en el brillo de la imagen
            avg_brightness = np.mean(gray_check)

            # Si la imagen es clara (alta calidad), usar umbral más bajo
            # Si es oscura, usar umbral más alto
            if avg_brightness > 180:
                dark_threshold = 80  # Imagen muy clara
            elif avg_brightness > 150:
                dark_threshold = 60  # Imagen clara
            else:
                dark_threshold = 50  # Imagen normal/oscura

            print(f"DEBUG: Brillo promedio={avg_brightness:.1f}, umbral_oscuridad={dark_threshold}")

            dark_mask = gray_check < dark_threshold
            rows_with_black = np.sum(dark_mask, axis=1)

            # Encontrar la primera barra negra gruesa
            black_bar_y_start = None
            black_bar_y_end = None
            bar_start = None
            for y in range(img_height):
                if rows_with_black[y] > img_width * 0.5:
                    if bar_start is None:
                        bar_start = y
                else:
                    if bar_start is not None:
                        bar_end = y - 1
                        if bar_end - bar_start > 10:  # Barra gruesa
                            black_bar_y_start = bar_start
                            black_bar_y_end = bar_end
                            print(f"DEBUG: Primera barra negra detectada en y={bar_start} a y={bar_end}")
                            break  # Solo la primera
                        bar_start = None

            # Si encontramos la barra negra, usar proporciones fijas basadas en dimensiones de celdas
            if black_bar_y_end is not None:
                # Orden: Tipo, Clave, Concepto, Importe(2 celdas), Tipo, Clave, Concepto, Importe(2 celdas)
                sub_labels = ['Tipo', 'Clave', 'Concepto', 'Importe', 'Tipo', 'Clave', 'Concepto', 'Importe']
                sub_y = black_bar_y_end + 3

                # Font para medir ancho de texto
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.35
                thickness = 1

                # Usar proporciones fijas para las columnas (independiente del tamaño de imagen)
                # La tabla se divide en 2 secciones: 50% Percepciones, 50% Deducciones
                # Cada sección tiene: Tipo(7%), Clave(7%), Concepto(18%), Importe(18%)

                # Proporciones acumulativas desde el inicio de la imagen
                col_proportions = [
                    0.035,  # 1. Tipo (centro de 0-7%)
                    0.105,  # 2. Clave (centro de 7-14%)
                    0.23,   # 3. Concepto (centro de 14-32%)
                    0.41,   # 4. Importe (centro de 32-50%, 2 celdas)
                    0.535,  # 5. Tipo (centro de 50-57%)
                    0.605,  # 6. Clave (centro de 57-64%)
                    0.73,   # 7. Concepto (centro de 64-82%)
                    0.91    # 8. Importe (centro de 82-100%, 2 celdas)
                ]

                col_centers = [int(img_width * prop) for prop in col_proportions]
                print(f"DEBUG: Usando proporciones fijas, centros: {col_centers}")

                # Agregar sub-headers alineados con las 8 columnas
                for i, label in enumerate(sub_labels):
                    # Calcular ancho del texto para centrarlo
                    (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)
                    text_x = col_centers[i] - (text_w // 2)  # Centrar horizontalmente

                    detected_headers.append({
                        'text': label,
                        'x': text_x,
                        'y': sub_y,
                        'w': text_w + 10,
                        'h': text_h + 4
                    })
                    print(f"DEBUG: Sub-header columna {i+1} '{label}' en ({text_x},{sub_y}), centro={col_centers[i]}")

        if not detected_headers:
            print("DEBUG: No se detectaron cabeceros para mejorar")
            return image

        # Trabajar en la imagen original completa
        enhanced_image = image.copy()

        # Para cada cabecero detectado
        for header in detected_headers:
            x, y, w, h = header['x'], header['y'], header['w'], header['h']

            # Detectar si el fondo es oscuro o claro ANTES de modificar
            # Extraer región donde irá el texto desde la imagen ORIGINAL
            region_y1 = max(0, y - 3)
            region_y2 = min(image.shape[0], y + h + 3)
            region_x1 = max(0, x - 3)
            region_x2 = min(image.shape[1], x + w + 3)

            region = image[region_y1:region_y2, region_x1:region_x2]  # Leer de imagen ORIGINAL

            # Calcular brillo promedio de la región
            if len(region.shape) == 3:
                region_gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            else:
                region_gray = region.copy()

            avg_brightness = np.mean(region_gray)
            is_dark_background = avg_brightness < 100

            print(f"DEBUG: Header '{header['text']}' en ({x},{y}), brillo={avg_brightness:.1f}, fondo={'oscuro' if is_dark_background else 'claro'}")

            # 1. Limpiar región original con padding
            padding = 3
            if is_dark_background:
                # Fondo oscuro: limpiar con negro
                cv2.rectangle(enhanced_image, (x-padding, y-padding), (x+w+padding, y+h+padding), (0, 0, 0), -1)
            else:
                # Fondo claro: limpiar con blanco
                cv2.rectangle(enhanced_image, (x-padding, y-padding), (x+w+padding, y+h+padding), (255, 255, 255), -1)

            # 2. Calcular tamaño de fuente óptimo (reducido)
            font_scale = h / 30.0
            font_scale = max(0.35, min(0.9, font_scale))

            # 3. Sobrescribir con texto más delgado
            font = cv2.FONT_HERSHEY_SIMPLEX
            thickness = 1

            # Color del texto: blanco si fondo oscuro, negro si fondo claro
            if is_dark_background:
                color = (255, 255, 255)  # Blanco para fondo oscuro
            else:
                color = (0, 0, 0)  # Negro para fondo claro

            # Calcular posición del texto
            text_size = cv2.getTextSize(header['text'], font, font_scale, thickness)[0]
            text_x = x
            text_y = y + h - 3

            # Dibujar texto
            cv2.putText(
                enhanced_image,
                header['text'],
                (text_x, text_y),
                font,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA
            )

        print(f"DEBUG: Mejorados {len(detected_headers)} cabeceros")
        return enhanced_image

    except Exception as e:
        print(f"DEBUG: Error en detect_and_enhance_headers: {e}")
        import traceback
        traceback.print_exc()
        return image  # Retornar imagen original en caso de error


def detect_and_enhance_headers_colored(image: np.ndarray, header_region_height: int = None, header_color: Tuple[int, int, int] = (255, 0, 0)) -> np.ndarray:
    """
    Detecta cabeceros en toda la tabla y los sobrescribe con texto renderizado en color específico.
    Similar a detect_and_enhance_headers pero permite especificar el color de los headers.

    Args:
        image: Imagen de la tabla completa
        header_region_height: Ignorado, se procesa toda la imagen
        header_color: Color BGR para los headers (default: azul = (255, 0, 0))

    Returns:
        Imagen con cabeceros mejorados en color
    """
    try:
        # Analizar calidad de imagen
        quality = analyze_image_quality(image)

        # Si la calidad es baja, aplicar mejoras
        if quality['needs_enhancement']:
            image = enhance_low_quality_image(image)

        # Usar toda la imagen en lugar de solo una región
        # Convertir a grayscale si es necesario
        if len(image.shape) == 3:
            gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray_image = image.copy()

        # Preprocesamiento: Aplicar INVERSIÓN DE COLORES (negativo)
        inverted = 255 - gray_image
        print(f"DEBUG: Aplicando inversión de colores para mejorar OCR")

        # Ejecutar OCR con imagen invertida
        data = pytesseract.image_to_data(
            inverted,
            config=r'--oem 3 --psm 6 -l spa',
            output_type=pytesseract.Output.DICT
        )

        print(f"DEBUG enhance_headers_colored: Imagen tamaño {image.shape}, OCR detectó {len(data['text'])} palabras")

        # Keywords de cabeceros
        keywords = ["percepciones", "deducciones", "gravado", "exento", "percep", "deduc", "tipo", "clave", "concepto", "importe"]
        detected_headers = []

        n_boxes = len(data['text'])
        for i in range(n_boxes):
            text = data['text'][i].strip().lower()
            if text and len(text) > 2:
                matched = False
                matched_keyword = None

                for keyword in keywords:
                    if keyword in ["percepciones", "deducciones"]:
                        if (text == keyword or
                            (len(text) >= 7 and keyword in text) or
                            (len(text) >= 7 and text in keyword and len(text)/len(keyword) > 0.6)):
                            matched = True
                            matched_keyword = keyword
                            break
                    elif keyword == "tipo":
                        if text in ["tipo", "tip", "tpo", "lipo"]:
                            matched = True
                            matched_keyword = keyword
                            break
                    elif keyword == "clave":
                        if text in ["clave", "clav", "ciave", "cla"]:
                            matched = True
                            matched_keyword = keyword
                            break
                    elif keyword == "concepto":
                        if text in ["concepto", "concep", "concept", "conc"]:
                            matched = True
                            matched_keyword = keyword
                            break
                    elif keyword == "importe":
                        if text in ["importe", "import", "impor"]:
                            matched = True
                            matched_keyword = keyword
                            break
                    elif keyword in text or text in keyword:
                        if len(text) >= 4:
                            matched = True
                            matched_keyword = keyword
                            break

                if matched and matched_keyword:
                    x = data['left'][i]
                    y = data['top'][i]
                    w = data['width'][i]
                    h = data['height'][i]

                    detected_headers.append({
                        'text': matched_keyword.capitalize(),
                        'x': x,
                        'y': y,
                        'w': w,
                        'h': h
                    })
                    print(f"DEBUG: Detectado cabecero '{text}' -> '{matched_keyword}' en ({x},{y})")

        # Buscar barras para sub-headers
        img_width = image.shape[1]
        img_height = image.shape[0]

        if img_height > 100:
            print(f"DEBUG: Buscando barra para sub-headers")

            if len(image.shape) == 3:
                gray_check = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray_check = image.copy()

            bright_mask = gray_check > 200
            rows_with_white = np.sum(bright_mask, axis=1)

            avg_brightness = np.mean(gray_check)

            if avg_brightness > 180:
                dark_threshold = 80
            elif avg_brightness > 150:
                dark_threshold = 60
            else:
                dark_threshold = 50

            print(f"DEBUG: Brillo promedio={avg_brightness:.1f}, umbral_oscuridad={dark_threshold}")

            dark_mask = gray_check < dark_threshold
            rows_with_black = np.sum(dark_mask, axis=1)

            black_bar_y_end = None
            bar_start = None
            for y in range(img_height):
                if rows_with_black[y] > img_width * 0.5:
                    if bar_start is None:
                        bar_start = y
                else:
                    if bar_start is not None:
                        bar_end = y - 1
                        if bar_end - bar_start > 10:
                            black_bar_y_end = bar_end
                            print(f"DEBUG: Primera barra negra detectada en y={bar_start} a y={bar_end}")
                            break
                        bar_start = None

            if black_bar_y_end is not None:
                sub_labels = ['Tipo', 'Clave', 'Concepto', 'Importe', 'Tipo', 'Clave', 'Concepto', 'Importe']
                sub_y = black_bar_y_end + 3

                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.35
                thickness = 1

                col_proportions = [
                    0.035, 0.105, 0.23, 0.41,
                    0.535, 0.605, 0.73, 0.91
                ]

                col_centers = [int(img_width * prop) for prop in col_proportions]
                print(f"DEBUG: Usando proporciones fijas, centros: {col_centers}")

                for i, label in enumerate(sub_labels):
                    (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)
                    text_x = col_centers[i] - (text_w // 2)

                    detected_headers.append({
                        'text': label,
                        'x': text_x,
                        'y': sub_y,
                        'w': text_w + 10,
                        'h': text_h + 4
                    })
                    print(f"DEBUG: Sub-header columna {i+1} '{label}' en ({text_x},{sub_y})")

        if not detected_headers:
            print("DEBUG: No se detectaron cabeceros para mejorar")
            return image

        # Trabajar en la imagen original completa
        enhanced_image = image.copy()

        # Convertir a BGR si es grayscale para poder usar colores
        if len(enhanced_image.shape) == 2:
            enhanced_image = cv2.cvtColor(enhanced_image, cv2.COLOR_GRAY2BGR)

        # Para cada cabecero detectado
        for header in detected_headers:
            x, y, w, h = header['x'], header['y'], header['w'], header['h']

            # Detectar si el fondo es oscuro o claro
            region_y1 = max(0, y - 3)
            region_y2 = min(image.shape[0], y + h + 3)
            region_x1 = max(0, x - 3)
            region_x2 = min(image.shape[1], x + w + 3)

            region = image[region_y1:region_y2, region_x1:region_x2]

            if len(region.shape) == 3:
                region_gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            else:
                region_gray = region.copy()

            avg_brightness = np.mean(region_gray)
            is_dark_background = avg_brightness < 100

            print(f"DEBUG: Header '{header['text']}' en ({x},{y}), brillo={avg_brightness:.1f}, fondo={'oscuro' if is_dark_background else 'claro'}")

            # Limpiar región con padding
            padding = 3
            if is_dark_background:
                cv2.rectangle(enhanced_image, (x-padding, y-padding), (x+w+padding, y+h+padding), (0, 0, 0), -1)
            else:
                cv2.rectangle(enhanced_image, (x-padding, y-padding), (x+w+padding, y+h+padding), (255, 255, 255), -1)

            # Calcular tamaño de fuente
            font_scale = h / 30.0
            font_scale = max(0.35, min(0.9, font_scale))

            font = cv2.FONT_HERSHEY_SIMPLEX
            thickness = 1

            # Usar el color especificado para los headers
            color = header_color

            # Calcular posición del texto
            text_size = cv2.getTextSize(header['text'], font, font_scale, thickness)[0]
            text_x = x
            text_y = y + h - 3

            # Dibujar texto en color
            cv2.putText(
                enhanced_image,
                header['text'],
                (text_x, text_y),
                font,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA
            )

        print(f"DEBUG: Mejorados {len(detected_headers)} cabeceros en color")
        return enhanced_image

    except Exception as e:
        print(f"DEBUG: Error en detect_and_enhance_headers_colored: {e}")
        import traceback
        traceback.print_exc()
        return image


def validate_table_headers(image_region: np.ndarray) -> Dict:
    """
    Valida que la región de tabla contenga los sub-cabeceros necesarios:
    - Tipo
    - Clave
    - Concepto
    - Importe

    Args:
        image_region: Región de imagen (primeros 40px de la tabla)

    Returns:
        Dict: {is_valid: bool, headers_found: list, missing_headers: list}
    """
    required_headers = ["tipo", "clave", "concepto", "importe"]
    headers_found = []

    try:
        # Aplicar mejoras agresivas para texto pequeño
        if len(image_region.shape) == 3:
            gray = cv2.cvtColor(image_region, cv2.COLOR_BGR2GRAY)
        else:
            gray = image_region.copy()

        # Pipeline agresivo de mejora
        # 1. Denoising
        denoised = cv2.fastNlMeansDenoising(gray, None, h=8, templateWindowSize=7, searchWindowSize=21)

        # 2. CLAHE agresivo
        clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)

        # 3. Sharpening fuerte
        kernel_sharpen = np.array([[-1, -1, -1],
                                   [-1,  9, -1],
                                   [-1, -1, -1]])
        sharpened = cv2.filter2D(enhanced, -1, kernel_sharpen)

        # 4. Morphology close para conectar texto
        kernel_morph = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(sharpened, cv2.MORPH_CLOSE, kernel_morph)

        # 5. Adaptive threshold
        binary = cv2.adaptiveThreshold(
            closed, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11, 2
        )

        # Ejecutar OCR con Tesseract
        text = pytesseract.image_to_string(binary, config=r'--oem 3 --psm 6 -l spa').lower()

        print(f"DEBUG: Texto en región de cabeceros: '{text[:100]}'...")

        # Buscar cada header requerido
        for header in required_headers:
            if header in text:
                headers_found.append(header)

        missing_headers = [h for h in required_headers if h not in headers_found]

        is_valid = len(missing_headers) == 0

        print(f"DEBUG: Headers encontrados: {headers_found}, Faltantes: {missing_headers}, Válida: {is_valid}")

        return {
            "is_valid": is_valid,
            "headers_found": headers_found,
            "missing_headers": missing_headers
        }

    except Exception as e:
        print(f"DEBUG: Error en validación de headers: {e}")
        return {
            "is_valid": False,
            "headers_found": [],
            "missing_headers": required_headers,
            "error": str(e)
        }


def detect_and_correct_skew(image: np.ndarray) -> np.ndarray:
    """
    Detecta y corrige la inclinación (skew) de una imagen usando Hough Lines.

    Args:
        image: Imagen numpy array (BGR o grayscale)

    Returns:
        Imagen corregida sin inclinación
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Detectar bordes
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    # Detectar líneas
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100,
                           minLineLength=gray.shape[1]*0.3, maxLineGap=20)

    if lines is None:
        print("DEBUG: No se detectaron líneas para corrección de skew")
        return image

    # Calcular ángulos de líneas horizontales
    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi

        # Filtrar líneas casi horizontales (±10 grados)
        if abs(angle) < 10 or abs(angle - 180) < 10 or abs(angle + 180) < 10:
            # Normalizar a rango -10 a +10
            if angle > 90:
                angle = angle - 180
            elif angle < -90:
                angle = angle + 180
            angles.append(angle)

    if not angles:
        print("DEBUG: No se detectaron líneas horizontales para skew")
        return image

    # Calcular ángulo mediano
    median_angle = np.median(angles)

    print(f"DEBUG: Ángulo de inclinación detectado: {median_angle:.2f}°")

    # Solo corregir si el ángulo es significativo (> 0.5 grados)
    if abs(median_angle) > 0.5:
        # Rotar imagen
        h, w = gray.shape if len(image.shape) == 2 else image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, median_angle, 1.0)

        # Calcular nuevas dimensiones
        cos = np.abs(M[0, 0])
        sin = np.abs(M[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))

        # Ajustar matriz
        M[0, 2] += (new_w / 2) - center[0]
        M[1, 2] += (new_h / 2) - center[1]

        # Rotar
        if len(image.shape) == 3:
            corrected = cv2.warpAffine(image, M, (new_w, new_h),
                                     flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=(255, 255, 255))
        else:
            corrected = cv2.warpAffine(image, M, (new_w, new_h),
                                     flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=255)

        print(f"DEBUG: Imagen corregida, rotada {median_angle:.2f}°")
        return corrected
    else:
        print(f"DEBUG: Ángulo muy pequeño ({median_angle:.2f}°), no se corrige")
        return image


def detect_salud_tables_by_keywords(image: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """
    Detecta tablas en recibos de salud CUU usando keywords OCR.

    Tabla 1 (derecha): Detecta todas las líneas horizontales hasta encontrar un gap >50px
    Tabla 2: Desde "DATOS DEL TRABAJADOR" + 500px

    Args:
        image: Imagen numpy array (BGR o grayscale)

    Returns:
        Lista de 2 bounding boxes [(x1, y1, w1, h1), (x2, y2, w2, h2)]
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    img_height, img_width = gray.shape
    print(f"DEBUG: Imagen para OCR: {img_width}x{img_height}")

    # Preprocesamiento agresivo para mejorar OCR
    print("DEBUG: Aplicando preprocesamiento mejorado para OCR...")

    # 1. Upscaling 2x para mejorar resolución
    scale_factor = 2
    if img_width < 1200:
        scale_factor = max(2, int(1200 / img_width) + 1)

    gray_upscaled = cv2.resize(gray, None, fx=scale_factor, fy=scale_factor,
                               interpolation=cv2.INTER_CUBIC)
    print(f"DEBUG: Upscaling {scale_factor}x -> {gray_upscaled.shape[1]}x{gray_upscaled.shape[0]}")

    # 2. Denoising agresivo
    denoised = cv2.fastNlMeansDenoising(gray_upscaled, None, h=10,
                                        templateWindowSize=7, searchWindowSize=21)

    # 3. CLAHE para mejorar contraste
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # 4. Sharpening agresivo
    kernel_sharpen = np.array([[-1, -1, -1],
                              [-1,  9, -1],
                              [-1, -1, -1]])
    sharpened = cv2.filter2D(enhanced, -1, kernel_sharpen)

    # 5. Ajuste de brillo/contraste
    alpha = 1.3  # Contraste
    beta = 15    # Brillo
    adjusted = cv2.convertScaleAbs(sharpened, alpha=alpha, beta=beta)

    # 6. Binarización adaptativa Sauvola (mejor para texto con fondo irregular)
    try:
        from skimage.filters import threshold_sauvola
        window_size = 25
        thresh_sauvola = threshold_sauvola(adjusted, window_size=window_size, k=0.2)
        binary = (adjusted > thresh_sauvola).astype(np.uint8) * 255
        print("DEBUG: Binarización Sauvola aplicada")
    except:
        # Fallback: Otsu
        _, binary = cv2.threshold(adjusted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        print("DEBUG: Binarización Otsu aplicada (fallback)")

    # 7. Morphological closing para conectar texto fragmentado
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # Ejecutar OCR sobre imagen mejorada
    print("DEBUG: Ejecutando OCR para detectar tablas de salud...")
    all_text_lines = []

    try:
        paddle_ocr = get_paddle_ocr()
        if paddle_ocr:
            print("DEBUG: Usando PaddleOCR")
            result = paddle_ocr.ocr(binary, cls=True)

            if result and result[0]:
                for line in result[0]:
                    text = line[1][0]
                    bbox_coords = line[0]
                    # Escalar coordenadas de vuelta a tamaño original
                    x_coords = [pt[0] / scale_factor for pt in bbox_coords]
                    y_coords = [pt[1] / scale_factor for pt in bbox_coords]

                    all_text_lines.append({
                        "text": text,
                        "bbox": (int(min(x_coords)), int(min(y_coords)),
                                int(max(x_coords)), int(max(y_coords))),
                        "y_center": (min(y_coords) + max(y_coords)) / 2
                    })
        else:
            print("DEBUG: Usando Tesseract con imagen mejorada")
            # Tesseract funciona mejor con imagen binaria limpia
            data = pytesseract.image_to_data(
                binary,
                config=r'--oem 3 --psm 6 -l spa',
                output_type=pytesseract.Output.DICT
            )

            words_by_line = {}
            for i in range(len(data['text'])):
                text = data['text'][i].strip()
                if text:
                    # Coordenadas en imagen escalada
                    x = data['left'][i]
                    y = data['top'][i]
                    w = data['width'][i]
                    h = data['height'][i]
                    y_center = y + h / 2

                    found_line = False
                    for line_y in list(words_by_line.keys()):
                        if abs(line_y - y_center) < 10 * scale_factor:  # Ajustar tolerancia por escala
                            words_by_line[line_y].append({"text": text, "x": x, "y": y, "w": w, "h": h})
                            found_line = True
                            break

                    if not found_line:
                        words_by_line[y_center] = [{"text": text, "x": x, "y": y, "w": w, "h": h}]

            for line_y, words in words_by_line.items():
                words.sort(key=lambda w: w["x"])
                line_text = " ".join([w["text"] for w in words])

                # Coordenadas en imagen escalada
                x_min = min([w["x"] for w in words])
                y_min = min([w["y"] for w in words])
                x_max = max([w["x"] + w["w"] for w in words])
                y_max = max([w["y"] + w["h"] for w in words])

                # Escalar de vuelta a tamaño original
                all_text_lines.append({
                    "text": line_text,
                    "bbox": (int(x_min / scale_factor), int(y_min / scale_factor),
                            int(x_max / scale_factor), int(y_max / scale_factor)),
                    "y_center": line_y / scale_factor
                })

        print(f"DEBUG: {len(all_text_lines)} líneas detectadas")
        for i, line in enumerate(all_text_lines[:50]):  # Mostrar hasta 50 líneas
            print(f"  Línea {i}: '{line['text']}' en y={line['y_center']:.0f}")

    except Exception as e:
        print(f"DEBUG: Error en OCR: {e}")
        import traceback
        traceback.print_exc()

    # Buscar keywords con fuzzy matching (tolerante a errores de OCR)
    datos_trabajador_y = None

    # Keywords de tabla 1 (derecha, arriba)
    # Usar keywords que aparecen realmente en la imagen y son detectables por OCR
    table1_keywords = {
        "regimen resiste": 0.5,
        "regimen": 0.6,
        "resiste": 0.6,
        "certificado": 0.5,
        "rqsi": 0.6,
        "r.q.s.i": 0.6,
        "quincena": 0.5,
        "regularizado": 0.5,
        "numero": 0.7  # Más genérico, threshold más alto para evitar false positives
    }
    table1_keyword_positions = []

    print(f"DEBUG: Buscando keywords de tabla 1...")

    # Palabras clave target para tabla 2
    target_datos = "datos"
    target_trabajador = "trabajador"

    for line in all_text_lines:
        text_lower = line['text'].lower()
        text_clean = ''.join(c for c in text_lower if c.isalnum() or c.isspace())

        # Buscar keywords de tabla 1
        for keyword, threshold in table1_keywords.items():
            # Fuzzy matching en toda la línea (no word-by-word)
            similarity = textdistance.levenshtein.normalized_similarity(text_lower, keyword)
            if similarity > threshold:
                table1_keyword_positions.append({
                    'keyword': keyword,
                    'y': line['y_center'],
                    'similarity': similarity,
                    'text': line['text']
                })
                print(f"DEBUG: Tabla 1 keyword '{keyword}' encontrado (sim={similarity:.2f}) en y={line['y_center']:.0f}, texto='{line['text']}'")

        # También buscar matches parciales más flexibles
        words = text_clean.split()
        for keyword, threshold in table1_keywords.items():
            keyword_words = keyword.split()
            # Match si encontramos palabras clave dentro del texto
            for kw in keyword_words:
                if len(kw) >= 4:  # Solo palabras significativas
                    for word in words:
                        if len(word) >= 4:
                            similarity = textdistance.levenshtein.normalized_similarity(word, kw)
                            if similarity > threshold:
                                table1_keyword_positions.append({
                                    'keyword': f"{keyword} (palabra: {kw})",
                                    'y': line['y_center'],
                                    'similarity': similarity,
                                    'text': line['text']
                                })
                                print(f"DEBUG: Tabla 1 partial keyword '{kw}' (de '{keyword}') encontrado (sim={similarity:.2f}) en y={line['y_center']:.0f}, texto='{line['text']}'")
                                break

        # Buscar "DATOS DEL TRABAJADOR" con Levenshtein distance
        for i, word in enumerate(words):
            # Buscar "datos" (o similar como "cayos", "datas", etc.)
            if len(word) >= 4:
                similarity_datos = textdistance.levenshtein.normalized_similarity(word, target_datos)
                if similarity_datos > 0.5:  # 50% similar (más permisivo)
                    # Buscar "trabajador" en las siguientes 5 palabras (sin filtro de longitud)
                    for j in range(i+1, min(i+6, len(words))):
                        similarity_trabajador = textdistance.levenshtein.normalized_similarity(
                            words[j], target_trabajador)
                        if similarity_trabajador > 0.5:  # 50% similar
                            datos_trabajador_y = line['y_center']
                            print(f"DEBUG: Encontrado 'DATOS DEL TRABAJADOR' (fuzzy: d={similarity_datos:.2f}, t={similarity_trabajador:.2f}) en y={datos_trabajador_y:.0f}, palabras=[{word}, {words[j]}], texto='{line['text']}'")
                            break
                    if datos_trabajador_y:
                        break

    # Ordenar keywords de tabla 1 por posición Y
    table1_keyword_positions.sort(key=lambda x: x['y'])
    if table1_keyword_positions:
        print(f"DEBUG: {len(table1_keyword_positions)} keywords de tabla 1 encontrados")
        print(f"DEBUG: Rango Y de keywords tabla 1: {table1_keyword_positions[0]['y']:.0f} - {table1_keyword_positions[-1]['y']:.0f}")

    # Detectar líneas horizontales SOLO en la mitad derecha (tabla 1)
    # Estrategia: detectar líneas en toda la imagen, pero filtrar solo las de la mitad derecha
    denoised = cv2.fastNlMeansDenoising(gray, None, h=7, templateWindowSize=7, searchWindowSize=21)
    edges = cv2.Canny(denoised, 30, 100, apertureSize=3)  # Umbrales más bajos para detectar más líneas

    # Detectar líneas en toda la imagen primero
    right_half_x = int(img_width * 0.5)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50,  # threshold más bajo
                           minLineLength=int(img_width*0.15), maxLineGap=30)  # minLineLength más corto

    horizontal_lines = []
    horizontal_lines_right = []  # Líneas solo en la mitad derecha
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
            if angle < 10:  # Línea horizontal
                y_avg = (y1 + y2) / 2
                x_avg = (x1 + x2) / 2
                horizontal_lines.append(y_avg)
                # Filtrar solo líneas en la mitad derecha (o que crucen la mitad)
                if x_avg > right_half_x * 0.8 or (x1 > right_half_x * 0.7 and x2 > right_half_x * 0.7):
                    horizontal_lines_right.append(y_avg)

    horizontal_lines = sorted(set([round(y) for y in horizontal_lines]))
    horizontal_lines_right = sorted(set([round(y) for y in horizontal_lines_right]))
    print(f"DEBUG: {len(horizontal_lines)} líneas horizontales totales detectadas: {horizontal_lines[:15]}")
    print(f"DEBUG: {len(horizontal_lines_right)} líneas horizontales en lado derecho: {horizontal_lines_right[:15]}")

    # Usar líneas de la mitad derecha para tabla 1
    horizontal_lines = horizontal_lines_right if horizontal_lines_right else horizontal_lines

    # Tabla 1: ENFOQUE HÍBRIDO usando keywords + líneas horizontales + geometría
    table1_bbox = None
    table1_x_start = int(img_width * 0.5)  # Mitad derecha

    # Estrategia 1: Si hay keywords detectados, usarlos como guía
    if table1_keyword_positions:
        # Inicio: primer keyword encontrado (o primera línea horizontal si es antes)
        table1_y_start = int(table1_keyword_positions[0]['y'])

        # Si hay líneas horizontales antes del primer keyword, usar la primera línea
        if horizontal_lines and horizontal_lines[0] < table1_y_start:
            table1_y_start = int(horizontal_lines[0])
            print(f"DEBUG: Tabla 1 inicia en primera línea horizontal (y={table1_y_start})")
        else:
            print(f"DEBUG: Tabla 1 inicia en primer keyword (y={table1_y_start})")

        # Fin: usar "DATOS DEL TRABAJADOR" como límite definitivo
        if datos_trabajador_y:
            table1_y_end = int(datos_trabajador_y) - 20  # Margen de 20px
            print(f"DEBUG: Tabla 1 termina antes de 'DATOS DEL TRABAJADOR' (y={table1_y_end})")
        else:
            # Fallback: último keyword + margen de 30px
            table1_y_end = int(table1_keyword_positions[-1]['y']) + 30
            print(f"DEBUG: Tabla 1 termina en último keyword + margen (y={table1_y_end})")

        # Validación: altura mínima
        table1_height = table1_y_end - table1_y_start
        if table1_height < 60:
            print(f"DEBUG: Tabla 1 muy pequeña (h={table1_height}), ajustando...")
            if datos_trabajador_y:
                table1_y_end = int(datos_trabajador_y) - 10
            else:
                table1_y_end = table1_y_start + 120
            table1_height = table1_y_end - table1_y_start

        table1_bbox = (table1_x_start, table1_y_start, img_width - table1_x_start, table1_height)
        print(f"DEBUG: Tabla 1 (keywords): x={table1_x_start}, y={table1_y_start}, y_end={table1_y_end}, h={table1_height}")

    # Estrategia 2: Usar líneas horizontales + "DATOS DEL TRABAJADOR" (MÁS ROBUSTO)
    elif len(horizontal_lines) >= 2:
        table1_y_start = int(horizontal_lines[0])

        # Determinar fin usando "DATOS DEL TRABAJADOR" o gap
        if datos_trabajador_y:
            table1_y_end = max(int(datos_trabajador_y) - 20, table1_y_start + 50)
            print(f"DEBUG: Tabla 1 termina antes de 'DATOS DEL TRABAJADOR' (fallback líneas)")
        else:
            # Buscar gap grande
            table1_y_end = int(horizontal_lines[-1])
            for i in range(len(horizontal_lines) - 1):
                gap = horizontal_lines[i+1] - horizontal_lines[i]
                if gap > 80:
                    table1_y_end = int(horizontal_lines[i]) + 30
                    print(f"DEBUG: Gap grande detectado ({gap}px) entre línea {i} y {i+1}")
                    break

        table1_height = table1_y_end - table1_y_start
        if table1_height < 80:
            table1_height = min(150, img_height - table1_y_start)
            table1_y_end = table1_y_start + table1_height

        table1_bbox = (table1_x_start, table1_y_start, img_width - table1_x_start, table1_height)
        print(f"DEBUG: Tabla 1 (fallback líneas): x={table1_x_start}, y={table1_y_start}, y_end={table1_y_end}, h={table1_height}")

    else:
        print(f"DEBUG: No se encontraron keywords ni líneas para tabla 1, usando fallback geométrico")
        # Fallback geométrico: mitad derecha superior
        if datos_trabajador_y:
            table1_bbox = (table1_x_start, 0, int(img_width * 0.5), max(int(datos_trabajador_y) - 20, 150))
        else:
            table1_bbox = (table1_x_start, 0, int(img_width * 0.5), int(img_height * 0.3))

    # Tabla 2: buscar header "CLAVE/CONCEPTO/IMPORTE" y empezar DESPUÉS
    table2_bbox = None

    # Buscar el header "CLAVE", "CONCEPTO", "IMPORTE" en toda la imagen (o después de tabla 1)
    header_y = None
    search_start_y = table1_keyword_positions[-1]['y'] + 20 if table1_keyword_positions else (table1_bbox[1] if table1_bbox else 0)

    for line in all_text_lines:
        if line['y_center'] > search_start_y:  # Buscar después de tabla 1
            text_lower = line['text'].lower()
            # Buscar línea con múltiples keywords del header
            has_clave = 'clave' in text_lower
            has_concepto = 'concepto' in text_lower or 'concepo' in text_lower  # typo común en OCR
            has_importe = 'importe' in text_lower or 'importa' in text_lower

            # Si tiene al menos 2 de los 3 keywords, es el header
            matches = sum([has_clave, has_concepto, has_importe])
            if matches >= 2:
                header_y = line['y_center']
                print(f"DEBUG: Header tabla 2 encontrado en y={header_y:.0f}, texto='{line['text']}' (matches={matches})")
                break

    # Empezar tabla 2 DESPUÉS del header
    if header_y:
        table2_y_start = int(header_y) + 40  # +40px para saltar el header completo
        print(f"DEBUG: Tabla 2 inicia después del header en y={table2_y_start}")
    elif datos_trabajador_y:
        # Fallback: si no encontramos header pero sí DATOS DEL TRABAJADOR
        table2_y_start = int(datos_trabajador_y) + 80
        print(f"DEBUG: No se encontró header, tabla 2 inicia en y={table2_y_start} (DATOS+80px)")
    else:
        # Fallback final: mitad inferior de la imagen
        print(f"DEBUG: Usando fallback geométrico para tabla 2")
        table2_y_start = int(img_height * 0.3)

    table2_y_end = min(table2_y_start + 500, img_height)  # +500px desde el inicio
    table2_height = table2_y_end - table2_y_start
    table2_bbox = (0, table2_y_start, img_width, table2_height)
    print(f"DEBUG: Tabla 2: y={table2_y_start} hasta y={table2_y_end}, h={table2_height}")

    tables = []
    if table1_bbox:
        tables.append(table1_bbox)
    if table2_bbox:
        tables.append(table2_bbox)

    # Ordenar por Y
    tables.sort(key=lambda t: t[1])

    print(f"DEBUG: Total de tablas detectadas: {len(tables)}")
    return tables


def detect_tables_by_hough_and_ocr(image: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """
    Enfoque híbrido: Hough Line Transform + OCR para detectar tablas.

    1. Primero ejecuta OCR completo en la imagen para extraer TODO el texto
    2. Busca la frase exacta "Pago en una sola exhibicion" en el texto
    3. Si la encuentra, usa sus coordenadas para delimitar tabla 2
    4. Usa Hough Lines para refinar bordes

    Args:
        image: Imagen numpy array (BGR o grayscale)

    Returns:
        Lista de bounding boxes [(x, y, w, h), ...] ordenadas verticalmente
    """
    # Convertir a escala de grises
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    img_height, img_width = gray.shape

    # ========== PASO 0: OCR COMPLETO para encontrar "Pago en una sola exhibicion" ==========
    print("DEBUG: Ejecutando OCR completo en la imagen...")
    all_text_lines = []
    try:
        paddle_ocr = get_paddle_ocr()
        if paddle_ocr:
            print("DEBUG: Usando PaddleOCR")
            result = paddle_ocr.ocr(gray, cls=True)
            print(f"DEBUG: Resultado OCR type: {type(result)}, len: {len(result) if result else 'None'}")

            if result and result[0]:
                print(f"DEBUG: result[0] contiene {len(result[0])} líneas")
                for line in result[0]:
                    text = line[1][0]
                    bbox_coords = line[0]
                    x_coords = [pt[0] for pt in bbox_coords]
                    y_coords = [pt[1] for pt in bbox_coords]

                    all_text_lines.append({
                        "text": text,
                        "bbox": (int(min(x_coords)), int(min(y_coords)),
                                int(max(x_coords)), int(max(y_coords))),
                        "y_center": (min(y_coords) + max(y_coords)) / 2
                    })

                # Imprimir todo el texto detectado
                print(f"DEBUG: Total de líneas detectadas: {len(all_text_lines)}")
                for i, line in enumerate(all_text_lines[:30]):  # Primeras 30 líneas
                    print(f"  Línea {i}: '{line['text']}' en y={line['y_center']:.0f}")
            else:
                print("DEBUG: result es None o result[0] está vacío")
        else:
            # Fallback a Tesseract con detección de bboxes
            print("DEBUG: PaddleOCR NO disponible, usando Tesseract")
            try:
                data = pytesseract.image_to_data(
                    gray,
                    config=r'--oem 3 --psm 6 -l spa',
                    output_type=pytesseract.Output.DICT
                )

                n_boxes = len(data['text'])
                print(f"DEBUG: Tesseract detectó {n_boxes} elementos")

                # Agrupar palabras por línea (similar altura Y)
                words_by_line = {}
                for i in range(n_boxes):
                    text = data['text'][i].strip()
                    if text and len(text) > 0:
                        x = data['left'][i]
                        y = data['top'][i]
                        w = data['width'][i]
                        h = data['height'][i]
                        y_center = y + h / 2

                        # Buscar línea existente con Y similar (tolerancia 10px)
                        found_line = False
                        for line_y in list(words_by_line.keys()):
                            if abs(line_y - y_center) < 10:
                                words_by_line[line_y].append({
                                    "text": text,
                                    "x": x,
                                    "y": y,
                                    "w": w,
                                    "h": h
                                })
                                found_line = True
                                break

                        if not found_line:
                            words_by_line[y_center] = [{
                                "text": text,
                                "x": x,
                                "y": y,
                                "w": w,
                                "h": h
                            }]

                # Concatenar palabras de cada línea
                for line_y, words in words_by_line.items():
                    # Ordenar palabras por posición X
                    words.sort(key=lambda w: w["x"])

                    # Concatenar texto
                    line_text = " ".join([w["text"] for w in words])

                    # Calcular bbox que englobe todas las palabras
                    x_min = min([w["x"] for w in words])
                    y_min = min([w["y"] for w in words])
                    x_max = max([w["x"] + w["w"] for w in words])
                    y_max = max([w["y"] + w["h"] for w in words])

                    all_text_lines.append({
                        "text": line_text,
                        "bbox": (x_min, y_min, x_max, y_max),
                        "y_center": line_y
                    })

                print(f"DEBUG: Total de líneas concatenadas: {len(all_text_lines)}")
                for i, line in enumerate(all_text_lines[:30]):
                    print(f"  Línea {i}: '{line['text']}' en y={line['y_center']:.0f}")

            except Exception as tess_error:
                print(f"DEBUG: Error con Tesseract: {tess_error}")

    except Exception as e:
        import traceback
        print(f"DEBUG: Error en OCR completo: {e}")
        traceback.print_exc()

    # ========== PASO 1: Detección con Hough Lines ==========
    hough_boxes = []
    try:
        # Preprocessing suave para reducir ruido
        denoised = cv2.fastNlMeansDenoising(gray, None, h=7, templateWindowSize=7, searchWindowSize=21)

        # CLAHE suave
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)

        # Canny con parámetros conservadores
        edges = cv2.Canny(enhanced, 50, 150, apertureSize=3)

        # Hough Line Transform para detectar líneas
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100,
                               minLineLength=img_width*0.3, maxLineGap=20)

        if lines is not None:
            # Separar líneas horizontales y verticales
            h_lines = []
            v_lines = []

            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)

                # Líneas horizontales (ángulo cerca de 0 o 180)
                if angle < 10 or angle > 170:
                    h_lines.append((y1 + y2) // 2)  # Promedio Y
                # Líneas verticales (ángulo cerca de 90)
                elif 80 < angle < 100:
                    v_lines.append((x1 + x2) // 2)  # Promedio X

            # Agrupar líneas horizontales similares
            h_lines = sorted(set(h_lines))
            grouped_h = []
            if h_lines:
                current = [h_lines[0]]
                for y in h_lines[1:]:
                    if y - current[-1] < 15:  # Tolerancia
                        current.append(y)
                    else:
                        grouped_h.append(int(np.mean(current)))
                        current = [y]
                grouped_h.append(int(np.mean(current)))

            # Crear bboxes entre pares de líneas horizontales
            for i in range(len(grouped_h) - 1):
                y1 = grouped_h[i]
                y2 = grouped_h[i + 1]
                height = y2 - y1

                if 40 < height < img_height * 0.6:  # Altura razonable
                    margin = int(img_width * 0.02)
                    hough_boxes.append((margin, y1, img_width - 2*margin, height))
    except Exception as e:
        print(f"Hough Lines falló: {e}")

    # ========== PASO 2: Buscar "Pago en una sola exhibicion" y otras keywords ==========
    ocr_boxes = []
    try:
        if all_text_lines:
            # Buscar la frase "Pago en una sola exhibicion" (con tolerancia a errores OCR)
            pago_line = None

            for line in all_text_lines:
                text_lower = line["text"].lower()

                # Buscar patrones con tolerancia a errores OCR (pego, pago, pag)
                if (("pego" in text_lower and "una" in text_lower and "sol" in text_lower) or
                    ("pago" in text_lower and "una" in text_lower and "sol" in text_lower) or
                    ("pag" in text_lower and "una" in text_lower and "sol" in text_lower) or
                    ("pago" in text_lower and "exhib" in text_lower)):
                    pago_line = line
                    print(f"DEBUG: ¡Encontrada frase! '{line['text']}' en y={line['y_center']:.0f}")
                    break

            # Tabla 2: Si encontramos "Pago en una sola exhibicion"
            if pago_line:
                y_start = int(pago_line["y_center"])
                # Expandir hacia arriba 30px para tener espacio para sub-headers
                y1 = max(0, y_start - 30)
                y2 = min(img_height, y_start + 250)

                ocr_boxes.append((0, y1, img_width, y2 - y1))
                print(f"DEBUG: Tabla 2 (Percepciones/Deducciones) creada: x=0, y={y1}, w={img_width}, h={y2-y1} (expandida 30px arriba)")
            else:
                print("DEBUG: No se encontró la frase 'Pago en una sola exhibicion'")

                # Alternativa: Buscar barras negras horizontales (formato alternativo de nómina)
                gray_full = gray.copy()  # Usar la imagen gray ya existente
                dark_mask = gray_full < 50
                rows_with_black = np.sum(dark_mask, axis=1)

                # Buscar filas con >50% de píxeles negros
                black_header_rows = []
                for y in range(len(rows_with_black)):
                    if rows_with_black[y] > img_width * 0.5:
                        black_header_rows.append(y)

                # Agrupar filas consecutivas en barras
                if black_header_rows:
                    black_bars = []
                    current_bar_start = black_header_rows[0]
                    current_bar_end = black_header_rows[0]

                    for y in black_header_rows[1:]:
                        if y == current_bar_end + 1:
                            current_bar_end = y
                        else:
                            black_bars.append((current_bar_start, current_bar_end))
                            current_bar_start = y
                            current_bar_end = y
                    black_bars.append((current_bar_start, current_bar_end))

                    print(f"DEBUG: Detectadas {len(black_bars)} barras negras horizontales")

                    # La primera barra negra gruesa es el header de Percepciones/Deducciones
                    if black_bars:
                        first_bar_idx = None
                        for idx, (bar_start, bar_end) in enumerate(black_bars):
                            # Reducir umbral a 5px para detectar barras más delgadas
                            if bar_end - bar_start > 5:  # Barra gruesa
                                first_bar_idx = idx
                                print(f"DEBUG: Primera barra negra gruesa encontrada: idx={idx}, y={bar_start}-{bar_end}, grosor={bar_end-bar_start}px")
                                break

                        if first_bar_idx is not None:
                            bar_start, bar_end = black_bars[first_bar_idx]

                            # Buscar la siguiente barra negra para usar como límite
                            next_bar_start = None
                            if first_bar_idx + 1 < len(black_bars):
                                next_bar_start, _ = black_bars[first_bar_idx + 1]
                                print(f"DEBUG: Siguiente barra negra encontrada en y={next_bar_start}")

                            # INCLUIR la barra negra en el recorte + expandir 30px arriba para sub-headers
                            y1 = max(0, bar_start - 30)

                            # Si hay siguiente barra: cortar hasta ahí, sino 300px máximo
                            if next_bar_start:
                                y2 = min(img_height, next_bar_start)
                                print(f"DEBUG: Cortando hasta siguiente barra negra en y={next_bar_start}")
                            else:
                                y2 = min(img_height, bar_end + 300)
                                print(f"DEBUG: No hay siguiente barra, usando 300px después del final")

                            ocr_boxes.append((0, y1, img_width, y2 - y1))
                            print(f"DEBUG: Tabla de barra negra creada (expandida 30px arriba): x=0, y={y1}, w={img_width}, h={y2-y1}")
                        else:
                            print(f"DEBUG: No se encontró ninguna barra negra gruesa (>5px) entre las {len(black_bars)} detectadas")
                            # Imprimir todas las barras para debug
                            for idx, (bs, be) in enumerate(black_bars):
                                print(f"  Barra {idx}: y={bs}-{be}, grosor={be-bs}px")

            # Tabla 1: Buscar "Receptor" o indicadores de datos personales
            # Buscar: "receptor", "rfc", "curp", "gobierno", "chihuahua", nombre de persona
            receptor_keywords = ["receptor", "rfc", "curp", "gobierno", "chihuahua", "nss"]
            receptor_line = None

            for line in all_text_lines:
                text_lower = line["text"].lower()
                for keyword in receptor_keywords:
                    if keyword in text_lower:
                        receptor_line = line
                        print(f"DEBUG: Encontrado '{keyword}' en '{line['text']}' en y={line['y_center']:.0f}")
                        break
                if receptor_line:
                    break

            if receptor_line:
                y_start = int(receptor_line["y_center"])
                # EXACTAMENTE 150px hacia abajo desde la keyword, ancho completo
                y1 = max(0, y_start)
                y2 = min(img_height, y_start + 150)
                ocr_boxes.insert(0, (0, y1, img_width, y2 - y1))  # x=0, ancho completo
                print(f"DEBUG: Tabla 1 (Receptor) creada: x=0, y={y1}, w={img_width}, h={y2-y1}")
    except Exception as e:
        print(f"DEBUG: Error en búsqueda de keywords: {e}")

    # ========== PASO 3: Retornar SOLO las 2 tablas detectadas por keywords OCR ==========
    # Ignorar Hough Lines - solo usar detecciones basadas en keywords

    if not ocr_boxes:
        print("DEBUG: No se detectaron tablas con keywords OCR, usando fallback")
        # Fallback: regiones fijas basadas en layout típico de nómina
        # Tabla 1: Receptor (primeros 15%-25% de altura)
        y1_start = int(img_height * 0.08)
        h1 = int(img_height * 0.18)
        ocr_boxes.append((10, y1_start, img_width - 20, h1))

        # Tabla 2: Percepciones/Deducciones (25%-60% de altura)
        y2_start = int(img_height * 0.28)
        h2 = int(img_height * 0.40)
        ocr_boxes.append((10, y2_start, img_width - 20, h2))

    print(f"DEBUG: Retornando {len(ocr_boxes)} tablas detectadas por keywords (ignorando {len(hough_boxes)} de Hough)")

    # Ordenar verticalmente
    ocr_boxes.sort(key=lambda bbox: bbox[1])

    # Retornar solo las tablas detectadas por keywords (máximo 2)
    return ocr_boxes[:2]


def detect_tables_by_contours(image: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """
    Wrapper que llama al algoritmo híbrido Hough + OCR.
    """
    return detect_tables_by_hough_and_ocr(image)


def extract_table_data(image: np.ndarray, bbox: Tuple[int, int, int, int]) -> Dict:
    """
    Extrae datos de una tabla usando OCR.

    Args:
        image: Imagen numpy array completa
        bbox: Bounding box (x, y, w, h) de la tabla

    Returns:
        Dict con datos de la tabla: {rows: [[cells]], confidence: float}
    """
    x, y, w, h = bbox

    # Recortar región de la tabla con margen
    margin = 5
    y1 = max(0, y - margin)
    y2 = min(image.shape[0], y + h + margin)
    x1 = max(0, x - margin)
    x2 = min(image.shape[1], x + w + margin)

    table_roi = image[y1:y2, x1:x2]

    # Obtener motor OCR
    paddle_ocr = get_paddle_ocr()

    if paddle_ocr is None:
        # Fallback a Tesseract
        text, conf, method = extract_text_paddle(table_roi, use_paddle=False)
        return {
            "bbox": bbox,
            "text": text,
            "confidence": conf,
            "method": method,
            "rows": []
        }

    # Usar PaddleOCR
    try:
        result = paddle_ocr.ocr(table_roi, cls=True)

        if not result or not result[0]:
            return {
                "bbox": bbox,
                "text": "",
                "confidence": 0.0,
                "method": "PaddleOCR",
                "rows": []
            }

        # Extraer texto y confianza
        lines = []
        confidences = []

        for line in result[0]:
            text = line[1][0]
            conf = line[1][1] * 100
            bbox_coords = line[0]

            # Obtener coordenada Y del centro para agrupar por filas
            y_center = (bbox_coords[0][1] + bbox_coords[2][1]) / 2

            lines.append({
                "text": text,
                "confidence": conf,
                "y_center": y_center,
                "x_left": bbox_coords[0][0]
            })
            confidences.append(conf)

        # Agrupar por filas (similar altura Y)
        rows = []
        if lines:
            # Ordenar por Y
            lines.sort(key=lambda l: l["y_center"])

            current_row = [lines[0]]
            row_threshold = 15  # Pixels de tolerancia para misma fila

            for line in lines[1:]:
                if abs(line["y_center"] - current_row[0]["y_center"]) < row_threshold:
                    current_row.append(line)
                else:
                    # Nueva fila: ordenar por X y agregar
                    current_row.sort(key=lambda l: l["x_left"])
                    rows.append([cell["text"] for cell in current_row])
                    current_row = [line]

            # Agregar última fila
            if current_row:
                current_row.sort(key=lambda l: l["x_left"])
                rows.append([cell["text"] for cell in current_row])

        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        full_text = '\n'.join([' | '.join(row) for row in rows])

        return {
            "bbox": bbox,
            "text": full_text,
            "confidence": avg_conf,
            "method": "PaddleOCR",
            "rows": rows
        }

    except Exception as e:
        print(f"Error en extract_table_data: {e}")
        return {
            "bbox": bbox,
            "text": "",
            "confidence": 0.0,
            "method": "Error",
            "rows": [],
            "error": str(e)
        }


# ============================================================================
# ENDPOINT: detect-cuu-payment
# ============================================================================

@app.post("/detect-cuu-payment")
async def detect_cuu_payment(file: UploadFile = File(...), format: str = "png"):
    """
    Detecta y extrae datos de tablas en recibos de pago de CUU.

    Query params:
    - format=png (default): Retorna imagen PNG como attachment descargable
    - format=json: Retorna JSON con metadata, texto OCR corregido e imágenes en base64

    Proceso:
    1. Recorta 60% superior de la imagen
    2. Detecta tablas por keywords OCR
    3. Mejora cabeceros con texto renderizado
    4. Extrae texto OCR y aplica correcciones
    5. Retorna según formato solicitado

    Returns:
        PNG attachment o JSON con metadata + base64
    """
    try:
        # Leer archivo
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen")

        # 1. Analizar calidad y mejorar imagen completa si es necesario
        quality = analyze_image_quality(image)
        if quality['needs_enhancement']:
            print(f"DEBUG: Aplicando mejora de calidad a imagen completa")
            image = enhance_low_quality_image(image)

        # 2. Recortar 60% superior
        cropped = crop_top_60_percent(image)

        # 2. Analizar calidad de bordes
        edge_quality = analyze_edge_quality(cropped)

        # 3. NO aplicar zoom para evitar ruido - usar imagen cropped directamente
        # El algoritmo híbrido funciona mejor sin zoom
        zoomed = cropped
        zoom_factor = 1.0

        # 4. Detectar tablas
        tables_bboxes = detect_tables_by_contours(zoomed)

        if not tables_bboxes:
            raise HTTPException(status_code=404, detail="No se detectaron tablas en la imagen")

        # 5. Extraer y mejorar imágenes de cada tabla + validación
        table_images = []
        table_metadata = []

        for idx, bbox in enumerate(tables_bboxes):
            x, y, w, h = bbox

            # Recortar tabla SIN margen (bbox exacto)
            y1 = max(0, y)
            y2 = min(zoomed.shape[0], y + h)
            x1 = max(0, x)
            x2 = min(zoomed.shape[1], x + w)

            table_img = zoomed[y1:y2, x1:x2]

            # Validar tabla 2 (Percepciones/Deducciones) - idx=1
            is_valid = True
            validation_info = None

            if idx == 1:  # Tabla 2 - Percepciones/Deducciones
                # Aplicar detección y mejora de cabeceros con texto renderizado
                print("DEBUG: Aplicando mejora de cabeceros para Tabla 2...")
                table_img = detect_and_enhance_headers(table_img, header_region_height=60)

                # Validar después de mejora
                header_region_height = min(40, table_img.shape[0])
                header_region = table_img[0:header_region_height, :]
                validation_info = validate_table_headers(header_region)
                is_valid = validation_info["is_valid"]

            # Metadata
            table_name = "Receptor" if idx == 0 else "Percepciones/Deducciones"
            metadata = {
                "id": idx,
                "name": table_name,
                "is_valid": is_valid
            }

            if validation_info:
                metadata["headers_found"] = validation_info.get("headers_found", [])
                metadata["missing_headers"] = validation_info.get("missing_headers", [])

            table_metadata.append(metadata)
            print(f"DEBUG: Tabla {idx} ({table_name}): válida={is_valid}")

            # Mejorar la imagen preservando grises para cabeceros
            # Convertir a grayscale
            if len(table_img.shape) == 3:
                gray_table = cv2.cvtColor(table_img, cv2.COLOR_BGR2GRAY)
            else:
                gray_table = table_img.copy()

            # Estrategia: NO binarizar, solo mejorar contraste y nitidez
            # 1. Denoising muy suave para no perder detalle
            denoised = cv2.fastNlMeansDenoising(gray_table, None, h=5, templateWindowSize=7, searchWindowSize=21)

            # 2. CLAHE suave para mejorar contraste sin perder grises
            clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
            enhanced = clahe.apply(denoised)

            # 3. Sharpening moderado para mejorar legibilidad de texto
            kernel_sharpen = np.array([[0, -1, 0],
                                       [-1, 5, -1],
                                       [0, -1, 0]])
            sharpened = cv2.filter2D(enhanced, -1, kernel_sharpen)

            # 4. Ajuste de brillo/contraste para realzar texto
            # Aumentar contraste multiplicando
            alpha = 1.2  # Contraste (1.0-3.0)
            beta = 10    # Brillo (0-100)
            adjusted = cv2.convertScaleAbs(sharpened, alpha=alpha, beta=beta)

            # 5. Aplicar unsharp mask para mejorar bordes de texto
            gaussian = cv2.GaussianBlur(adjusted, (0, 0), 2.0)
            unsharp = cv2.addWeighted(adjusted, 1.5, gaussian, -0.5, 0)

            # Mantener en escala de grises (NO binarizar)
            # Agregar borde blanco de separación
            bordered = cv2.copyMakeBorder(
                unsharp, 20, 20, 20, 20,
                cv2.BORDER_CONSTANT,
                value=255
            )

            # Ejecutar OCR en la tabla mejorada para extraer texto
            ocr_text_raw = ""
            ocr_text_corrected = ""

            try:
                ocr_text_raw = pytesseract.image_to_string(table_img, config=r'--oem 3 --psm 6 -l spa')
                ocr_text_corrected = correct_ocr_text(ocr_text_raw)
                print(f"DEBUG: OCR extraído de tabla {idx}, {len(ocr_text_raw)} caracteres")
            except Exception as ocr_error:
                print(f"DEBUG: Error en OCR de tabla {idx}: {ocr_error}")

            # Actualizar metadata con texto OCR
            metadata["ocr_text_raw"] = ocr_text_raw
            metadata["ocr_text_corrected"] = ocr_text_corrected
            table_metadata[idx] = metadata

            table_images.append(bordered)

        # 6. Combinar todas las tablas verticalmente
        # Encontrar el ancho máximo
        max_width = max(img.shape[1] for img in table_images)

        # Redimensionar todas las imágenes al mismo ancho
        resized_tables = []
        for img in table_images:
            if img.shape[1] < max_width:
                # Agregar padding blanco a la derecha
                padding = max_width - img.shape[1]
                padded = cv2.copyMakeBorder(
                    img, 0, 0, 0, padding,
                    cv2.BORDER_CONSTANT,
                    value=255
                )
                resized_tables.append(padded)
            else:
                resized_tables.append(img)

        # Combinar verticalmente
        combined_image = np.vstack(resized_tables)

        # 7. Retornar según formato solicitado
        if format.lower() == "json":
            # Convertir imagen combinada a base64
            success, buffer_combined = cv2.imencode('.png', combined_image)
            if not success:
                raise HTTPException(status_code=500, detail="Error al codificar imagen combinada")

            combined_base64 = base64.b64encode(buffer_combined.tobytes()).decode('utf-8')

            # Convertir cada tabla individual a base64
            for idx, (img, meta) in enumerate(zip(table_images, table_metadata)):
                success, buffer_table = cv2.imencode('.png', img)
                if success:
                    meta["image_base64"] = base64.b64encode(buffer_table.tobytes()).decode('utf-8')
                    # Añadir bbox de la tabla
                    if idx < len(tables_bboxes):
                        x, y, w, h = tables_bboxes[idx]
                        meta["bbox"] = {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}

            # Respuesta JSON
            return JSONResponse(content={
                "filename": file.filename,
                "format": "json",
                "tables_detected": len(tables_bboxes),
                "metrics": {
                    "edge_quality": round(edge_quality, 2),
                    "zoom_factor": zoom_factor
                },
                "tables": table_metadata,
                "combined_image_base64": combined_base64
            })

        else:
            # Formato PNG (default) - retornar como attachment
            success, buffer = cv2.imencode('.png', combined_image)
            if not success:
                raise HTTPException(status_code=500, detail="Error al codificar imagen")

            io_buf = BytesIO(buffer.tobytes())

            # Nombre de archivo basado en el original
            base_name = file.filename.rsplit('.', 1)[0] if file.filename else "tables"
            download_name = f"{base_name}_tables.png"

            return StreamingResponse(
                io_buf,
                media_type="image/png",
                headers={
                    "Content-Disposition": f'attachment; filename="{download_name}"',
                    "X-Tables-Detected": str(len(tables_bboxes)),
                    "X-Edge-Quality": str(round(edge_quality, 2)),
                    "X-Zoom-Factor": str(zoom_factor)
                }
            )

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/improve-salud-cuu-payment")
async def improve_salud_cuu_payment(file: UploadFile = File(...), format: str = "png"):
    """
    Mejora y extrae datos de recibos de pago de salud de CUU usando imagen de referencia.

    Query params:
    - format=png (default): Retorna imagen PNG como attachment descargable
    - format=json: Retorna JSON con metadata, texto OCR corregido e imágenes en base64

    Proceso:
    1. Carga imagen de referencia de alta calidad
    2. Verifica calidad de imagen de entrada
    3. Adapta imagen a características de referencia
    4. Recorta 60% superior
    5. Detecta tablas por keywords OCR
    6. Mejora cabeceros con texto renderizado en azul
    7. Extrae texto OCR y aplica correcciones
    8. Retorna según formato solicitado

    Returns:
        PNG attachment o JSON con metadata + base64
    """
    try:
        # 1. Cargar imagen de referencia
        reference_image = load_reference_image()
        if reference_image is None:
            print("⚠ No se encontró imagen de referencia, continuando sin adaptación")

        # Leer archivo
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen")

        # 2. Analizar calidad de entrada
        quality = analyze_image_quality(image)
        print(f"DEBUG: Calidad imagen entrada - contraste={quality['contrast']:.1f}, brillo={quality['brightness']:.1f}")

        # 3. Adaptar a imagen de referencia si está disponible
        if reference_image is not None:
            print(f"DEBUG: Adaptando imagen a características de referencia...")
            image = adapt_image_to_reference(image, reference_image)
        elif quality['needs_enhancement']:
            print(f"DEBUG: Aplicando mejora de calidad estándar")
            image = enhance_low_quality_image(image)

        # 4. Recortar 60% superior
        cropped = crop_top_60_percent(image)

        # 5. Corregir inclinación (skew) si existe
        print("DEBUG: Corrigiendo inclinación de la imagen...")
        cropped = detect_and_correct_skew(cropped)

        # 6. Analizar calidad de bordes
        edge_quality = analyze_edge_quality(cropped)

        # 7. Usar imagen cropped directamente
        zoomed = cropped
        zoom_factor = 1.0

        # 8. Detectar tablas usando keywords de salud
        tables_bboxes = detect_salud_tables_by_keywords(zoomed)

        if not tables_bboxes:
            raise HTTPException(status_code=404, detail="No se detectaron tablas en la imagen")

        # 8. Extraer y mejorar imágenes de cada tabla
        table_images = []
        table_metadata = []

        for idx, bbox in enumerate(tables_bboxes):
            x, y, w, h = bbox

            # Recortar tabla
            y1 = max(0, y)
            y2 = min(zoomed.shape[0], y + h)
            x1 = max(0, x)
            x2 = min(zoomed.shape[1], x + w)

            table_img = zoomed[y1:y2, x1:x2]

            # Corregir inclinación de la tabla individual
            print(f"DEBUG: Corrigiendo inclinación de tabla {idx}...")
            table_img = detect_and_correct_skew(table_img)

            # Aplicar zoom a tabla 1 para mejor legibilidad
            if idx == 0:  # Tabla 1 - Folio fiscal, etc.
                print("DEBUG: Aplicando zoom 2x a tabla 1 para mejorar legibilidad...")
                zoom_factor_t1 = 2.0
                table_img = cv2.resize(table_img, None, fx=zoom_factor_t1, fy=zoom_factor_t1,
                                     interpolation=cv2.INTER_CUBIC)

                # Aplicar sharpening ligero después del zoom
                kernel_sharpen = np.array([[-1, -1, -1],
                                          [-1,  9, -1],
                                          [-1, -1, -1]])
                table_img = cv2.filter2D(table_img, -1, kernel_sharpen)
                print(f"DEBUG: Tabla 1 escalada a {table_img.shape[1]}x{table_img.shape[0]}")

            # Aplicar zoom a tabla 2 también
            if idx == 1:  # Tabla 2 - Percepciones/Deducciones
                print("DEBUG: Aplicando zoom 1.5x a tabla 2 para mejorar legibilidad...")
                zoom_factor_t2 = 1.5
                table_img = cv2.resize(table_img, None, fx=zoom_factor_t2, fy=zoom_factor_t2,
                                     interpolation=cv2.INTER_CUBIC)

                # Aplicar sharpening ligero después del zoom
                kernel_sharpen = np.array([[-1, -1, -1],
                                          [-1,  9, -1],
                                          [-1, -1, -1]])
                table_img = cv2.filter2D(table_img, -1, kernel_sharpen)
                print(f"DEBUG: Tabla 2 escalada a {table_img.shape[1]}x{table_img.shape[0]}")

            # Validar y mejorar tabla 2 con headers en azul
            is_valid = True
            validation_info = None

            if idx == 1:  # Tabla 2 - Percepciones/Deducciones
                print("DEBUG: Aplicando mejora de cabeceros en azul para Tabla 2...")
                # Usar detect_and_enhance_headers_colored con color azul (BGR)
                table_img = detect_and_enhance_headers_colored(table_img, header_region_height=60, header_color=(255, 0, 0))

                # Validar después de mejora
                header_region_height = min(40, table_img.shape[0])
                header_region = table_img[0:header_region_height, :]
                validation_info = validate_table_headers(header_region)
                is_valid = validation_info["is_valid"]

            # Metadata
            table_name = "Receptor" if idx == 0 else "Percepciones/Deducciones"
            metadata = {
                "id": idx,
                "name": table_name,
                "is_valid": is_valid
            }

            if validation_info:
                metadata["headers_found"] = validation_info.get("headers_found", [])
                metadata["missing_headers"] = validation_info.get("missing_headers", [])

            table_metadata.append(metadata)
            print(f"DEBUG: Tabla {idx} ({table_name}): válida={is_valid}")

            # Mejorar la imagen preservando colores de headers
            # Convertir a grayscale solo si no tiene color (los headers azules deben mantenerse)
            if len(table_img.shape) == 3:
                # Mantener en color si tiene headers coloreados
                gray_table = cv2.cvtColor(table_img, cv2.COLOR_BGR2GRAY)
            else:
                gray_table = table_img.copy()

            # Estrategia: mejorar contraste y nitidez
            # 1. Denoising
            denoised = cv2.fastNlMeansDenoising(gray_table, None, h=5, templateWindowSize=7, searchWindowSize=21)

            # 2. CLAHE
            clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
            enhanced = clahe.apply(denoised)

            # 3. Sharpening
            kernel_sharpen = np.array([[0, -1, 0],
                                       [-1, 5, -1],
                                       [0, -1, 0]])
            sharpened = cv2.filter2D(enhanced, -1, kernel_sharpen)

            # 4. Ajuste de brillo/contraste
            alpha = 1.2
            beta = 10
            adjusted = cv2.convertScaleAbs(sharpened, alpha=alpha, beta=beta)

            # 5. Unsharp mask
            gaussian = cv2.GaussianBlur(adjusted, (0, 0), 2.0)
            unsharp = cv2.addWeighted(adjusted, 1.5, gaussian, -0.5, 0)

            # Agregar borde blanco
            bordered = cv2.copyMakeBorder(
                unsharp, 20, 20, 20, 20,
                cv2.BORDER_CONSTANT,
                value=255
            )

            # Ejecutar OCR
            ocr_text_raw = ""
            ocr_text_corrected = ""

            try:
                ocr_text_raw = pytesseract.image_to_string(table_img, config=r'--oem 3 --psm 6 -l spa')
                ocr_text_corrected = correct_ocr_text(ocr_text_raw)
                print(f"DEBUG: OCR extraído de tabla {idx}, {len(ocr_text_raw)} caracteres")
            except Exception as ocr_error:
                print(f"DEBUG: Error en OCR de tabla {idx}: {ocr_error}")

            # Actualizar metadata
            metadata["ocr_text_raw"] = ocr_text_raw
            metadata["ocr_text_corrected"] = ocr_text_corrected
            table_metadata[idx] = metadata

            table_images.append(bordered)

        # 9. Combinar tablas verticalmente
        max_width = max(img.shape[1] for img in table_images)

        resized_tables = []
        for img in table_images:
            if img.shape[1] < max_width:
                padding = max_width - img.shape[1]
                padded = cv2.copyMakeBorder(
                    img, 0, 0, 0, padding,
                    cv2.BORDER_CONSTANT,
                    value=255
                )
                resized_tables.append(padded)
            else:
                resized_tables.append(img)

        combined_image = np.vstack(resized_tables)

        # 10. Retornar según formato
        if format.lower() == "json":
            # Convertir a base64
            success, buffer_combined = cv2.imencode('.png', combined_image)
            if not success:
                raise HTTPException(status_code=500, detail="Error al codificar imagen combinada")

            combined_base64 = base64.b64encode(buffer_combined.tobytes()).decode('utf-8')

            # Convertir cada tabla individual
            for idx, (img, meta) in enumerate(zip(table_images, table_metadata)):
                success, buffer_table = cv2.imencode('.png', img)
                if success:
                    meta["image_base64"] = base64.b64encode(buffer_table.tobytes()).decode('utf-8')
                    if idx < len(tables_bboxes):
                        x, y, w, h = tables_bboxes[idx]
                        meta["bbox"] = {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}

            # Respuesta JSON
            return JSONResponse(content={
                "filename": file.filename,
                "format": "json",
                "tables_detected": len(tables_bboxes),
                "reference_used": reference_image is not None,
                "metrics": {
                    "edge_quality": round(edge_quality, 2),
                    "zoom_factor": zoom_factor,
                    "input_quality": {
                        "contrast": round(quality['contrast'], 2),
                        "brightness": round(quality['brightness'], 2),
                        "needs_enhancement": quality['needs_enhancement']
                    }
                },
                "tables": table_metadata,
                "combined_image_base64": combined_base64
            })

        else:
            # Formato PNG (default)
            success, buffer = cv2.imencode('.png', combined_image)
            if not success:
                raise HTTPException(status_code=500, detail="Error al codificar imagen")

            io_buf = BytesIO(buffer.tobytes())

            base_name = file.filename.rsplit('.', 1)[0] if file.filename else "tables"
            download_name = f"{base_name}_salud_improved.png"

            return StreamingResponse(
                io_buf,
                media_type="image/png",
                headers={
                    "Content-Disposition": f'attachment; filename="{download_name}"',
                    "X-Tables-Detected": str(len(tables_bboxes)),
                    "X-Edge-Quality": str(round(edge_quality, 2)),
                    "X-Reference-Used": str(reference_image is not None)
                }
            )

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
