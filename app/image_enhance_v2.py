"""
Técnicas avanzadas de mejora de imágenes para OCR.
Basado en técnicas probadas del proyecto image-ocr-api.
"""
import cv2
import numpy as np
from typing import Dict, Tuple, Optional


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


def enhance_for_ocr_advanced(image: np.ndarray, upscale_factor: int = 2) -> np.ndarray:
    """
    Mejora imagen para OCR usando técnicas avanzadas probadas:
    1. Upscaling (2x-3x) ANTES de procesamiento
    2. Denoising
    3. CLAHE para contraste
    4. Sharpening
    5. Ajuste de brillo/contraste
    6. Binarización adaptativa
    7. Morphological closing
    
    Args:
        image: Imagen original
        upscale_factor: Factor de escalado (2 o 3 recomendado)
    
    Returns:
        Imagen mejorada para OCR
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    img_height, img_width = gray.shape
    print(f"DEBUG: Imagen original: {img_width}x{img_height}")

    # 1. Upscaling para mejorar resolución ANTES de procesamiento
    # Esto es distinto al zoom directo - aquí upscaling + binarización funciona mejor
    if img_width < 1200:
        upscale_factor = max(2, int(1200 / img_width) + 1)
    
    gray_upscaled = cv2.resize(gray, None, fx=upscale_factor, fy=upscale_factor,
                               interpolation=cv2.INTER_CUBIC)
    print(f"DEBUG: Upscaling {upscale_factor}x -> {gray_upscaled.shape[1]}x{gray_upscaled.shape[0]}")

    # 2. Denoising agresivo
    denoised = cv2.fastNlMeansDenoising(gray_upscaled, None, h=10,
                                        templateWindowSize=7, searchWindowSize=21)

    # 3. CLAHE para mejorar contraste local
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

    # 6. Binarización adaptativa Otsu (o Sauvola si está disponible)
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

    print(f"DEBUG: Imagen mejorada final: {binary.shape[1]}x{binary.shape[0]}")
    
    return binary


def invert_image_for_ocr(image: np.ndarray) -> np.ndarray:
    """
    Invierte los colores de la imagen (técnica clave para OCR).
    Texto oscuro sobre fondo claro -> texto claro sobre fondo oscuro
    
    Esta técnica mejora significativamente la detección de texto en ciertos casos.
    
    Args:
        image: Imagen en escala de grises
    
    Returns:
        Imagen invertida
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    inverted = 255 - gray
    print("DEBUG: Imagen invertida para OCR")
    return inverted


def enhance_with_quality_analysis(image: np.ndarray) -> np.ndarray:
    """
    Analiza la calidad de la imagen y aplica mejoras adaptativas.
    
    Args:
        image: Imagen original
    
    Returns:
        Imagen mejorada basándose en análisis de calidad
    """
    quality = analyze_image_quality(image)
    
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        is_color = True
    else:
        gray = image.copy()
        is_color = False
    
    enhanced = gray.copy()
    
    # Si necesita mejora, aplicar CLAHE
    if quality['needs_enhancement']:
        print("DEBUG: Aplicando mejora basada en calidad")
        
        # Ajustar CLAHE según contraste
        clip_limit = 3.0
        if quality['contrast'] < 30:
            clip_limit = 4.0  # Más agresivo para bajo contraste
        elif quality['contrast'] > 70:
            clip_limit = 2.0  # Más suave para alto contraste
        
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        enhanced = clahe.apply(enhanced)
        
        # Ajustar brillo si es muy claro o muy oscuro
        brightness = quality['brightness']
        if brightness > 200:  # Imagen muy clara
            enhanced = cv2.convertScaleAbs(enhanced, alpha=1.2, beta=-30)
            print("DEBUG: Ajustando imagen muy clara")
        elif brightness < 50:  # Imagen muy oscura
            enhanced = cv2.convertScaleAbs(enhanced, alpha=1.3, beta=20)
            print("DEBUG: Ajustando imagen muy oscura")
    
    # Convertir de vuelta a color si era color
    if is_color:
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    
    return enhanced


def process_image_complete_pipeline(image: np.ndarray, 
                                    apply_skew_correction: bool = True,
                                    upscale_factor: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pipeline completo de procesamiento de imagen para OCR:
    1. Análisis de calidad
    2. Corrección de skew (opcional)
    3. Mejora adaptativa
    4. Upscaling + procesamiento avanzado
    
    Args:
        image: Imagen original
        apply_skew_correction: Si se debe corregir la inclinación
        upscale_factor: Factor de upscaling (2 o 3)
    
    Returns:
        Tuple (imagen_mejorada, imagen_invertida_para_ocr)
    """
    print("=" * 60)
    print("PIPELINE COMPLETO DE MEJORA DE IMAGEN")
    print("=" * 60)
    
    # 1. Análisis inicial
    quality = analyze_image_quality(image)
    
    # 2. Corrección de skew si está habilitado
    if apply_skew_correction:
        print("\n--- Paso 1: Corrección de inclinación ---")
        image = detect_and_correct_skew(image)
    
    # 3. Mejora adaptativa basada en calidad
    print("\n--- Paso 2: Mejora adaptativa ---")
    image = enhance_with_quality_analysis(image)
    
    # 4. Procesamiento avanzado con upscaling
    print("\n--- Paso 3: Upscaling + procesamiento avanzado ---")
    enhanced = enhance_for_ocr_advanced(image, upscale_factor=upscale_factor)
    
    # 5. Generar versión invertida (técnica clave)
    print("\n--- Paso 4: Inversión de imagen ---")
    inverted = invert_image_for_ocr(enhanced)
    
    print("=" * 60)
    print("PIPELINE COMPLETADO")
    print("=" * 60)
    
    return enhanced, inverted
