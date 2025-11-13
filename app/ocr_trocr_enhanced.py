"""
TrOCR Mejorado con detección de líneas
Diseñado para extraer texto de documentos multi-línea
"""
import os
import warnings
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import torch
import cv2
import numpy as np

# Configurar entorno
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
warnings.filterwarnings('ignore', category=UserWarning, module='transformers')

device = "cpu"

# Lazy loading de modelos TrOCR
_processor = None
_model = None

def get_trocr_models():
    """Inicialización lazy de TrOCR"""
    global _processor, _model
    if _processor is None or _model is None:
        try:
            print("🔄 Cargando modelos TrOCR mejorado...")
            _processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
            _model = VisionEncoderDecoderModel.from_pretrained(
                "microsoft/trocr-base-printed",
                torchscript=False
            ).to(device)
            _model.eval()
            print("✅ TrOCR mejorado cargado exitosamente")
        except Exception as e:
            print(f"❌ Error cargando TrOCR: {e}")
            raise
    return _processor, _model


def preprocess_for_trocr(image_path: str, aggressive: bool = False) -> str:
    """
    Preprocesa la imagen con técnicas avanzadas para TrOCR
    - Corrección de inclinación (deskewing)
    - Upscaling 2x para mejor calidad
    - Normalización de iluminación
    - Denoising bilateral (preserva bordes)
    - CLAHE (mejora contraste local)
    - Sharpening (realza texto)
    - Binarización adaptativa Sauvola
    - Morfología para limpieza
    
    Args:
        image_path: Ruta de la imagen original
        aggressive: Si True, aplica técnicas más agresivas (útil para imágenes muy degradadas)
    
    Returns:
        Ruta a imagen preprocesada temporal
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return image_path
        
        # Convertir a escala de grises
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 1️⃣ Corrección de inclinación (deskewing)
        coords = np.column_stack(np.where(gray > 0))
        if len(coords) > 0:
            angle = cv2.minAreaRect(coords)[-1]
            if angle < -45:
                angle = -(90 + angle)
            else:
                angle = -angle
            
            # Solo corregir si la inclinación es significativa
            if abs(angle) > 0.5:
                (h, w) = gray.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                gray = cv2.warpAffine(gray, M, (w, h), 
                                     flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE)
                print(f"✅ Inclinación corregida: {angle:.2f}°")
        
        # 2️⃣ Upscaling 2x para mejor calidad (ANTES de procesamiento)
        h, w = gray.shape
        if w < 2000:  # Solo si la imagen no es ya grande
            gray = cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
            print(f"✅ Upscaling 2x: {w}x{h} → {w*2}x{h*2}")
        
        # 3️⃣ Normalización de iluminación
        # Usar top-hat transform para normalizar fondo
        kernel_size = 15 if aggressive else 9
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        normalized = cv2.add(gray, tophat)
        
        # 4️⃣ Aplicar CLAHE para mejorar contraste local
        clip_limit = 3.0 if aggressive else 2.0
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        enhanced = clahe.apply(normalized)
        
        # 5️⃣ Eliminar ruido con filtro bilateral (preserva bordes mejor que Gaussian)
        denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)
        
        # 6️⃣ Sharpening para realzar texto
        # Usar Unsharp Masking
        gaussian = cv2.GaussianBlur(denoised, (0, 0), 2.0)
        sharpened = cv2.addWeighted(denoised, 1.5, gaussian, -0.5, 0)
        
        # 7️⃣ Binarización adaptativa (Sauvola es mejor para texto que Otsu)
        # Calcular umbral local usando método Sauvola
        window_size = 25 if aggressive else 15
        k = 0.2
        
        # Implementación de Sauvola
        mean = cv2.blur(sharpened.astype(np.float32), (window_size, window_size))
        mean_sq = cv2.blur((sharpened.astype(np.float32))**2, (window_size, window_size))
        variance = mean_sq - mean**2
        stddev = np.sqrt(np.maximum(variance, 0))
        
        threshold = mean * (1 + k * ((stddev / 128.0) - 1))
        binary = ((sharpened > threshold) * 255).astype(np.uint8)
        
        # 8️⃣ Morfología para limpieza
        # Cerrar pequeños huecos en letras
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close)
        
        # Eliminar ruido pequeño
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)
        
        # 9️⃣ Opción agresiva: intentar invertir si el fondo es muy oscuro
        if aggressive:
            # Calcular si la imagen tiene más píxeles oscuros que claros
            mean_val = np.mean(binary)
            if mean_val < 127:  # Mayoría de píxeles son oscuros
                binary = cv2.bitwise_not(binary)
                print("✅ Imagen invertida (fondo oscuro detectado)")

        
        # Guardar imagen preprocesada
        temp_path = image_path.replace('.', '_trocr_preprocessed.')
        cv2.imwrite(temp_path, binary)
        print(f"✅ Preprocesado TrOCR completo: {temp_path}")
        return temp_path
        
    except Exception as e:
        print(f"⚠️ Error preprocesando para TrOCR: {e}")
        return image_path


def detect_text_lines(image_path: str, min_line_height: int = 20) -> list:
    """
    Detecta líneas de texto en una imagen usando proyección horizontal
    
    Args:
        image_path: Ruta a la imagen
        min_line_height: Altura mínima de una línea en píxeles
    
    Returns:
        Lista de tuplas (y_start, y_end) con coordenadas de cada línea
    """
    try:
        # Leer imagen en escala de grises
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"⚠️ No se pudo leer imagen: {image_path}")
            return []
        
        # Aplicar suavizado para reducir ruido
        img = cv2.GaussianBlur(img, (3, 3), 0)
        
        # Binarizar de manera adaptativa (mejor que Otsu)
        binary = cv2.adaptiveThreshold(
            img, 
            255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV,
            15,  # Tamaño de vecindario
            3    # Constante C
        )
        
        # Aplicar morfología para conectar texto roto
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        # Proyección horizontal (suma de píxeles blancos por fila)
        horizontal_projection = np.sum(binary, axis=1)
        
        # Detectar líneas donde hay suficiente texto
        # Usar un umbral dinámico basado en la media
        mean_val = np.mean(horizontal_projection)
        std_val = np.std(horizontal_projection)
        threshold = mean_val + (std_val * 0.5)  # Más robusto que porcentaje fijo
        
        lines = []
        in_line = False
        line_start = 0
        
        for i, value in enumerate(horizontal_projection):
            if value > threshold and not in_line:
                # Inicio de línea
                line_start = i
                in_line = True
            elif value <= threshold and in_line:
                # Fin de línea
                line_end = i
                line_height = line_end - line_start
                
                # Solo agregar si la línea es suficientemente alta
                if line_height >= min_line_height:
                    lines.append((line_start, line_end))
                
                in_line = False
        
        # Si terminamos en una línea, agregarla
        if in_line:
            line_height = len(horizontal_projection) - line_start
            if line_height >= min_line_height:
                lines.append((line_start, len(horizontal_projection)))
        
        print(f"📊 Detectadas {len(lines)} líneas de texto")
        return lines
        
    except Exception as e:
        print(f"⚠️ Error detectando líneas: {e}")
        return []


@torch.inference_mode()
def extract_text_from_line(image_crop: Image.Image, apply_preprocessing: bool = True) -> tuple:
    """
    Extrae texto de una línea individual usando TrOCR
    
    Args:
        image_crop: Imagen PIL con una línea de texto
        apply_preprocessing: Aplicar preprocesamiento adicional
    
    Returns:
        (texto_extraido, confianza)
    """
    try:
        processor, model = get_trocr_models()
        
        # Asegurar que sea RGB
        if image_crop.mode != 'RGB':
            image_crop = image_crop.convert('RGB')
        
        # Preprocesar si es necesario
        if apply_preprocessing:
            # Convertir PIL a numpy
            img_np = np.array(image_crop)
            if len(img_np.shape) == 3:
                gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            else:
                gray = img_np
            
            # CLAHE + denoising
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            denoised = cv2.bilateralFilter(enhanced, 5, 50, 50)
            
            # Binarización adaptativa
            binary = cv2.adaptiveThreshold(
                denoised, 
                255, 
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY,
                11, 
                2
            )
            
            # Convertir de vuelta a PIL RGB
            image_crop = Image.fromarray(binary).convert('RGB')
        
        # TrOCR funciona mejor con imágenes de ~384px de ancho
        # Mantener aspect ratio
        width, height = image_crop.size
        
        # Redimensionar solo si es necesario
        if width > 1024:
            new_height = int(height * (1024 / width))
            image_crop = image_crop.resize((1024, new_height), Image.Resampling.LANCZOS)
        elif width < 100:  # Muy pequeña
            new_height = int(height * (384 / width))
            image_crop = image_crop.resize((384, new_height), Image.Resampling.LANCZOS)
        
        # Procesar con TrOCR
        pixel_values = processor(images=image_crop, return_tensors="pt").pixel_values.to(device)
        
        # Generar texto con mejores parámetros
        generated_ids = model.generate(
            pixel_values, 
            max_length=512,  # Mucho más largo para líneas complejas
            num_beams=5,     # Mejor calidad de generación
            early_stopping=True,
            do_sample=False,
            repetition_penalty=1.5,  # Evitar repeticiones agresivamente
            no_repeat_ngram_size=3   # No repetir 3-gramas
        )
        
        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        # Filtrar basura (repeticiones obvias, símbolos sin sentido)
        text = text.strip()
        
        # Filtrar si es obviamente basura
        if is_garbage_text(text):
            print(f"⚠️ Texto filtrado como basura: '{text[:50]}'")
            return "", 0.0
        
        # TrOCR no da confianza directa, usamos longitud y características como proxy
        confidence = calculate_text_confidence(text)
        
        return text, confidence
        
    except Exception as e:
        print(f"⚠️ Error extrayendo texto de línea: {e}")
        return "", 0.0


def is_garbage_text(text: str) -> bool:
    """Detecta si el texto es basura/ruido"""
    if not text or len(text) < 3:
        return True
    
    # Contar caracteres repetidos
    unique_chars = len(set(text))
    total_chars = len(text)
    
    # Si tiene menos del 20% de caracteres únicos, probablemente es basura
    if unique_chars / total_chars < 0.2:
        return True
    
    # Si es mayormente símbolos no alfanuméricos
    alphanum = sum(c.isalnum() for c in text)
    if alphanum / total_chars < 0.3:
        return True
    
    # Patrones de basura comunes
    garbage_patterns = ['***', '...', '===', '---', '|||', '+++', '###']
    if any(pattern * 2 in text for pattern in garbage_patterns):
        return True
    
    return False


def calculate_text_confidence(text: str) -> float:
    """Calcula confianza basada en características del texto"""
    if not text:
        return 0.0
    
    confidence = 0.5  # Base
    
    # Bonificación por longitud razonable
    if 5 <= len(text) <= 200:
        confidence += 0.2
    
    # Bonificación por ratio de alfanuméricos
    alphanum_ratio = sum(c.isalnum() for c in text) / len(text)
    confidence += alphanum_ratio * 0.2
    
    # Bonificación por espacios (indica palabras)
    if ' ' in text:
        words = text.split()
        if 2 <= len(words) <= 50:
            confidence += 0.1
    
    return min(0.95, confidence)


def extract_text_trocr_enhanced(image_path: str, use_line_detection: bool = True, 
                                aggressive_preprocess: bool = False) -> dict:
    """
    Extrae texto de imagen completa usando TrOCR mejorado
    
    Args:
        image_path: Ruta a la imagen
        use_line_detection: Si True, detecta y procesa líneas individualmente
        aggressive_preprocess: Si True, aplica preprocesamiento más agresivo (para imágenes degradadas)
    
    Returns:
        dict con texto, confianza, metadata
    """
    try:
        # Preprocesar imagen ANTES de detección de líneas
        preprocessed_path = preprocess_for_trocr(image_path, aggressive=aggressive_preprocess)
        
        # Preprocesar imagen ANTES de detección de líneas
        preprocessed_path = preprocess_for_trocr(image_path, aggressive=aggressive_preprocess)
        
        print(f"🔄 Procesando con TrOCR mejorado: {os.path.basename(image_path)}")
        
        if not use_line_detection:
            # Modo simple: procesar imagen completa (comportamiento original mejorado)
            processor, model = get_trocr_models()
            image = Image.open(preprocessed_path).convert("RGB")
            
            # No redimensionar tanto, TrOCR puede manejar más
            if image.size[0] > 2048 or image.size[1] > 2048:
                image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            
            pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
            
            generated_ids = model.generate(
                pixel_values, 
                max_length=512,  # Mucho más largo
                num_beams=4,
                early_stopping=True,
                do_sample=False,
                repetition_penalty=1.2
            )
            
            text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            confidence = 0.9 if text.strip() else 0.0
            
            # Limpiar archivo temporal
            if preprocessed_path != image_path:
                try:
                    os.remove(preprocessed_path)
                except:
                    pass
            
            return {
                "success": bool(text.strip()),
                "text": text,
                "confidence": confidence,
                "lines_processed": 1,
                "mode": "simple"
            }
        
        # Modo avanzado: detectar y procesar líneas
        lines = detect_text_lines(preprocessed_path)
        
        if not lines:
            print("⚠️ No se detectaron líneas, usando modo simple")
            # Limpiar archivo temporal
            if preprocessed_path != image_path:
                try:
                    os.remove(preprocessed_path)
                except:
                    pass
            return extract_text_trocr_enhanced(image_path, use_line_detection=False, 
                                             aggressive_preprocess=aggressive_preprocess)
        
        # Abrir imagen preprocesada
        image = Image.open(preprocessed_path).convert("RGB")
        
        # Procesar cada línea
        all_texts = []
        all_confidences = []
        
        for i, (y_start, y_end) in enumerate(lines):
            # Agregar margen vertical
            margin = 5
            y_start = max(0, y_start - margin)
            y_end = min(image.size[1], y_end + margin)
            
            # Recortar línea
            line_crop = image.crop((0, y_start, image.size[0], y_end))
            
            # Extraer texto de la línea (sin preprocesar de nuevo)
            text, conf = extract_text_from_line(line_crop, apply_preprocessing=False)
            
            if text:
                all_texts.append(text)
                all_confidences.append(conf)
                print(f"  Línea {i+1}/{len(lines)}: '{text[:50]}...' (conf: {conf:.2f})")
        
        # Combinar resultados
        full_text = "\n".join(all_texts)
        avg_confidence = sum(all_confidences) / len(all_confidences) if all_confidences else 0.0
        
        # Limpiar archivo temporal
        if preprocessed_path != image_path:
            try:
                os.remove(preprocessed_path)
            except:
                pass
        
        print(f"✅ TrOCR mejorado: {len(all_texts)} líneas, {len(full_text)} caracteres")
        
        return {
            "success": bool(full_text.strip()),
            "text": full_text,
            "confidence": avg_confidence,
            "lines_processed": len(all_texts),
            "total_lines_detected": len(lines),
            "mode": "line_detection"
        }
        
    except Exception as e:
        print(f"❌ Error en TrOCR mejorado: {e}")
        return {
            "success": False,
            "text": "",
            "confidence": 0.0,
            "error": str(e)
        }


# Alias para compatibilidad con código existente
def extract_text_trocr(image_path: str):
    """Wrapper para mantener compatibilidad"""
    return extract_text_trocr_enhanced(image_path, use_line_detection=True)
