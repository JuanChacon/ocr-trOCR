import os
import numpy as np
from typing import Optional, Dict, List, Any, Tuple

# Configurar variables de entorno
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['FLAGS_allocator_strategy'] = 'naive_best_fit'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

# Instancias globales de OCR
_paddle_en_instance = None
_paddle_es_instance = None
_paddle_multilang_instance = None
_easyocr_instance = None

def get_paddle_ocr_english():
    """Inicialización lazy de PaddleOCR en inglés"""
    global _paddle_en_instance
    if _paddle_en_instance is None:
        try:
            from paddleocr import PaddleOCR
            print("🔄 Inicializando PaddleOCR (Inglés)...")
            _paddle_en_instance = PaddleOCR(
                use_angle_cls=True,  # Activar corrección de ángulo
                lang='en',
                use_gpu=False,
                show_log=False,
                det=True,
                rec=True,
                cls=True,
                use_dilation=True,  # Mejora detección de texto pequeño
                det_db_thresh=0.3,  # Umbral más sensible
                det_db_box_thresh=0.5
            )
            print("✅ PaddleOCR (Inglés) inicializado")
        except Exception as e:
            print(f"❌ Error PaddleOCR inglés: {e}")
            _paddle_en_instance = None
    return _paddle_en_instance

def get_paddle_ocr_spanish():
    """Inicialización lazy de PaddleOCR en español"""
    global _paddle_es_instance
    if _paddle_es_instance is None:
        try:
            from paddleocr import PaddleOCR
            print("🔄 Inicializando PaddleOCR (Español)...")
            _paddle_es_instance = PaddleOCR(
                use_angle_cls=True,
                lang='es',  # Español específico
                use_gpu=False,
                show_log=False,
                det=True,
                rec=True,
                cls=True,
                use_dilation=True,
                det_db_thresh=0.3,
                det_db_box_thresh=0.5
            )
            print("✅ PaddleOCR (Español) inicializado")
        except Exception as e:
            print(f"❌ Error PaddleOCR español: {e}")
            _paddle_es_instance = None
    return _paddle_es_instance

def get_paddle_ocr_multilang():
    """Inicialización lazy de PaddleOCR multiidioma"""
    global _paddle_multilang_instance
    if _paddle_multilang_instance is None:
        try:
            from paddleocr import PaddleOCR
            print("🔄 Inicializando PaddleOCR (Multiidioma)...")
            _paddle_multilang_instance = PaddleOCR(
                use_angle_cls=True,
                lang='latin',  # Modelo multiidioma latino
                use_gpu=False,
                show_log=False,
                det=True,
                rec=True,
                cls=True,
                use_dilation=True,
                det_db_thresh=0.2,  # Más sensible para multiidioma
                det_db_box_thresh=0.4
            )
            print("✅ PaddleOCR (Multiidioma) inicializado")
        except Exception as e:
            print(f"❌ Error PaddleOCR multiidioma: {e}")
            _paddle_multilang_instance = None
    return _paddle_multilang_instance

def get_easyocr():
    """Inicialización lazy de EasyOCR"""
    global _easyocr_instance
    if _easyocr_instance is None:
        try:
            import easyocr
            print("🔄 Inicializando EasyOCR...")
            _easyocr_instance = easyocr.Reader(
                ['en', 'es'],  # Inglés y español
                gpu=False,
                verbose=False,
                download_enabled=True
            )
            print("✅ EasyOCR inicializado")
        except Exception as e:
            print(f"❌ Error EasyOCR: {e}")
            _easyocr_instance = None
    return _easyocr_instance

def extract_text_paddle_multi(image_path: str, config: dict = None) -> Dict[str, Any]:
    """Extracción usando múltiples modelos PaddleOCR"""
    results = []
    
    # Lista de modelos a probar en orden de preferencia
    models_to_try = [
        # ("Inglés", get_paddle_ocr_english),
        ("Español", get_paddle_ocr_spanish),
        ("Multiidioma", get_paddle_ocr_multilang)
    ]
    
    for model_name, get_model_func in models_to_try:
        try:
            ocr_instance = get_model_func()
            if ocr_instance is None:
                continue
                
            print(f"🔄 Probando PaddleOCR ({model_name})...")
            result = ocr_instance.ocr(image_path, cls=True)
            
            if result and result[0]:
                texts = []
                confidences = []
                
                for line in result[0]:
                    if len(line) >= 2 and line[1]:
                        text, confidence = line[1]
                        if confidence > 0.3:  # Filtrar baja confianza
                            texts.append(text.strip())
                            confidences.append(confidence)
                
                if texts:
                    full_text = ' '.join(texts)
                    avg_confidence = sum(confidences) / len(confidences) if confidences else 0
                    
                    results.append({
                        'model': f'PaddleOCR-{model_name}',
                        'text': full_text,
                        'confidence': avg_confidence,
                        'lines_count': len(texts)
                    })
                    print(f"✅ PaddleOCR ({model_name}): {len(texts)} líneas detectadas")
                
        except Exception as e:
            print(f"⚠️ Error con PaddleOCR ({model_name}): {e}")
            continue
    
    return results

def extract_text_easyocr(image_path: str) -> Optional[Dict[str, Any]]:
    """Extracción usando EasyOCR"""
    try:
        easyocr_instance = get_easyocr()
        if easyocr_instance is None:
            return None
            
        print("🔄 Ejecutando EasyOCR...")
        results = easyocr_instance.readtext(
            image_path,
            detail=1,  # Incluir coordenadas y confianza
            paragraph=True,  # Agrupar texto en párrafos
            width_ths=0.7,  # Umbral para agrupar texto
            height_ths=0.7
        )
        
        if results:
            texts = []
            confidences = []
            
            for (bbox, text, confidence) in results:
                if confidence > 0.3:  # Filtrar baja confianza
                    texts.append(text.strip())
                    confidences.append(confidence)
            
            if texts:
                full_text = ' '.join(texts)
                avg_confidence = sum(confidences) / len(confidences) if confidences else 0
                
                print(f"✅ EasyOCR: {len(texts)} elementos detectados")
                return {
                    'model': 'EasyOCR',
                    'text': full_text,
                    'confidence': avg_confidence,
                    'lines_count': len(texts)
                }
        
        return None
        
    except Exception as e:
        print(f"⚠️ Error EasyOCR: {e}")
        return None

def extract_text_hybrid(image_path: str, config: dict = None) -> Dict[str, Any]:
    """Extracción híbrida usando múltiples modelos y seleccionando el mejor resultado"""
    print("🔄 Iniciando extracción híbrida...")
    
    all_results = []
    
    # 1. Probar múltiples modelos PaddleOCR
    paddle_results = extract_text_paddle_multi(image_path, config)
    all_results.extend(paddle_results)
    
    # 2. Probar EasyOCR
    easyocr_result = extract_text_easyocr(image_path)
    if easyocr_result:
        all_results.append(easyocr_result)
    
    if not all_results:
        return {
            'success': False,
            'text': '',
            'confidence': 0.0,
            'model_used': 'none',
            'error': 'No se pudo extraer texto con ningún modelo'
        }
    
    # Seleccionar el mejor resultado basado en múltiples criterios
    best_result = select_best_result(all_results)
    
    return {
        'success': True,
        'text': best_result['text'],
        'confidence': best_result['confidence'],
        'model_used': best_result['model'],
        'lines_count': best_result['lines_count'],
        'all_results': all_results  # Para debugging
    }

def select_best_result(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Selecciona el mejor resultado basado en múltiples criterios"""
    if not results:
        return {'text': '', 'confidence': 0.0, 'model': 'none', 'lines_count': 0}
    
    # Criterios de puntuación
    for result in results:
        score = 0
        
        # 1. Confianza (peso 40%)
        score += result['confidence'] * 0.4
        
        # 2. Longitud del texto (peso 20%) - más texto generalmente es mejor
        text_length = len(result['text'].strip())
        normalized_length = min(text_length / 100, 1.0)  # Normalizar a máximo 1.0
        score += normalized_length * 0.2
        
        # 3. Número de líneas detectadas (peso 20%)
        lines_score = min(result['lines_count'] / 10, 1.0)  # Normalizar
        score += lines_score * 0.2
        
        # 4. Preferencia por modelo (peso 20%)
        model_preference = {
            'PaddleOCR-Español': 1.0,
            'PaddleOCR-Multiidioma': 0.9,
            'EasyOCR': 0.8,
            'PaddleOCR-Inglés': 0.7
        }
        model_score = model_preference.get(result['model'], 0.5)
        score += model_score * 0.2
        
        result['total_score'] = score
    
    # Ordenar por puntuación total
    results.sort(key=lambda x: x['total_score'], reverse=True)
    best = results[0]
    
    print(f"🏆 Mejor resultado: {best['model']} (score: {best['total_score']:.3f}, conf: {best['confidence']:.3f})")
    
    return best

# Función compatible con la API existente
def extract_text_paddle(image_path: str, config: dict = None) -> Dict[str, Any]:
    """Función principal que usa el sistema híbrido"""
    return extract_text_hybrid(image_path, config)