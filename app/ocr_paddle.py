import os
import numpy as np

# Configurar variables de entorno para ser consistente con Dockerfile
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['FLAGS_allocator_strategy'] = 'naive_best_fit'
os.environ['OMP_NUM_THREADS'] = '1'  # CRÍTICO: debe ser 1 para OpenBLAS
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

# Lazy loading de PaddleOCR
_ocr_instance = None

def get_paddle_ocr():
    """Inicialización lazy de PaddleOCR optimizada"""
    global _ocr_instance
    if _ocr_instance is None:
        try:
            from paddleocr import PaddleOCR
            print("🔄 Inicializando PaddleOCR (esto puede tomar 30-60 segundos)...")
            
            # Intentar primero con configuración básica en inglés (más estable)
            _ocr_instance = PaddleOCR(
                use_angle_cls=False,
                lang='es',  # Cambiar a inglés que es más estable
                use_gpu=False,
                show_log=False,
                use_onnx=False,
                det=True,
                rec=True,
                cls=False
            )
            print("✅ PaddleOCR inicializado exitosamente")
        except Exception as e:
            print(f"❌ Error inicializando PaddleOCR: {e}")
            # Intentar configuración ultra-mínima como respaldo
            try:
                print("🔄 Intentando configuración de respaldo...")
                _ocr_instance = PaddleOCR(
                    use_gpu=False,
                    show_log=False,
                    lang='es'
                )
                print("✅ PaddleOCR inicializado con configuración de respaldo")
            except Exception as e2:
                print(f"❌ Error crítico en PaddleOCR: {e2}")
                _ocr_instance = None
                raise Exception(f"No se pudo inicializar PaddleOCR: {e2}")
    return _ocr_instance

def extract_text_paddle(image_path: str):
    """Extrae texto de una imagen usando PaddleOCR"""
    try:
        ocr = get_paddle_ocr()
        
        if ocr is None:
            return {"text": "", "confidence": 0.0}
        
        # Procesar imagen con manejo de errores robusto
        result = ocr.ocr(image_path, cls=False)
        texts, scores = [], []

        if result and len(result) > 0 and result[0]:
            for line in result[0]:
                if len(line) >= 2:
                    bbox, text_info = line
                    if isinstance(text_info, (list, tuple)) and len(text_info) >= 2:
                        txt, score = text_info[0], text_info[1]
                        if txt and txt.strip():
                            texts.append(txt.strip())
                            scores.append(float(score))

        text = " ".join(texts)
        confidence = float(np.mean(scores)) if scores else 0.0
        return {"text": text, "confidence": confidence}
    
    except Exception as e:
        print(f"Error en extract_text_paddle: {e}")
        return {"text": "", "confidence": 0.0}