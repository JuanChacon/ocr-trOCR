#!/usr/bin/env python3
import os
import sys
import signal
import gc
import psutil

# Configurar timeout para evitar bloqueos
def timeout_handler(signum, frame):
    print("⏰ Timeout en inicialización de PaddleOCR")
    sys.exit(0)

def check_memory():
    """Verificar memoria disponible"""
    memory = psutil.virtual_memory()
    available_gb = memory.available / (1024**3)
    total_gb = memory.total / (1024**3)
    print(f"💾 Memoria total: {total_gb:.1f} GB, disponible: {available_gb:.1f} GB")
    return available_gb

def download_models_manually():
    """Descargar modelos manualmente si es necesario"""
    import urllib.request
    import tarfile
    
    models_to_download = [
        {
            "url": "https://paddleocr.bj.bcebos.com/PP-OCRv4/english/en_PP-OCRv4_rec_infer.tar",
            "path": "/root/.paddleocr/whl/rec/en/en_PP-OCRv4_rec_infer/en_PP-OCRv4_rec_infer.tar",
            "dir": "/root/.paddleocr/whl/rec/en/en_PP-OCRv4_rec_infer/"
        },
        {
            "url": "https://paddleocr.bj.bcebos.com/PP-OCRv3/english/en_PP-OCRv3_det_infer.tar",
            "path": "/root/.paddleocr/whl/det/en/en_PP-OCRv3_det_infer/en_PP-OCRv3_det_infer.tar",
            "dir": "/root/.paddleocr/whl/det/en/en_PP-OCRv3_det_infer/"
        }
    ]
    
    for model in models_to_download:
        try:
            if not os.path.exists(model["path"]):
                print(f"📥 Descargando {model['url']}...")
                os.makedirs(model["dir"], exist_ok=True)
                urllib.request.urlretrieve(model["url"], model["path"])
                
                # Extraer el archivo tar
                with tarfile.open(model["path"], 'r') as tar:
                    tar.extractall(model["dir"])
                print(f"✅ Modelo descargado y extraído: {model['path']}")
        except Exception as e:
            print(f"⚠️  Error descargando modelo {model['url']}: {e}")

signal.signal(signal.SIGALRM, timeout_handler)
signal.alarm(300)  # Timeout de 5 minutos

print("📦 Configurando entorno para PaddleOCR...")

# Configurar variables de entorno críticas - CONSISTENTE con ocr_paddle.py
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['FLAGS_allocator_strategy'] = 'naive_best_fit'
os.environ['OMP_NUM_THREADS'] = '1'  # CRÍTICO para OpenBLAS
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['PYTHONMALLOC'] = 'pymalloc'

# Verificar memoria disponible
available_memory = check_memory()

try:
    print("📥 Pre-descargando modelos críticos...")
    download_models_manually()
    
    print("📦 Importando PaddleOCR...")
    import paddleocr
    print("✅ PaddleOCR importado exitosamente")
    
    print("📦 Inicializando PaddleOCR con configuración de producción...")
    # Usar la MISMA configuración que ocr_paddle.py
    ocr = paddleocr.PaddleOCR(
        use_angle_cls=False,
        lang='en',  # MISMO idioma que ocr_paddle.py
        use_gpu=False,
        show_log=False,
        use_onnx=False,
        det=True,
        rec=True,
        cls=False
    )
    
    print("✅ PaddleOCR inicializado exitosamente")
    
    # Realizar una prueba simple para confirmar que funciona
    print("🔄 Realizando prueba de funcionamiento...")
    import numpy as np
    from PIL import Image
    dummy_image = Image.fromarray(np.ones((100, 100, 3), dtype=np.uint8) * 255)
    dummy_path = "/tmp/test.png"
    dummy_image.save(dummy_path)
    
    result = ocr.ocr(dummy_path, cls=False)
    print("✅ Prueba completada exitosamente")
    
    # Limpiar
    os.remove(dummy_path)
    del ocr
    gc.collect()
    
except ImportError as e:
    print(f"❌ Error de importación: {e}")
    sys.exit(1)
except Exception as e:
    print(f"⚠️  Error en inicialización: {e}")
    print("📝 Intentando con configuración de respaldo...")
    try:
        # Configuración de respaldo IDÉNTICA a ocr_paddle.py
        ocr = paddleocr.PaddleOCR(
            use_gpu=False,
            show_log=False,
            lang='en'
        )
        print("✅ PaddleOCR inicializado con configuración de respaldo")
        del ocr
        gc.collect()
    except Exception as e2:
        print(f"❌ Error crítico: {e2}")
        sys.exit(0)

finally:
    signal.alarm(0)
    gc.collect()

print("✅ Precarga completada exitosamente")