#!/usr/bin/env python3
"""
Script para precargar modelos EasyOCR
"""
import os
import gc
import sys

def preload_easyocr():
    """Precargar modelos EasyOCR"""
    try:
        print("🔄 Precargando modelos EasyOCR...")
        
        # Configurar variables de entorno
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        
        import easyocr
        
        # Inicializar EasyOCR con español e inglés
        reader = easyocr.Reader(['en', 'es'], gpu=False, verbose=False, download_enabled=True)
        
        print("✅ EasyOCR modelos precargados exitosamente")
        
        # Limpiar memoria
        del reader
        gc.collect()
        
        return True
        
    except Exception as e:
        print(f"❌ Error precargando EasyOCR: {e}")
        return False

if __name__ == "__main__":
    success = preload_easyocr()
    sys.exit(0 if success else 1)