#!/bin/bash

echo "🔍 Verificando si el modelo PaddleOCR está cacheado..."
CACHE_DIR="/root/.paddleocr"

# Configurar variables de entorno para estabilidad
export CUDA_VISIBLE_DEVICES=-1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export FLAGS_allocator_strategy=naive_best_fit

# Función para ejecutar precarga con timeout
run_preload() {
    echo "📥 Intentando precarga de modelos PaddleOCR..."
    timeout 180s python3 /app/preload_paddle.py
    paddle_result=$?
    
    echo "📥 Intentando precarga de modelos EasyOCR..."
    timeout 120s python3 /app/preload_easyocr.py
    easyocr_result=$?
    
    # Retornar éxito si al menos uno funciona
    if [ $paddle_result -eq 0 ] || [ $easyocr_result -eq 0 ]; then
        return 0
    else
        return 1
    fi
}

if [ ! -d "$CACHE_DIR" ]; then
    echo "📦 Primera ejecución detectada"
    
    # Intentar precarga pero no fallar si no funciona
    if run_preload; then
        echo "✅ Precarga exitosa"
    else
        echo "⚠️  Precarga falló o tomó demasiado tiempo"
        echo "📝 Los modelos se cargarán en el primer uso"
    fi
else
    echo "✅ Modelo PaddleOCR ya está cacheado."
fi

echo "🚀 Iniciando servidor FastAPI..."
exec uvicorn main:app --host 0.0.0.0 --port 8080 --timeout-keep-alive 300