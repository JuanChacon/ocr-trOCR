#!/bin/bash

# Script para probar el endpoint table-advanced SIN Phi-3 (rápido)

echo "🧪 Probando /ocr/table-advanced SIN Phi-3..."
echo "=============================================="
echo ""

# Verificar si existe la imagen de prueba
if [ ! -f "data/table_sample.jpg" ] && [ ! -f "data/tabla.jpg" ]; then
    echo "❌ No se encontró imagen de prueba en data/"
    echo "Por favor agrega una imagen de tabla en data/table_sample.jpg o data/tabla.jpg"
    exit 1
fi

# Buscar cualquier imagen en data/
IMAGE=$(find data/ -name "*.jpg" -o -name "*.png" | head -n 1)

if [ -z "$IMAGE" ]; then
    echo "❌ No se encontró ninguna imagen en data/"
    exit 1
fi

echo "📷 Usando imagen: $IMAGE"
echo ""

# Hacer la petición SIN Phi-3 (use_phi3=false)
echo "⏱️  Enviando petición (auto_enhance=true, use_phi3=false)..."
START_TIME=$(date +%s)

curl -X POST "http://localhost:8005/ocr/table-advanced?auto_enhance=true&apply_zoom=2&use_phi3=false&min_cell_area=400" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@$IMAGE" \
  --silent \
  | jq '.'

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo ""
echo "✅ Completado en ${ELAPSED}s"
echo ""
echo "💡 Para activar Phi-3 (MUY LENTO), usa: use_phi3=true"
