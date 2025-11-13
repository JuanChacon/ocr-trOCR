#!/bin/bash

# Script para probar el endpoint de preview de tabla
# Uso: ./test_table_preview.sh <ruta_imagen>

if [ -z "$1" ]; then
    echo "❌ Error: Debes proporcionar la ruta de una imagen"
    echo "Uso: $0 <ruta_imagen>"
    exit 1
fi

IMAGE_PATH="$1"

if [ ! -f "$IMAGE_PATH" ]; then
    echo "❌ Error: El archivo no existe: $IMAGE_PATH"
    exit 1
fi

echo "📸 Enviando imagen al endpoint de preview de tabla..."
echo "🔍 Imagen: $IMAGE_PATH"
echo ""

# Hacer request y guardar la respuesta
OUTPUT_FILE="table_preview_$(date +%s).jpg"

curl -X POST "http://localhost:8080/table-detect-preview" \
  -H "accept: image/jpeg" \
  -F "file=@$IMAGE_PATH" \
  --output "$OUTPUT_FILE" \
  -w "\n📊 Status: %{http_code}\n📏 Tamaño respuesta: %{size_download} bytes\n" \
  -s

if [ $? -eq 0 ]; then
    echo "✅ Imagen procesada guardada en: $OUTPUT_FILE"
    echo ""
    echo "Para ver la imagen:"
    echo "  xdg-open $OUTPUT_FILE    # Linux"
    echo "  open $OUTPUT_FILE        # macOS"
    echo ""
    
    # Mostrar headers si están disponibles
    curl -X POST "http://localhost:8080/table-detect-preview" \
      -H "accept: image/jpeg" \
      -F "file=@$IMAGE_PATH" \
      -I -s | grep -i "x-cells-detected" && echo ""
else
    echo "❌ Error en la petición"
    exit 1
fi
