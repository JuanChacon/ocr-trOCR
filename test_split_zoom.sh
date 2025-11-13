#!/bin/bash

# Script para probar el endpoint de split-zoom
# Uso: ./test_split_zoom.sh <ruta_imagen> [zoom_factor]

if [ -z "$1" ]; then
    echo "❌ Error: Debes proporcionar la ruta de una imagen"
    echo "Uso: $0 <ruta_imagen> [zoom_factor]"
    echo ""
    echo "Ejemplos:"
    echo "  $0 tabla.jpg"
    echo "  $0 tabla.jpg 1.5"
    echo "  $0 tabla.jpg 3.0"
    exit 1
fi

IMAGE_PATH="$1"
ZOOM_FACTOR="${2:-2.0}"  # Default 2.0 si no se proporciona

if [ ! -f "$IMAGE_PATH" ]; then
    echo "❌ Error: El archivo no existe: $IMAGE_PATH"
    exit 1
fi

echo "📸 Enviando imagen al endpoint de split-zoom..."
echo "🔍 Imagen: $IMAGE_PATH"
echo "🔍 Zoom: ${ZOOM_FACTOR}x"
echo ""

# Hacer request y guardar la respuesta
OUTPUT_FILE="split_zoom_${ZOOM_FACTOR}x_$(date +%s).jpg"

curl -X POST "http://localhost:8080/image-split-zoom?zoom_factor=${ZOOM_FACTOR}" \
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
    echo "📐 Información adicional:"
    curl -X POST "http://localhost:8080/image-split-zoom?zoom_factor=${ZOOM_FACTOR}" \
      -H "accept: image/jpeg" \
      -F "file=@$IMAGE_PATH" \
      -I -s | grep -i "x-" 
else
    echo "❌ Error en la petición"
    exit 1
fi
