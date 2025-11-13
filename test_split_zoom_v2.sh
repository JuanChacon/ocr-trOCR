#!/bin/bash
# Script para probar el endpoint /image-split-zoom V2
# Con técnicas probadas del proyecto image-ocr-api

IMAGE_PATH=${1:-"tabla.jpg"}
MODE=${2:-"advanced"}   # advanced, basic, inverted
SKEW=${3:-"true"}       # true, false
UPSCALE=${4:-"2"}       # 2, 3

if [ ! -f "$IMAGE_PATH" ]; then
    echo "❌ Error: Imagen no encontrada: $IMAGE_PATH"
    echo ""
    echo "Uso: $0 <imagen> [modo] [skew] [upscale]"
    echo ""
    echo "Modos disponibles:"
    echo "  advanced (default) - Pipeline completo: skew + quality + upscale + binarize + invert"
    echo "  basic              - Solo CLAHE y análisis de calidad"
    echo "  inverted           - Solo inversión de imagen (técnica clave)"
    echo ""
    echo "Ejemplos:"
    echo "  $0 tabla.jpg"
    echo "  $0 tabla.jpg advanced true 2"
    echo "  $0 tabla.jpg inverted false 2"
    echo "  $0 tabla.jpg basic true 3"
    exit 1
fi

URL="http://localhost:8080/image-split-zoom?enhance_mode=${MODE}&apply_skew_correction=${SKEW}&upscale_factor=${UPSCALE}"

echo "📸 Procesando imagen: $IMAGE_PATH"
echo "🎨 Modo de mejora: $MODE"
echo "🔧 Corrección skew: $SKEW"
echo "📈 Factor upscaling: ${UPSCALE}x"
echo ""
echo "🌐 Endpoint: $URL"
echo ""

OUTPUT_FILE="split_${MODE}_$(basename "$IMAGE_PATH")"

echo "⏳ Enviando imagen al endpoint..."
HTTP_CODE=$(curl -X POST "$URL" \
  -F "file=@${IMAGE_PATH}" \
  -o "$OUTPUT_FILE" \
  -w "%{http_code}" \
  --silent)

if [ "$HTTP_CODE" = "200" ]; then
    echo "✅ Imagen procesada exitosamente"
    echo "💾 Guardada en: $OUTPUT_FILE"
    
    # Mostrar información adicional de los headers
    echo ""
    echo "📊 Información de procesamiento:"
    curl -X POST "$URL" \
      -F "file=@${IMAGE_PATH}" \
      -I --silent | grep "X-"
    
    echo ""
    echo "Para ver la imagen:"
    echo "  xdg-open $OUTPUT_FILE    # Linux"
    echo "  open $OUTPUT_FILE        # macOS"
    echo ""
    echo "Para comparar diferentes modos:"
    echo "  $0 $IMAGE_PATH advanced"
    echo "  $0 $IMAGE_PATH basic"
    echo "  $0 $IMAGE_PATH inverted"
else
    echo "❌ Error: HTTP $HTTP_CODE"
    cat "$OUTPUT_FILE"
    rm "$OUTPUT_FILE"
    exit 1
fi
