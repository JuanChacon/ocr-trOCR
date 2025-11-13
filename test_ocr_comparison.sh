#!/bin/bash

# Script para comparar TrOCR vs EasyOCR vs PaddleOCR

echo "🔬 Comparación de motores OCR: TrOCR vs EasyOCR vs PaddleOCR"
echo "============================================================="
echo ""

# Verificar que existe la imagen de prueba
if [ ! -f "test.png" ]; then
    echo "❌ Error: No se encontró test.png"
    echo "Por favor coloca una imagen de prueba en el directorio actual"
    exit 1
fi

echo "📸 Imagen de prueba: test.png"
echo ""

# Ejecutar comparación
echo "🔄 Ejecutando comparación (puede tardar 30-60 segundos)..."
echo ""

response=$(curl -s -X POST \
  "http://localhost:8005/ocr-comparison" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@test.png")

# Verificar si la respuesta es válida
if [ -z "$response" ]; then
    echo "❌ Error: No se recibió respuesta del servidor"
    echo "Verifica que el contenedor esté corriendo: docker compose ps"
    exit 1
fi

echo "📊 RESULTADOS:"
echo "============="
echo ""

# Mostrar resultados formateados
echo "$response" | jq '.'

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📈 ANÁLISIS RESUMIDO:"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# Extraer datos clave
trocr_time=$(echo "$response" | jq -r '.trocr.time_seconds // "N/A"')
trocr_conf=$(echo "$response" | jq -r '.trocr.confidence // "N/A"')
trocr_len=$(echo "$response" | jq -r '.trocr.text_length // "N/A"')

easyocr_time=$(echo "$response" | jq -r '.easyocr.time_seconds // "N/A"')
easyocr_conf=$(echo "$response" | jq -r '.easyocr.confidence // "N/A"')
easyocr_len=$(echo "$response" | jq -r '.easyocr.text_length // "N/A"')

paddle_time=$(echo "$response" | jq -r '.paddle.time_seconds // "N/A"')
paddle_conf=$(echo "$response" | jq -r '.paddle.confidence // "N/A"')
paddle_len=$(echo "$response" | jq -r '.paddle.text_length // "N/A"')

best_engine=$(echo "$response" | jq -r '.comparison.best_engine // "N/A"')

echo ""
echo "🏎️  VELOCIDAD:"
echo "   • TrOCR    : ${trocr_time}s"
echo "   • EasyOCR  : ${easyocr_time}s"
echo "   • PaddleOCR: ${paddle_time}s"
echo ""
echo "🎯 CONFIANZA:"
echo "   • TrOCR    : ${trocr_conf}"
echo "   • EasyOCR  : ${easyocr_conf}"
echo "   • PaddleOCR: ${paddle_conf}"
echo ""
echo "📝 TEXTO EXTRAÍDO:"
echo "   • TrOCR    : ${trocr_len} caracteres"
echo "   • EasyOCR  : ${easyocr_len} caracteres"
echo "   • PaddleOCR: ${paddle_len} caracteres"
echo ""
echo "🏆 MEJOR MOTOR: ${best_engine}"
echo ""

# Mostrar recomendaciones
echo "💡 RECOMENDACIONES:"
echo "$response" | jq -r '.comparison.recommendation.summary[]? // empty' | while read -r line; do
    echo "   $line"
done

echo ""
echo "📌 VEREDICTO:"
echo "$response" | jq -r '.comparison.recommendation.verdict // "No disponible"' | fold -s -w 70 | sed 's/^/   /'

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "✅ Comparación completada"
echo ""
echo "📋 Para ver el texto completo extraído:"
echo "   echo '$response' | jq '.trocr.text'"
echo "   echo '$response' | jq '.easyocr.text'"
echo "   echo '$response' | jq '.paddle.text'"
