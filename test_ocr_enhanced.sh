#!/bin/bash

# Script para probar el endpoint /ocr/enhanced

echo "🧪 Probando /ocr/enhanced - OCR Mejorado con Preprocesamiento Automático"
echo "=========================================================================="
echo ""

# Verificar si existe imagen de prueba
if [ ! -f "data/test.png" ] && [ ! -f "data/tabla.jpg" ]; then
    echo "❌ No se encontró imagen de prueba en data/"
    echo "Por favor agrega una imagen en data/"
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

# Test 1: OCR básico mejorado (con RealESRGAN)
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "TEST 1: OCR Mejorado con RealESRGAN"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

START_TIME=$(date +%s)

curl -X POST "http://localhost:8005/ocr/enhanced?use_realesrgan=true" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@$IMAGE" \
  --silent \
  | jq '.'

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo ""
echo "✅ Test 1 completado en ${ELAPSED}s"
echo ""

# Test 2: OCR sin RealESRGAN (más rápido)
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "TEST 2: OCR Mejorado sin RealESRGAN (más rápido)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

START_TIME=$(date +%s)

curl -X POST "http://localhost:8005/ocr/enhanced?use_realesrgan=false" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@$IMAGE" \
  --silent \
  | jq '.'

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo ""
echo "✅ Test 2 completado en ${ELAPSED}s"
echo ""

# Test 3: Con imagen de referencia (si existe otra imagen)
REFERENCE=$(find data/ -name "*.jpg" -o -name "*.png" | sed -n '2p')

if [ -n "$REFERENCE" ] && [ "$REFERENCE" != "$IMAGE" ]; then
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "TEST 3: OCR con imagen de referencia"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "📷 Imagen principal: $IMAGE"
    echo "📸 Imagen referencia: $REFERENCE"
    echo ""
    
    START_TIME=$(date +%s)
    
    curl -X POST "http://localhost:8005/ocr/enhanced?use_realesrgan=true" \
      -H "accept: application/json" \
      -H "Content-Type: multipart/form-data" \
      -F "file=@$IMAGE" \
      -F "reference=@$REFERENCE" \
      --silent \
      | jq '.'
    
    END_TIME=$(date +%s)
    ELAPSED=$((END_TIME - START_TIME))
    
    echo ""
    echo "✅ Test 3 completado en ${ELAPSED}s"
else
    echo "⚠️  Test 3 omitido (solo hay una imagen en data/)"
fi

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✅ TODOS LOS TESTS COMPLETADOS"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "💡 Características del endpoint /ocr/enhanced:"
echo "   • Preprocesamiento automático avanzado"
echo "   • RealESRGAN_x2plus para limpieza de texto"
echo "   • PaddleOCR + TrOCR en cascada"
echo "   • Soporte para imagen de referencia"
echo "   • Denoising + CLAHE + Sharpening + Binarización"
