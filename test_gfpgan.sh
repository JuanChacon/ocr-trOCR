#!/bin/bash

# Script para probar el endpoint de mejora de imágenes con GFPGAN

# Colores para output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${GREEN}🧪 Test: Image Enhancement con GFPGAN${NC}"
echo "======================================"

# Verificar que exista una imagen de prueba
if [ ! -f "./test.png" ]; then
    echo -e "${RED}❌ Error: No se encuentra test.png${NC}"
    exit 1
fi

# URL base
BASE_URL="http://localhost:8081"

echo ""
echo -e "${YELLOW}1️⃣ Verificando salud del servicio...${NC}"
curl -s "$BASE_URL/health" | python3 -m json.tool

echo ""
echo -e "${YELLOW}2️⃣ Mejorando imagen con GFPGAN (upscale=2, weight=0.5)...${NC}"
curl -X POST "$BASE_URL/image/enhance?upscale=2&use_gfpgan=true&weight=0.5" \
  -F "file=@./test.png" \
  -o "./test_enhanced_gfpgan.png" \
  -w "\nHTTP Status: %{http_code}\n" \
  -v

if [ -f "./test_enhanced_gfpgan.png" ]; then
    echo -e "${GREEN}✅ Imagen mejorada guardada en: test_enhanced_gfpgan.png${NC}"
    ls -lh ./test_enhanced_gfpgan.png
else
    echo -e "${RED}❌ Error: No se generó la imagen${NC}"
fi

echo ""
echo -e "${YELLOW}3️⃣ Mejorando imagen con técnicas tradicionales (sin GFPGAN)...${NC}"
curl -X POST "$BASE_URL/image/enhance?upscale=3&use_gfpgan=false&denoise=true&sharpen=true" \
  -F "file=@./test.png" \
  -o "./test_enhanced_traditional.png" \
  -w "\nHTTP Status: %{http_code}\n" \
  -v

if [ -f "./test_enhanced_traditional.png" ]; then
    echo -e "${GREEN}✅ Imagen mejorada (tradicional) guardada en: test_enhanced_traditional.png${NC}"
    ls -lh ./test_enhanced_traditional.png
else
    echo -e "${RED}❌ Error: No se generó la imagen${NC}"
fi

echo ""
echo -e "${YELLOW}4️⃣ Mejorando imagen con upscale máximo (4x)...${NC}"
curl -X POST "$BASE_URL/image/enhance?upscale=4&use_gfpgan=true&weight=0.7" \
  -F "file=@./test.png" \
  -o "./test_enhanced_4x.png" \
  -w "\nHTTP Status: %{http_code}\n" \
  -v

if [ -f "./test_enhanced_4x.png" ]; then
    echo -e "${GREEN}✅ Imagen 4x guardada en: test_enhanced_4x.png${NC}"
    ls -lh ./test_enhanced_4x.png
else
    echo -e "${RED}❌ Error: No se generó la imagen${NC}"
fi

echo ""
echo -e "${GREEN}✨ Tests completados!${NC}"
echo ""
echo "Archivos generados:"
ls -lh ./test_enhanced_*.png 2>/dev/null || echo "No se generaron archivos"
