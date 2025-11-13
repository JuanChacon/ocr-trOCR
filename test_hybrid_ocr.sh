#!/bin/bash

# Script de prueba para endpoints híbridos de OCR
# Uso: ./test_hybrid_ocr.sh imagen.jpg

if [ -z "$1" ]; then
    echo "❌ Error: Debes proporcionar una imagen"
    echo "Uso: $0 imagen.jpg"
    exit 1
fi

IMAGE="$1"
HOST="http://localhost:8005"

if [ ! -f "$IMAGE" ]; then
    echo "❌ Error: Archivo no encontrado: $IMAGE"
    exit 1
fi

echo "════════════════════════════════════════════════════════════════"
echo "🧪 PRUEBAS DE ENDPOINTS HÍBRIDOS DE OCR"
echo "════════════════════════════════════════════════════════════════"
echo "📁 Imagen: $IMAGE"
echo ""

# ============================================================
# 1. PaddleOCR + TrOCR (modo automático)
# ============================================================
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "1️⃣  PADDLE (DETECTOR) + TROCR (RECONOCEDOR) - Auto"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

RESPONSE=$(curl -s -X POST "$HOST/ocr/paddle-trocr" \
    -F "file=@$IMAGE" \
    -F "enhance_method=auto")

echo "$RESPONSE" | jq -r '
"
📊 RESULTADOS:
├─ Regiones detectadas: \(.regions_detected // "N/A")
├─ Regiones reconocidas: \(.regions_recognized // "N/A")
├─ Confianza promedio: \(.confidence // 0 | . * 100)%
├─ Pipeline: \(.pipeline // "N/A")
│
├─ ⏱️  TIMINGS:
│  ├─ Mejora: \(.timings.enhance // 0)s
│  ├─ Detección: \(.timings.detect // 0)s
│  ├─ Reconocimiento: \(.timings.recognize // 0)s
│  └─ Total: \(.timings.total // 0)s
│
└─ 📝 TEXTO EXTRAÍDO:
"
'

echo "$RESPONSE" | jq -r '.text // "No se extrajo texto"' | sed 's/^/   /'

echo ""
echo "📍 REGIONES INDIVIDUALES:"
echo "$RESPONSE" | jq -r '
.regions[]? | 
"  ┌─ Región \(.index)
   │  Texto: \(.text[:60])...
   │  Confianza: \(.confidence * 100)%
   │  Tamaño: \(.size[0])x\(.size[1])px
   └─"
'

echo ""

# ============================================================
# 2. PaddleOCR + TrOCR con Real-ESRGAN
# ============================================================
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "2️⃣  PADDLE + TROCR + REAL-ESRGAN"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

RESPONSE_ESRGAN=$(curl -s -X POST "$HOST/ocr/paddle-trocr" \
    -F "file=@$IMAGE" \
    -F "use_realesrgan=true" \
    -F "min_confidence=0.6")

echo "$RESPONSE_ESRGAN" | jq -r '
"
📊 RESULTADOS (con Real-ESRGAN):
├─ Regiones detectadas: \(.regions_detected // "N/A")
├─ Regiones reconocidas: \(.regions_recognized // "N/A")
├─ Confianza promedio: \(.confidence // 0 | . * 100)%
├─ Tiempo total: \(.timings.total // 0)s
│
└─ 📝 TEXTO:
"
'

echo "$RESPONSE_ESRGAN" | jq -r '.text // "No se extrajo texto"' | sed 's/^/   /'

echo ""

# ============================================================
# 3. PP-Structure (análisis de layout)
# ============================================================
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "3️⃣  PP-STRUCTURE (ANÁLISIS DE LAYOUT)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

RESPONSE_STRUCT=$(curl -s -X POST "$HOST/ocr/ppstructure" \
    -F "file=@$IMAGE" \
    -F "enhance_first=true")

echo "$RESPONSE_STRUCT" | jq -r '
"
📊 ANÁLISIS DE ESTRUCTURA:
├─ Total elementos: \(.total_elements // 0)
├─ Pipeline: \(.pipeline // "N/A")
├─ Tiempo: \(.processing_time // 0)s
│
└─ 🏗️  ELEMENTOS DETECTADOS:
"
'

echo "$RESPONSE_STRUCT" | jq -r '
.elements[]? | 
"  ┌─ [\(.type | ascii_upcase)] Elemento \(.index)
   │  Confianza: \(.confidence * 100)%
   │  BBox: [\(.bbox[0] // 0), \(.bbox[1] // 0), \(.bbox[2] // 0), \(.bbox[3] // 0)]
   │  Contenido: \(.text[:80] // "N/A")...
   └─"
'

echo ""
echo "📝 TEXTO COMPLETO (PP-Structure):"
echo "$RESPONSE_STRUCT" | jq -r '.text // "No se extrajo texto"' | sed 's/^/   /'

echo ""

# ============================================================
# 4. Comparación de métodos
# ============================================================
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📊 COMPARACIÓN DE MÉTODOS"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

TEXT1_LEN=$(echo "$RESPONSE" | jq -r '.text // ""' | wc -c)
TEXT2_LEN=$(echo "$RESPONSE_ESRGAN" | jq -r '.text // ""' | wc -c)
TEXT3_LEN=$(echo "$RESPONSE_STRUCT" | jq -r '.text // ""' | wc -c)

TIME1=$(echo "$RESPONSE" | jq -r '.timings.total // 0')
TIME2=$(echo "$RESPONSE_ESRGAN" | jq -r '.timings.total // 0')
TIME3=$(echo "$RESPONSE_STRUCT" | jq -r '.processing_time // 0')

CONF1=$(echo "$RESPONSE" | jq -r '.confidence // 0')
CONF2=$(echo "$RESPONSE_ESRGAN" | jq -r '.confidence // 0')

echo "
┌────────────────────────────┬──────────┬──────────┬──────────┐
│ Método                     │ Tiempo   │ Chars    │ Confianza│
├────────────────────────────┼──────────┼──────────┼──────────┤
│ Paddle+TrOCR (auto)       │ ${TIME1}s    │ $TEXT1_LEN       │ $(printf "%.1f%%" $(echo "$CONF1 * 100" | bc))   │
│ Paddle+TrOCR (ESRGAN)     │ ${TIME2}s    │ $TEXT2_LEN       │ $(printf "%.1f%%" $(echo "$CONF2 * 100" | bc))   │
│ PP-Structure              │ ${TIME3}s    │ $TEXT3_LEN       │ N/A      │
└────────────────────────────┴──────────┴──────────┴──────────┘
"

echo "════════════════════════════════════════════════════════════════"
echo "✅ Pruebas completadas"
echo "════════════════════════════════════════════════════════════════"
