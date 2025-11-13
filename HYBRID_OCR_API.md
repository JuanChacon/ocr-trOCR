# 🚀 Endpoints Híbridos de OCR

## Descripción General

Esta API ofrece **3 pipelines avanzados** que combinan múltiples tecnologías para máxima precisión:

1. **PaddleOCR (Detector) + TrOCR (Reconocedor)** - Lo mejor de ambos mundos
2. **PP-Structure** - Análisis de layout y estructura de documentos
3. **Mejora de Imagen Previa** - Real-ESRGAN o técnicas OpenCV

---

## 📍 Endpoint 1: PaddleOCR + TrOCR

### `/ocr/paddle-trocr` (POST)

**🎯 Concepto**: Usa PaddleOCR como **detector** de regiones y TrOCR como **reconocedor** de texto.

**✅ Ventajas**:
- PaddleOCR es excelente detectando dónde está el texto
- TrOCR (Transformer) es más preciso reconociendo caracteres
- Mejor resultado que usar solo uno de los dos
- Filtrado por confianza para eliminar falsos positivos

**📋 Pipeline**:
```
Imagen Original
    ↓
1. Mejora con Real-ESRGAN o OpenCV
    ↓
2. Detección de regiones con PaddleOCR (solo detección, sin OCR)
    ↓
3. Para cada región detectada:
   - Recortar región
   - Reconocer con TrOCR
   - Filtrar por confianza
    ↓
4. Combinar resultados
```

**🔧 Parámetros**:

| Parámetro | Tipo | Default | Descripción |
|-----------|------|---------|-------------|
| `file` | File | - | **Requerido**. Imagen a procesar |
| `enhance_method` | string | `"auto"` | Método de mejora: `"auto"`, `"opencv"`, `"realesrgan"` |
| `use_realesrgan` | bool | `false` | Forzar uso de Real-ESRGAN (más lento pero mejor) |
| `min_confidence` | float | `0.5` | Confianza mínima para incluir texto (0.0-1.0) |

**📤 Respuesta**:

```json
{
  "success": true,
  "text": "Texto completo extraído...",
  "confidence": 0.87,
  "regions_detected": 15,
  "regions_recognized": 12,
  "regions": [
    {
      "index": 0,
      "text": "Primera línea de texto",
      "confidence": 0.92,
      "bbox": [10, 20, 300, 45],
      "size": [290, 25]
    }
  ],
  "timings": {
    "enhance": 1.2,
    "detect": 0.8,
    "recognize": 3.5,
    "total": 5.5
  },
  "pipeline": "PaddleOCR(detection) + TrOCR(recognition)",
  "filename": "documento.jpg",
  "parameters": {
    "enhance_method": "auto",
    "use_realesrgan": false,
    "min_confidence": 0.5
  }
}
```

**💡 Ejemplos de Uso**:

```bash
# 1. Modo automático (recomendado)
curl -X POST "http://localhost:8005/ocr/paddle-trocr" \
  -F "file=@documento.jpg"

# 2. Con Real-ESRGAN para mejor calidad (más lento)
curl -X POST "http://localhost:8005/ocr/paddle-trocr" \
  -F "file=@imagen_baja_calidad.jpg" \
  -F "use_realesrgan=true"

# 3. Ajustar confianza mínima (solo texto muy confiable)
curl -X POST "http://localhost:8005/ocr/paddle-trocr" \
  -F "file=@documento.jpg" \
  -F "min_confidence=0.7"

# 4. Modo OpenCV explícito (más rápido)
curl -X POST "http://localhost:8005/ocr/paddle-trocr" \
  -F "file=@documento.jpg" \
  -F "enhance_method=opencv"

# 5. Con jq para procesar respuesta
curl -X POST "http://localhost:8005/ocr/paddle-trocr" \
  -F "file=@documento.jpg" | jq -r '.text'
```

**🎯 Cuándo Usar**:
- ✅ Documentos con múltiples líneas de texto
- ✅ Necesitas máxima precisión en el reconocimiento
- ✅ Texto con rotaciones o perspectiva
- ✅ Quieres saber ubicación exacta de cada región
- ❌ No usar para tablas complejas (usa PP-Structure)

---

## 📍 Endpoint 2: PP-Structure

### `/ocr/ppstructure` (POST)

**🎯 Concepto**: Análisis completo de **layout y estructura** del documento.

**✅ Ventajas**:
- Detecta diferentes tipos de elementos
- Extrae tablas con estructura HTML
- Identifica figuras y texto
- Útil para documentos complejos

**🏗️ Tipos de Elementos Detectados**:

| Tipo | Descripción | Salida |
|------|-------------|--------|
| `text` | Bloques de texto normal | Texto extraído con OCR |
| `table` | Tablas estructuradas | HTML de la tabla |
| `figure` | Imágenes/diagramas | Marcador `[FIGURA]` |
| `title` | Títulos/encabezados | Texto del título |

**📋 Pipeline**:
```
Imagen Original
    ↓
1. (Opcional) Mejora con OpenCV
    ↓
2. Análisis con PP-Structure
    ↓
3. Para cada elemento:
   - Clasificar tipo (text/table/figure)
   - Extraer contenido según tipo
   - Calcular bbox y confianza
    ↓
4. Combinar en orden de lectura
```

**🔧 Parámetros**:

| Parámetro | Tipo | Default | Descripción |
|-----------|------|---------|-------------|
| `file` | File | - | **Requerido**. Imagen del documento |
| `enhance_first` | bool | `true` | Mejorar imagen antes de analizar |

**📤 Respuesta**:

```json
{
  "success": true,
  "elements": [
    {
      "index": 0,
      "type": "text",
      "bbox": [50, 100, 500, 150],
      "confidence": 0.95,
      "text": "Contenido del párrafo..."
    },
    {
      "index": 1,
      "type": "table",
      "bbox": [50, 200, 700, 500],
      "confidence": 0.88,
      "html": "<table><tr><td>...</td></tr></table>",
      "text": "TABLE"
    },
    {
      "index": 2,
      "type": "figure",
      "bbox": [100, 550, 400, 700],
      "confidence": 0.92,
      "text": "[FIGURA]"
    }
  ],
  "total_elements": 3,
  "text": "Contenido del párrafo...\n[TABLA detectada]\n[FIGURA detectada]",
  "processing_time": 4.2,
  "pipeline": "PP-Structure (layout analysis)",
  "filename": "documento.pdf",
  "parameters": {
    "enhance_first": true
  }
}
```

**💡 Ejemplos de Uso**:

```bash
# 1. Análisis completo con mejora
curl -X POST "http://localhost:8005/ocr/ppstructure" \
  -F "file=@documento_complejo.jpg"

# 2. Sin mejora previa (más rápido)
curl -X POST "http://localhost:8005/ocr/ppstructure" \
  -F "file=@documento.jpg" \
  -F "enhance_first=false"

# 3. Extraer solo tablas
curl -X POST "http://localhost:8005/ocr/ppstructure" \
  -F "file=@factura.jpg" | \
  jq -r '.elements[] | select(.type == "table") | .html'

# 4. Contar elementos por tipo
curl -X POST "http://localhost:8005/ocr/ppstructure" \
  -F "file=@documento.jpg" | \
  jq '.elements | group_by(.type) | map({type: .[0].type, count: length})'

# 5. Obtener layout completo
curl -X POST "http://localhost:8005/ocr/ppstructure" \
  -F "file=@documento.jpg" | \
  jq -r '.elements[] | "[\(.type)] \(.text[:50])..."'
```

**🎯 Cuándo Usar**:
- ✅ Documentos con tablas complejas
- ✅ Necesitas extraer estructura de tablas (HTML)
- ✅ Documentos mixtos (texto + imágenes + tablas)
- ✅ Quieres analizar layout antes de OCR
- ❌ No usar para texto simple (sobreprocesamiento)

---

## 🎨 Métodos de Mejora de Imagen

### Técnicas Disponibles

#### 1. **Auto** (Recomendado)
```python
enhance_method="auto"
```
- Analiza calidad de imagen automáticamente
- Aplica CLAHE si bajo contraste
- Bilateral filter si imagen ruidosa
- Sharpening si imagen borrosa

#### 2. **OpenCV** (Rápido)
```python
enhance_method="opencv"
```
Técnicas aplicadas:
- ✅ CLAHE (contraste local)
- ✅ Bilateral Filter (reducción de ruido)
- ✅ Sharpening (kernel 3x3)
- ⏱️ ~0.5-1.5 segundos

#### 3. **Real-ESRGAN** (Alta Calidad - Opcional)
```python
use_realesrgan=true
```

**⚠️ NOTA**: Real-ESRGAN es opcional. Si no está disponible, el sistema usa automáticamente OpenCV.

- ✅ Upscaling 2x con IA
- ✅ Eliminación de artefactos
- ✅ Mejora de bordes y texto
- ⏱️ ~3-8 segundos (más lento)
- 🔄 **Fallback automático a OpenCV**

---

## 📊 Comparación de Pipelines

| Pipeline | Velocidad | Precisión | Uso de Caso |
|----------|-----------|-----------|-------------|
| **Paddle+TrOCR** | ⭐⭐⭐ (3-8s) | ⭐⭐⭐⭐⭐ | Texto multi-línea, máxima precisión |
| **PP-Structure** | ⭐⭐ (5-12s) | ⭐⭐⭐⭐ | Documentos complejos, tablas |
| **TrOCR Enhanced** | ⭐⭐⭐⭐ (2-5s) | ⭐⭐⭐⭐ | Líneas individuales, texto limpio |
| **PaddleOCR Solo** | ⭐⭐⭐⭐⭐ (1-3s) | ⭐⭐⭐ | Velocidad, texto simple |

---

## 🧪 Script de Pruebas

Usa el script `test_hybrid_ocr.sh` para probar todos los pipelines:

```bash
./test_hybrid_ocr.sh imagen.jpg
```

**Salida esperada**:
```
════════════════════════════════════════════════════════════════
🧪 PRUEBAS DE ENDPOINTS HÍBRIDOS DE OCR
════════════════════════════════════════════════════════════════
📁 Imagen: imagen.jpg

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1️⃣  PADDLE (DETECTOR) + TROCR (RECONOCEDOR) - Auto
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📊 RESULTADOS:
├─ Regiones detectadas: 15
├─ Regiones reconocidas: 12
├─ Confianza promedio: 87.5%
├─ Pipeline: PaddleOCR(detection) + TrOCR(recognition)
│
├─ ⏱️  TIMINGS:
│  ├─ Mejora: 1.2s
│  ├─ Detección: 0.8s
│  ├─ Reconocimiento: 3.5s
│  └─ Total: 5.5s
│
└─ 📝 TEXTO EXTRAÍDO:
   Primera línea del documento
   Segunda línea del documento
   ...
```

---

## 🔧 Configuración Avanzada

### Ajustar Confianza Mínima

```bash
# Solo texto muy confiable (menos falsos positivos)
curl -X POST "http://localhost:8005/ocr/paddle-trocr" \
  -F "file=@imagen.jpg" \
  -F "min_confidence=0.8"

# Incluir más texto (puede tener errores)
curl -X POST "http://localhost:8005/ocr/paddle-trocr" \
  -F "file=@imagen.jpg" \
  -F "min_confidence=0.3"
```

### Optimizar Velocidad vs Calidad

```bash
# Máxima velocidad (sin mejora)
curl -X POST "http://localhost:8005/ocr/paddle-trocr" \
  -F "file=@imagen.jpg" \
  -F "enhance_method=opencv"

# Máxima calidad (más lento)
curl -X POST "http://localhost:8005/ocr/paddle-trocr" \
  -F "file=@imagen.jpg" \
  -F "use_realesrgan=true" \
  -F "min_confidence=0.7"
```

---

## 📈 Mejores Prácticas

### ✅ Recomendaciones

1. **Para documentos escaneados**:
   ```bash
   curl -X POST "http://localhost:8005/ocr/paddle-trocr" \
     -F "file=@scan.jpg" \
     -F "use_realesrgan=true"
   ```

2. **Para facturas/recibos**:
   ```bash
   curl -X POST "http://localhost:8005/ocr/ppstructure" \
     -F "file=@factura.jpg"
   ```

3. **Para texto de calidad con múltiples líneas**:
   ```bash
   curl -X POST "http://localhost:8005/trocr-enhanced" \
     -F "file=@documento.jpg" \
     -F "aggressive_preprocess=true"
   ```

4. **Para velocidad (procesamiento en lote)**:
   ```bash
   for img in *.jpg; do
     curl -X POST "http://localhost:8005/ocr" \
       -F "file=@$img" >> results.txt
   done
   ```

### ❌ Errores Comunes

| Error | Causa | Solución |
|-------|-------|----------|
| `regions_detected: 0` | Imagen muy borrosa/oscura | Usar `use_realesrgan=true` |
| `confidence: 0.3` | Texto difícil de leer | Ajustar `min_confidence=0.3` |
| `timeout` | Imagen muy grande | Redimensionar antes de enviar |
| `No se detectaron líneas` | Imagen invertida | Usar `aggressive_preprocess=true` |

---

## 🆚 Comparación con Otros Endpoints

| Endpoint | Tecnología | Velocidad | Precisión | Casos de Uso |
|----------|-----------|-----------|-----------|--------------|
| `/ocr` | Paddle solo | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | Básico, rápido |
| `/tr-ocr` | TrOCR solo | ⭐⭐⭐⭐ | ⭐⭐⭐ | Una línea |
| `/trocr-enhanced` | TrOCR + líneas | ⭐⭐⭐ | ⭐⭐⭐⭐ | Multi-línea |
| `/ocr/paddle-trocr` | Paddle+TrOCR | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | **Máxima precisión** |
| `/ocr/ppstructure` | PP-Structure | ⭐⭐ | ⭐⭐⭐⭐ | **Tablas/layout** |
| `/ocr/enhanced` | RealESRGAN+Paddle | ⭐⭐ | ⭐⭐⭐⭐ | Baja calidad |

---

## 📞 Soporte

Para más información sobre los modelos:
- **PaddleOCR**: https://github.com/PaddlePaddle/PaddleOCR
- **TrOCR**: https://huggingface.co/microsoft/trocr-base-printed
- **Real-ESRGAN**: https://github.com/xinntao/Real-ESRGAN
- **PP-Structure**: https://github.com/PaddlePaddle/PaddleOCR/blob/main/ppstructure/README.md
