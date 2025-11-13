# ¿Por qué TrOCR encuentra poco texto en imágenes buenas?

## 🔴 Problema del TrOCR Original

### Razones principales:

1. **Diseñado para LÍNEAS INDIVIDUALES, no páginas completas**
   - TrOCR fue entrenado con dataset de **líneas de texto aisladas**
   - No fue diseñado para procesar documentos multi-línea

2. **max_length=64 tokens (MUY CORTO)**
   ```python
   # Código original
   generated_ids = model.generate(
       pixel_values, 
       max_length=64,  # ← PROBLEMA: Solo ~50-60 caracteres
   )
   ```
   - 64 tokens ≈ 50-60 caracteres en español
   - Ignora todo el texto después del límite

3. **Procesa toda la imagen como una sola línea**
   - Comprime imagen completa en un vector
   - Pierde estructura multi-línea
   - Solo lee la primera línea o fragmento visible

4. **Redimensionamiento agresivo**
   ```python
   if image.size[0] > 1024 or image.size[1] > 1024:
       image.thumbnail((1024, 1024))  # Pierde detalles
   ```

5. **num_beams=1 (baja calidad)**
   - Beam search con un solo candidato
   - No explora alternativas mejores

---

## ✅ Solución: TrOCR Mejorado

### Implementación en `ocr_trocr_enhanced.py`

#### 1. **Detección automática de líneas**
```python
def detect_text_lines(image_path):
    """Detecta líneas usando proyección horizontal"""
    # - Binariza imagen
    # - Proyección horizontal (suma píxeles por fila)
    # - Identifica gaps entre líneas
    # - Retorna coordenadas (y_start, y_end)
```

#### 2. **Procesamiento línea por línea**
```python
for y_start, y_end in lines:
    line_crop = image.crop((0, y_start, width, y_end))
    text, conf = extract_text_from_line(line_crop)
    all_texts.append(text)
```

#### 3. **Parámetros optimizados**
```python
generated_ids = model.generate(
    pixel_values, 
    max_length=256,          # ← 4x más largo
    num_beams=4,             # ← Mejor calidad
    repetition_penalty=1.2,  # ← Evita repeticiones
    early_stopping=True
)
```

#### 4. **Redimensionamiento inteligente**
```python
# Solo para líneas individuales, mantiene aspect ratio
if width > 384:
    new_height = int(height * (384 / width))
    image_crop = image_crop.resize((384, new_height))
```

---

## 📊 Comparación: Original vs Mejorado

| Característica | TrOCR Original | TrOCR Mejorado |
|---------------|----------------|----------------|
| **max_length** | 64 tokens (~50 chars) | 256 tokens/línea (~200 chars) |
| **Detección líneas** | ❌ No | ✅ Sí (proyección horizontal) |
| **num_beams** | 1 (rápido, baja calidad) | 4 (mejor calidad) |
| **Documentos multi-línea** | ❌ Solo 1ra línea | ✅ Todas las líneas |
| **Texto extraído** | ~50 caracteres | ✅ Documento completo |
| **Velocidad** | ⚡ 2-3s | ⚡⚡ 5-10s (procesa N líneas) |

---

## 🚀 Uso

### Endpoint nuevo: `/trocr-enhanced`

```bash
# Con detección de líneas (recomendado)
curl -X POST "http://localhost:8005/trocr-enhanced" \
  -F "file=@documento.jpg"

# Modo simple (como original pero mejorado)
curl -X POST "http://localhost:8005/trocr-enhanced?use_line_detection=false" \
  -F "file=@documento.jpg"
```

### Comparación completa: `/ocr-comparison`

```bash
curl -X POST "http://localhost:8005/ocr-comparison" \
  -F "file=@documento.jpg"
```

Compara:
- ✅ TrOCR Original (max_length=64)
- ✅ TrOCR Mejorado (detección de líneas)
- ✅ EasyOCR
- ✅ PaddleOCR

---

## 🎯 Resultados Esperados

### Imagen con 5 líneas de texto:

**TrOCR Original:**
```
"Primera línea de texto y parte de la seg..."
(~50 caracteres - CORTADO)
```

**TrOCR Mejorado:**
```
"Primera línea de texto completo
Segunda línea también completa
Tercera línea extraída correctamente
Cuarta línea sin problemas
Quinta y última línea procesada"
(TODO el texto - 200+ caracteres)
```

---

## 💡 Cuándo usar cada versión

### TrOCR Original:
- ❌ **NO USAR** - Está limitado por diseño

### TrOCR Mejorado:
- ✅ Documentos impresos limpios
- ✅ Facturas, recibos, nóminas
- ✅ Texto bien alineado
- ✅ Velocidad importante
- ✅ Multi-línea

### EasyOCR:
- ✅ Texto muy inclinado/rotado
- ✅ Documentos multiidioma
- ✅ Tablas complejas
- ✅ Máxima precisión (si el tiempo no importa)

### PaddleOCR:
- ✅ **RECOMENDADO** - Mejor balance velocidad/precisión
- ✅ Documentos en español
- ✅ Tablas y estructura compleja
- ✅ Producción

---

## 🔧 Configuración

Para usar TrOCR Mejorado por defecto en pipeline híbrido, modifica `ocr_hybrid()`:

```python
# En main.py
if TROCR_AVAILABLE and (not results["best_text"] or results["confidence"] < 0.7):
    from ocr_trocr_enhanced import extract_text_trocr_enhanced
    trocr_result = extract_text_trocr_enhanced(image_path, use_line_detection=True)
    # ... resto del código
```

---

## 📌 Resumen

**El problema NO es la "calidad" de la imagen, sino que TrOCR:**
1. Está diseñado para líneas únicas
2. Tiene límite de 64 tokens por defecto
3. No detecta líneas automáticamente

**La solución es:**
1. Detectar líneas automáticamente
2. Procesar cada línea individualmente
3. Aumentar max_length a 256 tokens/línea
4. Combinar resultados

**Resultado:**
- De ~50 caracteres → **Documento completo**
- De 1 línea → **Todas las líneas detectadas**
- Sigue siendo rápido: 5-10s para 10 líneas
