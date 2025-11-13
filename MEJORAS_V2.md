# Mejoras V2 - Endpoint /image-split-zoom

## 🎯 Resumen

Se actualizó el endpoint `/image-split-zoom` con técnicas **probadas** del proyecto `image-ocr-api` que mejoran significativamente la calidad de OCR sin causar borrosidad.

## 🔑 Técnicas Clave Implementadas

### 1. **Corrección de Inclinación (Skew Correction)**
- Detecta y corrige ángulos de inclinación usando Hough Lines
- Solo corrige si el ángulo es > 0.5°
- Esencial para documentos escaneados o fotografiados

### 2. **Análisis de Calidad Adaptativo**
- Analiza contraste, brillo y nitidez
- Aplica mejoras personalizadas según la calidad detectada
- CLAHE adaptativo según el nivel de contraste

### 3. **Upscaling Inteligente**
- Upscaling 2x-3x **ANTES** de procesamiento (no después)
- Usa interpolación INTER_CUBIC para mejor calidad
- Diferente al zoom directo que causaba borrosidad

### 4. **Pipeline de Mejora Completo**
```
Imagen Original
    ↓
Corrección de Skew (opcional)
    ↓
Análisis de Calidad
    ↓
Upscaling 2x-3x
    ↓
Denoising (fastNlMeansDenoising)
    ↓
CLAHE (clipLimit=3.0)
    ↓
Sharpening Agresivo
    ↓
Ajuste Brillo/Contraste
    ↓
Binarización Adaptativa (Sauvola/Otsu)
    ↓
Morphological Closing
    ↓
Imagen Mejorada
```

### 5. **Inversión de Imagen (Técnica Clave)**
- `inverted = 255 - gray_image`
- Mejora significativamente la detección de texto en ciertos casos
- Especialmente útil para texto oscuro sobre fondo claro

## 📊 Modos Disponibles

### `advanced` (Recomendado)
Pipeline completo con todas las técnicas. Devuelve imagen con dos versiones lado a lado:
- **ENHANCED**: Imagen mejorada con upscaling + binarización
- **INVERTED**: Versión invertida para mejor OCR

### `inverted`
Solo aplica inversión de colores (técnica clave para OCR)

### `basic`
Solo análisis de calidad + CLAHE (modo más rápido)

## 🚀 Uso

### Endpoint HTTP
```bash
POST http://localhost:8080/image-split-zoom

Parámetros query:
- enhance_mode: "advanced" | "basic" | "inverted" (default: "advanced")
- apply_skew_correction: true | false (default: true)
- upscale_factor: 2 | 3 (default: 2)

Body:
- file: imagen a procesar (multipart/form-data)
```

### Bash
```bash
# Modo avanzado (recomendado)
./test_split_zoom_v2.sh tabla.jpg

# Modo inverted (rápido, solo inversión)
./test_split_zoom_v2.sh tabla.jpg inverted

# Modo avanzado sin skew correction
./test_split_zoom_v2.sh tabla.jpg advanced false

# Modo avanzado con upscaling 3x
./test_split_zoom_v2.sh tabla.jpg advanced true 3
```

### Python
```python
import requests

url = "http://localhost:8080/image-split-zoom"
params = {
    "enhance_mode": "advanced",
    "apply_skew_correction": True,
    "upscale_factor": 2
}

with open("tabla.jpg", "rb") as f:
    files = {"file": f}
    response = requests.post(url, params=params, files=files)

with open("resultado.jpg", "wb") as out:
    out.write(response.content)
```

## 📈 Resultados Esperados

### ✅ Mejoras vs Versión Anterior

| Aspecto | Versión Anterior | Versión V2 |
|---------|------------------|------------|
| **Borrosidad** | Zoom directo causaba blur | Upscaling + binarización sin blur |
| **Inclinación** | No corregía | Detección y corrección automática |
| **Calidad Adaptativa** | Fija | Analiza y adapta según imagen |
| **Inversión** | No disponible | Técnica clave implementada |
| **Binarización** | Simple | Adaptativa (Sauvola/Otsu) |

### 🎨 Visualización

El modo `advanced` devuelve:
```
┌─────────────────────┬───┬─────────────────────┐
│     ENHANCED        │ │ │     INVERTED        │
│  (upscale+binary)   │ │ │  (255-gray)         │
│                     │ │ │                     │
│    PARTE SUPERIOR   │ │ │                     │
└─────────────────────┴───┴─────────────────────┘
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
┌─────────────────────┬───┬─────────────────────┐
│     ENHANCED        │ │ │     INVERTED        │
│                     │ │ │                     │
│    PARTE INFERIOR   │ │ │                     │
└─────────────────────┴───┴─────────────────────┘
```

## 🔧 Arquitectura

### Nuevos Archivos
- `app/image_enhance_v2.py`: Funciones de mejora avanzadas
- `test_split_zoom_v2.sh`: Script de prueba bash
- `test_split_zoom.py`: Script de prueba Python (actualizado)

### Funciones Principales

```python
# En image_enhance_v2.py

analyze_image_quality(image) -> Dict
# Analiza contraste, brillo, necesita_mejora

detect_and_correct_skew(image) -> np.ndarray
# Detecta y corrige inclinación usando Hough Lines

enhance_for_ocr_advanced(image, upscale_factor) -> np.ndarray
# Pipeline completo: upscale → denoise → CLAHE → sharpen → binarize

invert_image_for_ocr(image) -> np.ndarray
# Técnica clave: 255 - gray_image

process_image_complete_pipeline(image, apply_skew, upscale) -> Tuple
# Pipeline completo, devuelve (enhanced, inverted)
```

## 📚 Referencias

Basado en técnicas probadas del proyecto `/home/juan/apps/python/image-ocr-api`:

1. **Endpoint `/improve-salud-cuu-payment`** (línea 10136)
   - Corrección de skew
   - Análisis de calidad
   - Upscaling inteligente

2. **Función `detect_and_enhance_headers_colored`** (línea 8625)
   - Inversión de imagen para OCR
   - Fuzzy matching de keywords

3. **Función `detect_salud_tables_by_keywords`** (línea 9044)
   - Upscaling 2x-3x antes de OCR
   - Denoising + CLAHE + Sharpening
   - Binarización Sauvola/Otsu

## 🎓 Lecciones Aprendidas

1. **Zoom directo NO funciona** - Amplifica artefactos de baja resolución
2. **Upscaling + Binarización SÍ funciona** - Mejora antes de procesar
3. **Inversión de imagen es clave** - `255 - gray` mejora OCR significativamente
4. **Corrección de skew es esencial** - Documentos inclinados reducen precisión
5. **Calidad adaptativa > Fija** - Analizar primero, procesar después

## 🚦 Próximos Pasos

- [ ] Implementar detección de tablas por keywords (de referencia)
- [ ] Agregar soporte para imagen de referencia
- [ ] Integrar zoom selectivo por región (tabla 1: 2x, tabla 2: 1.5x)
- [ ] Optimizar parámetros de binarización Sauvola

## 📝 Notas

- La versión anterior de main.py está respaldada en `app/main_backup.py`
- Endpoint compatible con versión anterior (parámetro `enhance_mode="basic"`)
- Scikit-image opcional (para binarización Sauvola, fallback a Otsu)
