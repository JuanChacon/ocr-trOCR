# 🚀 Modelos OCR Mejorados - Guía de Uso

## Nuevos Modelos Disponibles

### 1. **Sistema Híbrido Multi-Modelo** (Recomendado)
**Endpoint**: `POST /ocr-multi`

El nuevo sistema híbrido combina múltiples modelos OCR para maximizar la precisión:

#### Modelos PaddleOCR:
- **PaddleOCR Inglés**: Optimizado para texto en inglés
- **PaddleOCR Español**: Específicamente entrenado para español
- **PaddleOCR Multiidioma**: Modelo latino para múltiples idiomas

#### Modelo EasyOCR:
- **EasyOCR**: Modelo alternativo con buena precisión para español e inglés

### 2. **Algoritmo de Selección Inteligente**

El sistema evalúa automáticamente cada modelo y selecciona el mejor resultado basado en:

- **Confianza del modelo** (40% peso)
- **Longitud del texto extraído** (20% peso)
- **Número de líneas detectadas** (20% peso)
- **Preferencia del modelo** (20% peso)

#### Orden de preferencia:
1. PaddleOCR Español
2. PaddleOCR Multiidioma
3. EasyOCR
4. PaddleOCR Inglés

## Configuraciones Mejoradas

### PaddleOCR Optimizado:
```python
PaddleOCR(
    use_angle_cls=True,        # Corrección automática de ángulo
    det=True,                  # Detección de texto
    rec=True,                  # Reconocimiento de caracteres
    cls=True,                  # Clasificación de orientación
    use_dilation=True,         # Mejora detección de texto pequeño
    det_db_thresh=0.3,         # Umbral más sensible
    det_db_box_thresh=0.5      # Optimizado para precisión
)
```

### EasyOCR Configurado:
```python
easyocr.Reader(
    ['en', 'es'],              # Soporte para inglés y español
    paragraph=True,            # Agrupa texto en párrafos
    width_ths=0.7,            # Umbral para agrupar texto
    height_ths=0.7            # Optimizado para líneas
)
```

## Respuesta del Endpoint `/ocr-multi`

```json
{
  "success": true,
  "text": "Texto extraído por el mejor modelo",
  "confidence": 0.89,
  "model_used": "PaddleOCR-Español",
  "lines_detected": 15,
  "all_results": [
    {
      "model": "PaddleOCR-Español",
      "text": "...",
      "confidence": 0.89,
      "lines_count": 15
    },
    {
      "model": "EasyOCR", 
      "text": "...",
      "confidence": 0.82,
      "lines_count": 12
    }
  ],
  "processing_time": 28.5,
  "ocr_time": 25.2
}
```

## Ventajas del Nuevo Sistema

### ✅ Mejora de Precisión
- **Múltiples modelos** aumentan las posibilidades de éxito
- **Selección automática** del mejor resultado
- **Filtrado de confianza** elimina texto de baja calidad

### ✅ Robustez
- **Fallback automático** si un modelo falla
- **Configuraciones optimizadas** para diferentes tipos de texto
- **Manejo de errores** mejorado

### ✅ Análisis Detallado
- **Comparación de resultados** de todos los modelos
- **Métricas de confianza** para cada modelo
- **Tiempo de procesamiento** detallado

## Recomendaciones de Uso

### Para documentos en español:
```bash
curl -X POST "http://localhost:8080/ocr-multi" \
     -F "file=@documento.png"
```

### Para documentos mixtos (español/inglés):
El sistema automáticamente probará todos los modelos y seleccionará el mejor.

### Para documentos con texto pequeño:
Los nuevos parámetros `use_dilation=True` y umbrales optimizados mejoran la detección.

### Para documentos rotados:
`use_angle_cls=True` permite corrección automática de orientación.

## Comparación de Endpoints

| Endpoint | Modelos | Tiempo | Precisión | Uso Recomendado |
|----------|---------|--------|-----------|-----------------|
| `/ocr` | PaddleOCR + TrOCR | ~30s | Media | Uso general |
| `/ocr-multi` | 4 modelos + selección | ~25s | Alta | **Máxima precisión** |

## Troubleshooting

### Si un modelo falla:
- El sistema automáticamente usa los modelos disponibles
- Revisa los logs para ver qué modelos se inicializaron correctamente

### Para texto muy pequeño:
- Aumenta la resolución de la imagen antes de enviarla
- El parámetro `zoom` sigue siendo útil para preprocesamiento

### Para mejores resultados:
1. **Imágenes claras**: Evita imágenes borrosas
2. **Alto contraste**: Texto oscuro sobre fondo claro
3. **Orientación correcta**: El sistema corrige automáticamente, pero es mejor enviar orientado
4. **Resolución adecuada**: Al menos 300 DPI para texto pequeño