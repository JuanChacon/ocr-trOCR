# 📊 Endpoint de Preview de Detección de Tablas

## Nuevo Endpoint: `/table-detect-preview`

Este endpoint devuelve la imagen procesada con las celdas de tabla detectadas marcadas visualmente, permitiendo validar el resultado de la detección antes de hacer OCR completo.

### 🎯 Características

- ✅ Detecta y marca visualmente las celdas de una tabla
- ✅ Numera cada celda detectada
- ✅ Muestra el total de celdas en la parte superior de la imagen
- ✅ Devuelve la imagen en formato JPEG
- ✅ Incluye headers con información de las celdas detectadas

### 📡 Uso del Endpoint

#### Método: `POST`
**URL:** `http://localhost:8080/table-detect-preview`

**Content-Type:** `multipart/form-data`

**Parámetros:**
- `file` (required): Archivo de imagen (JPG, PNG, etc.)

**Respuesta:**
- **Content-Type:** `image/jpeg`
- **Headers:**
  - `X-Cells-Detected`: Número de celdas detectadas
  - `Content-Disposition`: Nombre del archivo de salida

### 💡 Ejemplos de Uso

#### 1. Usando cURL

```bash
# Guardar imagen procesada
curl -X POST "http://localhost:8080/table-detect-preview" \
  -F "file=@tabla.jpg" \
  --output tabla_preview.jpg

# Ver headers
curl -X POST "http://localhost:8080/table-detect-preview" \
  -F "file=@tabla.jpg" \
  -I
```

#### 2. Usando el script Bash

```bash
# Usar script proporcionado
./test_table_preview.sh /ruta/a/tu/imagen.jpg
```

#### 3. Usando el script Python

```python
# Usar script proporcionado
./test_table_preview.py /ruta/a/tu/imagen.jpg

# O con ruta de salida personalizada
./test_table_preview.py /ruta/a/tu/imagen.jpg salida_personalizada.jpg
```

#### 4. Usando Python (requests)

```python
import requests

# Enviar imagen
with open('tabla.jpg', 'rb') as f:
    files = {'file': f}
    response = requests.post(
        'http://localhost:8080/table-detect-preview',
        files=files
    )

# Verificar éxito
if response.status_code == 200:
    # Obtener número de celdas del header
    cells = response.headers.get('X-Cells-Detected')
    print(f"Celdas detectadas: {cells}")
    
    # Guardar imagen
    with open('preview.jpg', 'wb') as out:
        out.write(response.content)
```

#### 5. Usando JavaScript/Fetch

```javascript
const formData = new FormData();
formData.append('file', fileInput.files[0]);

fetch('http://localhost:8080/table-detect-preview', {
    method: 'POST',
    body: formData
})
.then(response => {
    const cells = response.headers.get('X-Cells-Detected');
    console.log(`Celdas detectadas: ${cells}`);
    return response.blob();
})
.then(blob => {
    // Mostrar imagen en el navegador
    const url = URL.createObjectURL(blob);
    document.getElementById('preview').src = url;
});
```

### 🔄 Flujo de Trabajo Recomendado

1. **Preview:** Usa `/table-detect-preview` para validar la detección
   - Verifica que todas las celdas estén detectadas
   - Asegúrate de que los bordes sean correctos
   
2. **OCR Completo:** Si el preview es satisfactorio, usa `/table-ocr`
   - Obtiene el texto de cada celda
   - Aplica refinamiento con IA (Phi-3)

### 📊 Visualización

La imagen devuelta incluye:

- **Rectángulos verdes** alrededor de cada celda detectada
- **Números** (#1, #2, #3...) identificando cada celda
- **Contador rojo** en la parte superior indicando el total de celdas

### ⚙️ Procesamiento Interno

1. Recibe la imagen
2. Aplica `enhance_image()` para mejorar calidad
3. Usa `detect_table_structure()` para detectar celdas
4. Dibuja rectángulos y etiquetas con OpenCV
5. Devuelve imagen procesada en formato JPEG

### 🛠️ Requisitos

- OpenCV (`cv2`) debe estar disponible
- El servidor debe estar corriendo en puerto 8080

### 📝 Códigos de Estado HTTP

- `200 OK`: Imagen procesada exitosamente
- `400 Bad Request`: El archivo no es una imagen
- `503 Service Unavailable`: OpenCV no disponible
- `500 Internal Server Error`: Error al procesar la imagen

### 🔍 Endpoints Relacionados

- `/table-ocr` - OCR completo de tabla con extracción de texto
- `/ocr` - OCR básico sin detección de tabla
- `/ocr-multi` - OCR híbrido con múltiples modelos
- `/ocr-phi3` - OCR con refinamiento IA

### 💾 Archivos de Ayuda

- `test_table_preview.sh` - Script Bash para probar el endpoint
- `test_table_preview.py` - Script Python para probar el endpoint

---

**Última actualización:** 2025-11-12
