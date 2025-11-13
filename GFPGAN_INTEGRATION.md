# GFPGAN Integration - Documentación

## 📋 Descripción

GFPGAN (Generative Facial Prior Generative Adversarial Network) ha sido integrado en el sistema OCR para mejorar la calidad de imágenes degradadas, borrosas o de baja resolución antes del procesamiento OCR.

## 🎯 Características

- **Upscaling Inteligente**: Aumenta la resolución de imágenes 2x-4x
- **Restauración de Calidad**: Mejora imágenes degradadas usando GANs
- **Denoising**: Elimina ruido de imágenes
- **Sharpening**: Mejora la nitidez
- **CLAHE**: Mejora automática de contraste
- **Modo Fallback**: Si GFPGAN no está disponible, usa técnicas tradicionales

## 🐳 Docker Setup

### Servicio GFPGAN

El servicio corre en el puerto **8081** (separado del servicio OCR principal en 8080):

```yaml
ocr-gfpgan:
  build:
    context: .
    dockerfile: Dockerfile.gfpgan
  ports:
    - "8081:8080"
  deploy:
    resources:
      limits:
        memory: 6144m  # 6GB para GFPGAN
```

### Build y Ejecución

```bash
# Construir la imagen GFPGAN
docker compose build ocr-gfpgan

# Iniciar el servicio
docker compose up -d ocr-gfpgan

# Ver logs
docker compose logs -f ocr-gfpgan
```

## 🔌 API Endpoints

### POST /image/enhance

Mejora la calidad de una imagen usando GFPGAN o técnicas tradicionales.

#### Parámetros

| Parámetro | Tipo | Default | Descripción |
|-----------|------|---------|-------------|
| `file` | UploadFile | - | **Requerido**. Archivo de imagen a mejorar |
| `upscale` | int | 2 | Factor de upscaling (1-4) |
| `use_gfpgan` | bool | true | Usar GFPGAN si está disponible |
| `weight` | float | 0.5 | Peso de mezcla con original (0.0-1.0) |
| `denoise` | bool | true | Aplicar denoising |
| `sharpen` | bool | true | Aplicar sharpening |

#### Ejemplo con curl

```bash
# Mejora básica con GFPGAN (2x upscale)
curl -X POST "http://localhost:8081/image/enhance" \
  -F "file=@imagen.png" \
  -o "imagen_mejorada.png"

# Mejora 4x con GFPGAN y peso alto
curl -X POST "http://localhost:8081/image/enhance?upscale=4&weight=0.7" \
  -F "file=@imagen.png" \
  -o "imagen_4x.png"

# Mejora solo con técnicas tradicionales
curl -X POST "http://localhost:8081/image/enhance?use_gfpgan=false&upscale=3" \
  -F "file=@imagen.png" \
  -o "imagen_tradicional.png"

# Mejora con denoising y sharpening intenso
curl -X POST "http://localhost:8081/image/enhance?denoise=true&sharpen=true" \
  -F "file=@imagen_ruidosa.png" \
  -o "imagen_limpia.png"
```

#### Ejemplo con Python

```python
import requests

url = "http://localhost:8081/image/enhance"

with open("imagen.png", "rb") as f:
    files = {"file": f}
    params = {
        "upscale": 2,
        "use_gfpgan": True,
        "weight": 0.5,
        "denoise": True,
        "sharpen": True
    }
    
    response = requests.post(url, files=files, params=params)
    
    if response.status_code == 200:
        with open("imagen_mejorada.png", "wb") as out:
            out.write(response.content)
        print("✅ Imagen mejorada guardada")
    else:
        print(f"❌ Error: {response.status_code}")
```

#### Response Headers

La respuesta incluye headers informativos:

```
Content-Type: image/png
Content-Disposition: inline; filename=enhanced_imagen.png
X-Enhancement-Method: GFPGAN | Traditional
X-Upscale-Factor: 2
X-Success: true
```

### GET /health

Verifica el estado del servicio y disponibilidad de GFPGAN.

```bash
curl http://localhost:8081/health
```

Response:
```json
{
  "status": "healthy",
  "engines": {
    "paddleocr": true,
    "paddleocr_multi": true,
    "trocr": true,
    "preprocessing": true
  },
  "llm_models": {
    "phi3": true,
    "llama": false,
    "ollama_host": "http://ollama:11434"
  },
  "image_enhancement": {
    "gfpgan": true
  }
}
```

## 🧪 Testing

### Script de Prueba Automático

```bash
# Ejecutar todas las pruebas
./test_gfpgan.sh
```

El script prueba:
1. Health check del servicio
2. Mejora con GFPGAN (2x, weight 0.5)
3. Mejora tradicional (sin GFPGAN)
4. Mejora máxima (4x upscale)

### Prueba Manual

```bash
# 1. Verificar que el servicio esté corriendo
docker compose ps ocr-gfpgan

# 2. Probar health endpoint
curl http://localhost:8081/health | jq

# 3. Mejorar una imagen
curl -X POST "http://localhost:8081/image/enhance?upscale=2" \
  -F "file=@./test.png" \
  -o "./test_enhanced.png"

# 4. Comparar tamaños
ls -lh test.png test_enhanced.png
```

## 📦 Modelos Incluidos

El Dockerfile descarga automáticamente estos modelos:

1. **GFPGANv1.4.pth** (348MB)
   - Modelo principal de restauración
   - https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth

2. **detection_Resnet50_Final.pth** (109MB)
   - Detector de caras
   - https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth

3. **parsing_parsenet.pth** (85MB)
   - Parser facial
   - https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth

**Total**: ~542MB de modelos

## ⚙️ Configuración Avanzada

### Ajustar Memoria

Si tienes problemas de memoria, edita `compose.yml`:

```yaml
deploy:
  resources:
    limits:
      memory: 8192m  # Aumentar a 8GB si es necesario
```

### Usar GPU

Para habilitar GPU en GFPGAN, edita `Dockerfile.gfpgan`:

```dockerfile
# Cambiar instalación de PyTorch
RUN pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121

# Y en el módulo gfpgan_enhancer.py cambiar:
device='cuda'  # En lugar de 'cpu'
```

Y en `compose.yml`:

```yaml
ocr-gfpgan:
  environment:
    - CUDA_VISIBLE_DEVICES=0
  deploy:
    resources:
      reservations:
        devices:
          - capabilities: [gpu]
```

## 🔧 Troubleshooting

### GFPGAN no disponible

Si el health endpoint muestra `"gfpgan": false`:

```bash
# 1. Verificar logs
docker compose logs ocr-gfpgan | grep -i gfpgan

# 2. Verificar que los modelos se descargaron
docker compose exec ocr-gfpgan ls -lh /app/gfpgan_models/

# 3. Reiniciar el servicio
docker compose restart ocr-gfpgan
```

### Error de memoria

```bash
# Aumentar límite de memoria en compose.yml
# Luego recrear el contenedor:
docker compose up -d --force-recreate ocr-gfpgan
```

### Modelos no se descargan

```bash
# Descargar manualmente en el contenedor
docker compose exec ocr-gfpgan bash
cd /app/gfpgan_models
wget https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth
```

## 📊 Casos de Uso

### 1. Pre-procesamiento para OCR

```bash
# Mejorar imagen antes de OCR
curl -X POST "http://localhost:8081/image/enhance?upscale=3" \
  -F "file=@documento_borroso.png" \
  -o "documento_mejorado.png"

# Luego usar para OCR
curl -X POST "http://localhost:8080/ocr/hybrid" \
  -F "file=@documento_mejorado.png"
```

### 2. Restaurar documentos antiguos

```bash
# Imagen degradada → GFPGAN → Upscaling 4x
curl -X POST "http://localhost:8081/image/enhance?upscale=4&weight=0.8&denoise=true" \
  -F "file=@documento_antiguo.jpg" \
  -o "documento_restaurado.png"
```

### 3. Limpiar imágenes con ruido

```bash
# Denoising intenso + sharpening
curl -X POST "http://localhost:8081/image/enhance?denoise=true&sharpen=true&use_gfpgan=false" \
  -F "file=@imagen_ruidosa.png" \
  -o "imagen_limpia.png"
```

## 🔗 Pipeline Completo OCR + GFPGAN

```python
import requests

# 1. Mejorar imagen con GFPGAN
enhance_url = "http://localhost:8081/image/enhance"
with open("tabla_borrosa.png", "rb") as f:
    enhanced = requests.post(
        enhance_url,
        files={"file": f},
        params={"upscale": 3, "weight": 0.6}
    )

# 2. Procesar con OCR avanzado
ocr_url = "http://localhost:8080/ocr/table-advanced"
result = requests.post(
    ocr_url,
    files={"file": ("tabla.png", enhanced.content)},
    params={"use_phi3": True}
)

print(result.json())
```

## 📝 Notas

- GFPGAN está optimizado para rostros pero funciona bien con documentos
- El parámetro `weight` controla cuánto se mezcla con la imagen original
- Para documentos, valores de weight entre 0.3-0.6 suelen dar mejores resultados
- El upscaling 4x puede tomar más tiempo pero da mejor calidad
- Si GFPGAN no está disponible, el sistema automáticamente usa técnicas tradicionales
