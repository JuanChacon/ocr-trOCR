#!/bin/bash

# Script para descargar modelos de RealESRGAN

echo "📦 Descargando modelos de RealESRGAN..."

# Crear directorio para modelos
mkdir -p /app/realesrgan_models

# Descargar RealESRGAN_x2plus (optimizado para texto)
echo "⬇️  Descargando RealESRGAN_x2plus.pth..."
wget -q --show-progress \
    https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth \
    -O /app/realesrgan_models/RealESRGAN_x2plus.pth

# Verificar descarga
if [ -f "/app/realesrgan_models/RealESRGAN_x2plus.pth" ]; then
    echo "✅ RealESRGAN_x2plus.pth descargado correctamente"
    ls -lh /app/realesrgan_models/RealESRGAN_x2plus.pth
else
    echo "❌ Error descargando RealESRGAN_x2plus.pth"
    exit 1
fi

echo "✅ Modelos de RealESRGAN descargados"
