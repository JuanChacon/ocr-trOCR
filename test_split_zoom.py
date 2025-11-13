#!/usr/bin/env python3
"""
Script de ejemplo para usar el endpoint /image-split-zoom V2
Corta la imagen horizontalmente y aplica técnicas avanzadas de mejora para OCR
"""

import requests
import sys
from pathlib import Path

def test_split_zoom(image_path: str, 
                    enhance_mode: str = "advanced",
                    apply_skew: bool = True,
                    upscale: int = 2,
                    output_path: str = None):
    """
    Envía una imagen al endpoint de split-zoom V2 y guarda el resultado
    
    Args:
        image_path: Ruta a la imagen a procesar
        enhance_mode: Modo de mejora ('advanced', 'basic', 'inverted')
        apply_skew: Aplicar corrección de inclinación (True/False)
        upscale: Factor de upscaling (2 o 3 recomendado)
        output_path: Ruta donde guardar la imagen procesada (opcional)
    """
    url = f"http://localhost:8080/image-split-zoom?enhance_mode={enhance_mode}&apply_skew_correction={apply_skew}&upscale_factor={upscale}"
    
    # Verificar que el archivo existe
    if not Path(image_path).exists():
        print(f"❌ Error: El archivo no existe: {image_path}")
        return False
    
    print(f"📸 Enviando imagen: {image_path}")
    print(f"🎨 Modo de mejora: {enhance_mode}")
    print(f"🔧 Corrección skew: {apply_skew}")
    print(f"📈 Factor upscaling: {upscale}x")
    
    # Preparar archivo para upload
    with open(image_path, 'rb') as f:
        files = {'file': (Path(image_path).name, f, 'image/jpeg')}
        
        # Hacer request
        try:
            response = requests.post(url, files=files)
            
            if response.status_code == 200:
                # Obtener información del header
                original_dims = response.headers.get('X-Original-Dimensions', 'N/A')
                output_dims = response.headers.get('X-Output-Dimensions', 'N/A')
                zoom = response.headers.get('X-Zoom-Factor', 'N/A')
                
                print(f"✅ Procesamiento exitoso!")
                print(f"📐 Dimensiones originales: {original_dims}")
                print(f"🔍 Zoom aplicado: {zoom}x")
                print(f"📏 Dimensiones salida: {output_dims}")
                print(f"💾 Tamaño de respuesta: {len(response.content)} bytes")
                
                # Guardar imagen
                if output_path is None:
                    output_path = f"split_{enhance_mode}_{Path(image_path).stem}.jpg"
                
                with open(output_path, 'wb') as out_file:
                    out_file.write(response.content)
                
                print(f"💾 Imagen guardada en: {output_path}")
                print("")
                print("Para ver la imagen:")
                print(f"  xdg-open {output_path}    # Linux")
                print(f"  open {output_path}        # macOS")
                return True
            
            else:
                print(f"❌ Error: Status {response.status_code}")
                print(f"Detalle: {response.text}")
                return False
                
        except requests.exceptions.ConnectionError:
            print("❌ Error: No se pudo conectar al servidor")
            print("   Asegúrate de que el servicio esté corriendo en http://localhost:8080")
            return False
        except Exception as e:
            print(f"❌ Error inesperado: {e}")
            return False


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("❌ Error: Debes proporcionar la ruta de una imagen")
        print(f"Uso: {sys.argv[0]} <ruta_imagen> [enhance_mode] [apply_skew] [upscale] [ruta_salida]")
        print("")
        print("Modos de mejora:")
        print("  advanced  - Pipeline completo con todas las técnicas (default)")
        print("  basic     - Solo CLAHE y análisis de calidad")
        print("  inverted  - Solo inversión de imagen")
        print("")
        print("Ejemplos:")
        print(f"  {sys.argv[0]} tabla.jpg")
        print(f"  {sys.argv[0]} tabla.jpg advanced")
        print(f"  {sys.argv[0]} tabla.jpg advanced True 3")
        print(f"  {sys.argv[0]} tabla.jpg inverted False 2 resultado.jpg")
        sys.exit(1)
    
    image_path = sys.argv[1]
    enhance_mode = sys.argv[2] if len(sys.argv) > 2 else "advanced"
    apply_skew = sys.argv[3].lower() == "true" if len(sys.argv) > 3 else True
    upscale = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    output_path = sys.argv[5] if len(sys.argv) > 5 else None
    
    success = test_split_zoom(image_path, enhance_mode, apply_skew, upscale, output_path)
    sys.exit(0 if success else 1)
