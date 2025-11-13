#!/usr/bin/env python3
"""
Script de ejemplo para usar el endpoint /table-detect-preview
Detecta celdas de tabla y devuelve la imagen con las celdas marcadas
"""

import requests
import sys
from pathlib import Path

def test_table_preview(image_path: str, output_path: str = None):
    """
    Envía una imagen al endpoint de preview de tabla y guarda el resultado
    
    Args:
        image_path: Ruta a la imagen con tabla
        output_path: Ruta donde guardar la imagen procesada (opcional)
    """
    url = "http://localhost:8080/table-detect-preview"
    
    # Verificar que el archivo existe
    if not Path(image_path).exists():
        print(f"❌ Error: El archivo no existe: {image_path}")
        return False
    
    print(f"📸 Enviando imagen: {image_path}")
    
    # Preparar archivo para upload
    with open(image_path, 'rb') as f:
        files = {'file': (Path(image_path).name, f, 'image/jpeg')}
        
        # Hacer request
        try:
            response = requests.post(url, files=files)
            
            if response.status_code == 200:
                # Obtener número de celdas detectadas del header
                cells_detected = response.headers.get('X-Cells-Detected', 'N/A')
                print(f"✅ Procesamiento exitoso!")
                print(f"📊 Celdas detectadas: {cells_detected}")
                print(f"📏 Tamaño de respuesta: {len(response.content)} bytes")
                
                # Guardar imagen
                if output_path is None:
                    output_path = f"table_preview_{Path(image_path).stem}.jpg"
                
                with open(output_path, 'wb') as out_file:
                    out_file.write(response.content)
                
                print(f"💾 Imagen guardada en: {output_path}")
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
        print(f"Uso: {sys.argv[0]} <ruta_imagen> [ruta_salida]")
        sys.exit(1)
    
    image_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    
    success = test_table_preview(image_path, output_path)
    sys.exit(0 if success else 1)
