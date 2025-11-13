"""
Código del endpoint /image-split-zoom mejorado con técnicas probadas.
Para integrar en main.py
"""

# Agregar este import al inicio de main.py:
# from app.image_enhance_v2 import (
#     process_image_complete_pipeline,
#     enhance_for_ocr_advanced,
#     invert_image_for_ocr,
#     detect_and_correct_skew,
#     analyze_image_quality
# )

@app.post("/image-split-zoom")
async def image_split_zoom_endpoint(file: UploadFile = File(...), 
                                    enhance_mode: str = "advanced",
                                    apply_skew_correction: bool = True,
                                    upscale_factor: int = 2):
    """
    Endpoint mejorado que corta la imagen horizontalmente y aplica técnicas PROBADAS
    del proyecto image-ocr-api para mejorar calidad de OCR.
    
    Técnicas aplicadas:
    - Corrección de inclinación (skew)
    - Análisis de calidad adaptativo
    - Upscaling inteligente (2x-3x) ANTES de procesamiento
    - Denoising + CLAHE + Sharpening
    - Binarización adaptativa (Sauvola/Otsu)
    - Inversión de imagen para mejor OCR
    
    Args:
        file: Imagen a procesar
        enhance_mode: 'advanced' (pipeline completo), 'basic' (modo antiguo), 'inverted' (solo inversión)
        apply_skew_correction: Corregir inclinación de la imagen
        upscale_factor: Factor de upscaling (2 o 3 recomendado)
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")
    
    if not CV2_AVAILABLE:
        raise HTTPException(status_code=503, detail="OpenCV no disponible - endpoint deshabilitado")

    # Importar módulo de mejoras avanzadas
    from app.image_enhance_v2 import (
        process_image_complete_pipeline,
        enhance_for_ocr_advanced,
        invert_image_for_ocr,
        detect_and_correct_skew,
        analyze_image_quality
    )

    # Guardar archivo temporalmente
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        shutil.copyfileobj(file.file, tmp)
        temp_path = tmp.name

    try:
        # 🔹 Cargar imagen original
        img = cv2.imread(temp_path)
        if img is None:
            raise HTTPException(status_code=500, detail="Error al cargar la imagen")
        
        height, width = img.shape[:2]
        mid_height = height // 2
        
        print(f"📐 Dimensiones originales: {width}x{height}")
        print(f"✂️  Cortando en altura: {mid_height}")
        print(f"🎨 Modo de mejora: {enhance_mode}")
        print(f"🔧 Corrección skew: {apply_skew_correction}")
        print(f"📈 Factor upscaling: {upscale_factor}x")
        
        # 🔹 Cortar imagen en dos mitades horizontales
        top_half = img[0:mid_height, :]
        bottom_half = img[mid_height:, :]
        
        # 🔹 Función para procesar cada mitad
        def process_half(img_part, part_name):
            """Procesa una mitad de la imagen según el modo seleccionado"""
            
            if enhance_mode == "advanced":
                # PIPELINE COMPLETO - Técnicas probadas del proyecto de referencia
                print(f"\n{'='*60}")
                print(f"  Procesando {part_name} - MODO AVANZADO")
                print(f"{'='*60}")
                
                # Pipeline completo: skew correction + quality analysis + upscaling + binarization
                enhanced, inverted = process_image_complete_pipeline(
                    img_part,
                    apply_skew_correction=apply_skew_correction,
                    upscale_factor=upscale_factor
                )
                
                # Convertir a BGR para visualización
                if len(enhanced.shape) == 2:
                    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
                if len(inverted.shape) == 2:
                    inverted = cv2.cvtColor(inverted, cv2.COLOR_GRAY2BGR)
                
                # Combinar ambas versiones lado a lado para comparación
                # Redimensionar inverted para que coincida con enhanced
                if enhanced.shape != inverted.shape:
                    inverted_resized = cv2.resize(inverted, (enhanced.shape[1], enhanced.shape[0]))
                else:
                    inverted_resized = inverted
                
                # Crear división vertical
                divider = np.ones((enhanced.shape[0], 3, 3), dtype=np.uint8) * 255
                divider[:, :] = [0, 255, 255]  # Línea amarilla
                
                # Combinar: enhanced | divider | inverted
                combined = np.hstack([enhanced, divider, inverted_resized])
                
                # Agregar etiquetas
                cv2.putText(combined, "ENHANCED", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(combined, "INVERTED", (enhanced.shape[1] + 15, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
                
                return combined
                
            elif enhance_mode == "inverted":
                # Solo inversión (técnica clave para OCR)
                print(f"  🔄 {part_name}: Aplicando inversión de imagen...")
                
                # Convertir a escala de grises
                gray = cv2.cvtColor(img_part, cv2.COLOR_BGR2GRAY)
                
                # Invertir
                inverted = invert_image_for_ocr(gray)
                
                # Convertir de vuelta a BGR
                result = cv2.cvtColor(inverted, cv2.COLOR_GRAY2BGR)
                return result
                
            else:  # mode == "basic" o cualquier otro
                # Modo básico - solo análisis de calidad y CLAHE
                print(f"  📊 {part_name}: Aplicando modo básico...")
                
                quality = analyze_image_quality(img_part)
                
                gray = cv2.cvtColor(img_part, cv2.COLOR_BGR2GRAY)
                
                # CLAHE básico
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                enhanced = clahe.apply(gray)
                
                # Convertir de vuelta a BGR
                result = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
                return result
        
        # 🔹 Procesar cada mitad
        print("\n🔸 Procesando parte SUPERIOR...")
        top_processed = process_half(top_half, "SUPERIOR")
        
        print("\n🔸 Procesando parte INFERIOR...")
        bottom_processed = process_half(bottom_half, "INFERIOR")
        
        # 🔹 Agregar divisor horizontal entre partes
        divider_height = 5
        divider_width = max(top_processed.shape[1], bottom_processed.shape[1])
        divider = np.ones((divider_height, divider_width, 3), dtype=np.uint8) * 255
        divider[:, :] = [0, 0, 255]  # Línea roja
        
        # 🔹 Asegurar que ambas partes tengan el mismo ancho
        if top_processed.shape[1] != bottom_processed.shape[1]:
            max_width = max(top_processed.shape[1], bottom_processed.shape[1])
            if top_processed.shape[1] < max_width:
                pad_width = max_width - top_processed.shape[1]
                padding = np.ones((top_processed.shape[0], pad_width, 3), dtype=np.uint8) * 255
                top_processed = np.hstack([top_processed, padding])
            else:
                pad_width = max_width - bottom_processed.shape[1]
                padding = np.ones((bottom_processed.shape[0], pad_width, 3), dtype=np.uint8) * 255
                bottom_processed = np.hstack([bottom_processed, padding])
        
        # 🔹 Agregar etiquetas de sección
        cv2.putText(
            top_processed,
            "PARTE SUPERIOR",
            (10, top_processed.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 255, 0),
            3
        )
        
        cv2.putText(
            bottom_processed,
            "PARTE INFERIOR",
            (10, bottom_processed.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 255, 0),
            3
        )
        
        # 🔹 Combinar todo verticalmente
        combined = np.vstack([top_processed, divider, bottom_processed])
        
        print(f"\n✅ Imagen final: {combined.shape[1]}x{combined.shape[0]}")
        print(f"📊 Técnicas aplicadas: {enhance_mode.upper()}")
        
        # 🔹 Codificar imagen a bytes con calidad máxima
        encode_param = [
            int(cv2.IMWRITE_JPEG_QUALITY), 98,
            int(cv2.IMWRITE_JPEG_OPTIMIZE), 1
        ]
        success, buffer = cv2.imencode('.jpg', combined, encode_param)
        if not success:
            raise HTTPException(status_code=500, detail="Error al codificar la imagen")
        
        # 🔹 Convertir a bytes
        img_bytes = buffer.tobytes()
        
        # 🔹 Devolver imagen como respuesta
        enhancement_desc = {
            "advanced": "Skew+Quality+Upscale+Binarize+Invert",
            "inverted": "ImageInversion",
            "basic": "CLAHE+QualityAnalysis"
        }.get(enhance_mode, enhance_mode)
        
        return Response(
            content=img_bytes,
            media_type="image/jpeg",
            headers={
                "X-Original-Dimensions": f"{width}x{height}",
                "X-Enhancement-Mode": enhance_mode,
                "X-Output-Dimensions": f"{combined.shape[1]}x{combined.shape[0]}",
                "X-Enhancement": enhancement_desc,
                "X-Skew-Correction": str(apply_skew_correction),
                "X-Upscale-Factor": f"{upscale_factor}x",
                "X-JPEG-Quality": "98",
                "Content-Disposition": f'inline; filename="enhanced_v2_{enhance_mode}_{file.filename}"'
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error en image-split-zoom: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error procesando imagen: {str(e)}")
    
    finally:
        # Limpiar archivos temporales
        try:
            os.unlink(temp_path)
        except:
            pass
