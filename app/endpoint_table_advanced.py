"""
Endpoint avanzado para OCR de tablas con análisis automático,
mejoras de calidad, detección por coordenadas y refinamiento con Phi-3
"""
import cv2
import numpy as np
import os
import time
import tempfile
import requests
from fastapi import UploadFile, File, HTTPException
from fastapi.responses import JSONResponse


def convert_numpy_types(obj):
    """Convierte tipos numpy a tipos nativos de Python para serialización JSON"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj


async def ocr_table_advanced_endpoint(
    file: UploadFile,
    auto_enhance: bool,
    apply_zoom: int,
    use_phi3: bool,
    min_cell_area: int,
    OLLAMA_HOST: str,
    PHI3_AVAILABLE: bool,
    PADDLE_AVAILABLE: bool
):
    """
    Endpoint avanzado para OCR de tablas con:
    - Análisis automático de calidad de imagen
    - Detección y corrección de ruido
    - Corrección de inclinación (skew)
    - Aplicación de zoom/upscaling inteligente
    - Detección de celdas por coordenadas
    - Extracción de datos estructurados
    - Refinamiento con Phi-3
    """
    # Guardar archivo temporalmente
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        import shutil
        shutil.copyfileobj(file.file, tmp)
        temp_path = tmp.name
    
    try:
        start_time = time.time()
        print(f"\n{'='*80}")
        print(f"🔬 ANÁLISIS AVANZADO DE TABLA: {file.filename}")
        print(f"{'='*80}")
        
        # Importar módulos necesarios
        from image_enhance_v2 import (
            analyze_image_quality,
            detect_and_correct_skew,
            process_image_complete_pipeline
        )
        from detect_and_group_table import detect_table_lines, detect_cells_from_lines
        
        # 1️⃣ CARGAR Y ANALIZAR IMAGEN ORIGINAL
        img_original = cv2.imread(temp_path)
        if img_original is None:
            raise HTTPException(status_code=500, detail="Error al cargar la imagen")
        
        h_orig, w_orig = img_original.shape[:2]
        print(f"📐 Dimensiones originales: {w_orig}x{h_orig}")
        
        # Analizar calidad de imagen
        quality = analyze_image_quality(img_original)
        print(f"📊 Calidad - Contraste: {quality['contrast']:.1f}, Brillo: {quality['brightness']:.1f}")
        print(f"🔍 Necesita mejora: {'SÍ' if quality['needs_enhancement'] else 'NO'}")
        
        # 2️⃣ APLICAR MEJORAS AUTOMÁTICAS
        img_processed = img_original.copy()
        enhancements_applied = []
        
        if auto_enhance:
            print(f"\n🎨 APLICANDO MEJORAS AUTOMÁTICAS...")
            
            # Corrección de inclinación
            print("  🔧 Corrigiendo inclinación (skew)...")
            img_processed = detect_and_correct_skew(img_processed)
            enhancements_applied.append("skew_correction")
            
            # Aplicar zoom/upscaling ANTES de procesamiento
            if apply_zoom > 1:
                print(f"  📈 Aplicando upscaling {apply_zoom}x...")
                new_w = w_orig * apply_zoom
                new_h = h_orig * apply_zoom
                img_processed = cv2.resize(img_processed, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                enhancements_applied.append(f"upscale_{apply_zoom}x")
                print(f"     Nuevas dimensiones: {new_w}x{new_h}")
            
            # Pipeline completo de mejoras (denoising, CLAHE, sharpening, binarization)
            if quality['needs_enhancement']:
                print("  ✨ Aplicando pipeline de mejoras (denoising + CLAHE + sharpen + binarize)...")
                enhanced, inverted = process_image_complete_pipeline(
                    img_processed,
                    apply_skew_correction=False,  # Ya lo hicimos
                    upscale_factor=1  # Ya hicimos upscaling
                )
                # Usar la versión mejorada (no invertida para detección de celdas)
                img_processed = enhanced
                enhancements_applied.append("advanced_enhancement")
            
            print(f"✅ Mejoras aplicadas: {', '.join(enhancements_applied)}")
        
        # 3️⃣ DETECTAR ESTRUCTURA DE LA TABLA
        print(f"\n📋 DETECTANDO ESTRUCTURA DE TABLA...")
        
        # Convertir a BGR si está en escala de grises
        if len(img_processed.shape) == 2:
            img_for_detection = cv2.cvtColor(img_processed, cv2.COLOR_GRAY2BGR)
        else:
            img_for_detection = img_processed.copy()
        
        # Detectar líneas de la tabla
        table_grid, horizontal_lines, vertical_lines = detect_table_lines(img_for_detection)
        
        # Detectar celdas
        cells = detect_cells_from_lines(img_for_detection, table_grid)
        
        # Filtrar por área mínima
        cells = [cell for cell in cells if cell[2] * cell[3] >= min_cell_area]
        
        # Ordenar celdas por posición (fila, columna)
        cells_sorted = sorted(cells, key=lambda c: (c[1], c[0]))  # Ordenar por Y, luego X
        
        print(f"✅ Detectadas {len(cells_sorted)} celdas")
        
        # 4️⃣ EXTRAER DATOS POR COORDENADAS
        print(f"\n🔤 EXTRAYENDO TEXTO DE CADA CELDA...")
        
        # Inicializar PaddleOCR si está disponible
        ocr_engine = None
        if PADDLE_AVAILABLE:
            from paddleocr import PaddleOCR
            ocr_engine = PaddleOCR(use_angle_cls=True, lang='es', use_gpu=False, show_log=False)
        
        table_data = []
        cells_with_text = 0
        
        for idx, (x, y, w, h) in enumerate(cells_sorted):
            # Extraer región de la celda
            cell_img = img_processed[y:y+h, x:x+w]
            
            # Guardar celda temporalmente
            cell_path = f"/tmp/cell_adv_{idx}_{x}_{y}.png"
            cv2.imwrite(cell_path, cell_img)
            
            # Extraer texto con OCR
            text = ""
            confidence = 0.0
            
            try:
                if ocr_engine:
                    result = ocr_engine.ocr(cell_path, cls=True)
                    if result and result[0]:
                        texts = []
                        confidences = []
                        for line in result[0]:
                            texts.append(line[1][0])
                            confidences.append(line[1][1])
                        text = " ".join(texts)
                        confidence = np.mean(confidences) if confidences else 0.0
                        
                        if text.strip():
                            cells_with_text += 1
            except Exception as e:
                print(f"  ⚠️ Error en celda {idx}: {e}")
            
            # Agregar datos con coordenadas
            table_data.append({
                "cell_id": int(idx),
                "coordinates": {
                    "x": int(x),
                    "y": int(y),
                    "width": int(w),
                    "height": int(h)
                },
                "text_raw": str(text),
                "confidence": float(confidence) if confidence else 0.0
            })
            
            # Limpiar archivo temporal
            try:
                os.unlink(cell_path)
            except:
                pass
        
        print(f"✅ Extraído texto de {cells_with_text}/{len(cells_sorted)} celdas")
        
        # 5️⃣ AGRUPAR DATOS EN FILAS Y COLUMNAS
        print(f"\n📊 ORGANIZANDO DATOS EN ESTRUCTURA DE TABLA...")
        
        # Agrupar celdas por filas (usando tolerancia en Y)
        Y_TOLERANCE = 10
        rows = []
        current_row = []
        current_y = None
        
        for cell in table_data:
            y = cell["coordinates"]["y"]
            
            if current_y is None or abs(y - current_y) <= Y_TOLERANCE:
                current_row.append(cell)
                current_y = y if current_y is None else current_y
            else:
                if current_row:
                    # Ordenar celdas de la fila por X
                    current_row.sort(key=lambda c: c["coordinates"]["x"])
                    rows.append(current_row)
                current_row = [cell]
                current_y = y
        
        # Agregar última fila
        if current_row:
            current_row.sort(key=lambda c: c["coordinates"]["x"])
            rows.append(current_row)
        
        print(f"✅ Organizadas {len(rows)} filas")
        
        # Crear estructura de tabla
        structured_table = []
        for row_idx, row_cells in enumerate(rows):
            row_data = {
                "row_number": int(row_idx),
                "columns": [
                    {
                        "column_number": int(col_idx),
                        "text": str(cell["text_raw"]),
                        "confidence": float(cell["confidence"]),
                        "coordinates": cell["coordinates"]
                    }
                    for col_idx, cell in enumerate(row_cells)
                ]
            }
            structured_table.append(row_data)
        
        # 6️⃣ REFINAR CON PHI-3
        refined_table = None
        phi3_used = False
        phi3_processing_time = 0.0
        
        if use_phi3 and PHI3_AVAILABLE and cells_with_text > 0:
            print(f"\n🤖 REFINANDO TEXTO CON PHI-3...")
            
            # Crear representación textual de la tabla para Phi-3
            table_text_rows = []
            for row in structured_table:
                row_texts = [col["text"] for col in row["columns"] if col["text"].strip()]
                if row_texts:
                    table_text_rows.append(" | ".join(row_texts))
            
            combined_text = "\n".join(table_text_rows)
            
            # Limitar el texto a 1500 caracteres para evitar timeouts largos
            MAX_CHARS = 1500
            if len(combined_text) > MAX_CHARS:
                print(f"  ⚠️ Texto muy largo ({len(combined_text)} chars), limitando a {MAX_CHARS} chars")
                combined_text = combined_text[:MAX_CHARS] + "..."
            
            # Prompt más corto y directo para procesamiento más rápido
            prompt = f"""Corrige errores OCR. Devuelve SOLO texto corregido:

{combined_text}"""
            
            try:
                phi3_start = time.time()
                print(f"  📤 Enviando {len(combined_text)} caracteres a Phi-3 (timeout: 120s)...")
                print(f"  ⏰ Esto puede tardar 30-120 segundos en CPU...")
                
                response = requests.post(
                    f"{OLLAMA_HOST}/api/generate",
                    json={
                        "model": "phi3",
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": 0.1,
                            "num_predict": 1024,  # Reducido de 2048
                            "num_ctx": 2048  # Contexto limitado
                        }
                    },
                    timeout=120  # Reducido a 2 minutos
                )
                
                phi3_time = time.time() - phi3_start
                phi3_processing_time = phi3_time
                print(f"  ⏱️  Phi-3 respondió en {phi3_time:.1f}s")
                
                if response.status_code == 200:
                    result = response.json()
                    refined_text = result.get("response", "").strip()
                    
                    if refined_text and len(refined_text) >= len(combined_text) * 0.3:
                        # Dividir texto refinado en filas
                        refined_rows = refined_text.split("\n")
                        
                        # Crear tabla refinada
                        refined_table = []
                        for row_idx, refined_row in enumerate(refined_rows):
                            if refined_row.strip():
                                refined_table.append({
                                    "row_number": row_idx,
                                    "text": refined_row.strip()
                                })
                        
                        phi3_used = True
                        print(f"  ✅ Phi-3 refinó {len(refined_rows)} filas exitosamente")
                    else:
                        print("  ⚠️ Respuesta de Phi-3 muy corta, usando datos originales")
                else:
                    print(f"  ❌ Phi-3 respondió con status {response.status_code}")
                
            except requests.exceptions.Timeout:
                print(f"  ⏰ Timeout de Phi-3 (>120s) - continuando sin refinamiento")
            except requests.exceptions.ConnectionError as e:
                print(f"  ❌ Error de conexión con Ollama: {e}")
            except Exception as e:
                print(f"  ❌ Error refinando con Phi-3: {e}")
        elif use_phi3 and not PHI3_AVAILABLE:
            print(f"\n⚠️ Phi-3 solicitado pero no está disponible en Ollama")
        
        # 7️⃣ PREPARAR RESPUESTA
        processing_time = time.time() - start_time
        
        response_data = {
            "status": "success",
            "processing_time": round(processing_time, 2),
            "image_info": {
                "original_dimensions": {"width": int(w_orig), "height": int(h_orig)},
                "processed_dimensions": {
                    "width": int(img_processed.shape[1]),
                    "height": int(img_processed.shape[0])
                },
                "quality_analysis": convert_numpy_types(quality),
                "enhancements_applied": enhancements_applied
            },
            "table_structure": {
                "total_cells": int(len(cells_sorted)),
                "cells_with_text": int(cells_with_text),
                "total_rows": int(len(rows)),
                "avg_columns_per_row": round(sum(len(row) for row in rows) / len(rows), 1) if rows else 0
            },
            "data": {
                "structured_table": convert_numpy_types(structured_table),
                "refined_table": convert_numpy_types(refined_table) if phi3_used else None
            },
            "phi3_refinement": {
                "available": bool(PHI3_AVAILABLE),
                "used": bool(phi3_used),
                "processing_time": round(phi3_processing_time, 2) if phi3_used else None,
                "note": "Desactivado por defecto (muy lento). Usa use_phi3=true para activar."
            }
        }
        
        print(f"\n✅ PROCESAMIENTO COMPLETADO en {processing_time:.2f}s")
        print(f"{'='*80}\n")
        
        return JSONResponse(response_data, status_code=200)
    
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        print(f"❌ Error en análisis avanzado: {e}")
        print(f"📋 Traceback:\n{error_detail}")
        raise HTTPException(status_code=500, detail=f"Error procesando tabla: {str(e)}")
    
    finally:
        try:
            os.unlink(temp_path)
        except:
            pass
