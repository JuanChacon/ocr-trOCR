import cv2
import numpy as np
import re
import os

# --- CONFIGURACIÓN ---
MAX_PERCEP_COLS = 5
MAX_DEDUC_COLS = 4
MIN_CELL_WIDTH = 40
MIN_CELL_HEIGHT = 15
MIN_CELL_AREA = 400  # Área mínima para considerar una celda válida

def normalize_number(value):
    """Convierte '$1,234.56' a float"""
    try:
        clean = re.sub(r"[^\d.,-]", "", value)
        clean = clean.replace(",", "")
        return float(clean)
    except:
        return None

def detect_table_lines(img):
    """
    Detecta líneas horizontales y verticales de la tabla usando morfología.
    Retorna imagen con solo las líneas detectadas.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Binarización adaptativa
    binary = cv2.adaptiveThreshold(
        ~gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, -2
    )
    
    # Detectar líneas horizontales
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
    
    # Detectar líneas verticales
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    vertical_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel, iterations=2)
    
    # Combinar líneas horizontales y verticales
    table_grid = cv2.add(horizontal_lines, vertical_lines)
    
    return table_grid, horizontal_lines, vertical_lines

def detect_cells_from_lines(img, table_grid):
    """
    Detecta celdas de la tabla a partir de las intersecciones de líneas.
    Retorna lista de bounding boxes (x, y, w, h).
    """
    # Dilatar un poco para conectar líneas cercanas
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    table_grid = cv2.dilate(table_grid, kernel, iterations=1)
    
    # Invertir para buscar contornos de celdas (áreas blancas)
    inverted = cv2.bitwise_not(table_grid)
    
    # Encontrar contornos de celdas
    contours, _ = cv2.findContours(inverted, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filtrar y obtener bounding boxes de celdas válidas
    cells = []
    img_area = img.shape[0] * img.shape[1]
    
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        
        # Filtros para celdas válidas:
        # 1. Tamaño mínimo
        # 2. No ocupar toda la imagen (evitar el fondo)
        # 3. Relación aspecto razonable
        if (w >= MIN_CELL_WIDTH and h >= MIN_CELL_HEIGHT and 
            area >= MIN_CELL_AREA and area < img_area * 0.95 and
            w/h < 20 and h/w < 10):  # Evitar líneas puras
            cells.append((x, y, w, h))
    
    return cells

def detect_group_table_structure(image_path, output_dir="/tmp/table_debug"):
    """
    Nueva estrategia: Detecta tabla usando líneas horizontales/verticales.
    Más robusta que detección por contornos.
    """
    os.makedirs(output_dir, exist_ok=True)
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"No se pudo abrir la imagen: {image_path}")

    print(f"🔍 Detectando estructura de tabla usando líneas H/V...")
    
    # Detectar líneas de la tabla
    table_grid, h_lines, v_lines = detect_table_lines(img)
    
    # Guardar debug de líneas detectadas
    cv2.imwrite(os.path.join(output_dir, "detected_lines.png"), table_grid)
    
    # Detectar celdas a partir de las líneas
    cells = detect_cells_from_lines(img, table_grid)
    
    print(f"✅ Detectadas {len(cells)} celdas candidatas")
    
    # Ordenar por posición Y, luego X
    cells = sorted(cells, key=lambda b: (b[1], b[0]))

    # Ordenar por posición Y, luego X
    cells = sorted(cells, key=lambda b: (b[1], b[0]))

    # Agrupar filas por cercanía vertical
    rows = []
    current_row = []
    last_y = None
    tolerance = 15  # Tolerancia en píxeles para agrupar en misma fila
    
    for (x, y, w, h) in cells:
        if last_y is None or abs(y - last_y) < tolerance:
            current_row.append((x, y, w, h))
            last_y = y
        else:
            if current_row:
                rows.append(current_row)
            current_row = [(x, y, w, h)]
            last_y = y
    if current_row:
        rows.append(current_row)

    print(f"📊 Agrupadas en {len(rows)} filas")

    # Crear estructura de datos
    structured = []
    for r_idx, row in enumerate(rows):
        row = sorted(row, key=lambda b: b[0])  # Ordenar por X dentro de la fila
        row_data = []
        
        for c_idx, (x, y, w, h) in enumerate(row):
            # Recortar celda de la imagen original
            crop = img[y:y+h, x:x+w]
            crop_path = os.path.join(output_dir, f"r{r_idx:03d}_c{c_idx:03d}.png")
            cv2.imwrite(crop_path, crop)
            row_data.append({"x": x, "y": y, "w": w, "h": h, "image_path": crop_path})
        
        structured.append({"row_index": r_idx, "cols": row_data})

    return structured


def classify_columns(structured_rows):
    """Asigna Percepciones o Deducciones según X."""
    # Obtener centroides promedio por columna
    all_x = []
    for row in structured_rows:
        for col in row["cols"]:
            all_x.append(col["x"] + col["w"]/2)
    all_x = sorted(list(set(int(x) for x in all_x)))

    if len(all_x) <= (MAX_PERCEP_COLS + MAX_DEDUC_COLS):
        per_cols = all_x[:MAX_PERCEP_COLS]
        ded_cols = all_x[MAX_PERCEP_COLS:MAX_PERCEP_COLS+MAX_DEDUC_COLS]
    else:
        # Distribuir proporcionalmente
        total = len(all_x)
        per_cols = all_x[: int(total*0.55)]
        ded_cols = all_x[int(total*0.55):]

    mapping = {}
    for x in per_cols:
        mapping[x] = "Percepciones"
    for x in ded_cols:
        mapping[x] = "Deducciones"
    return mapping


def group_text_by_column(structured_rows, ocr_func):
    """Ejecuta OCR por celda, clasifica y agrupa resultados."""
    mapping = classify_columns(structured_rows)
    grouped = {"Percepciones": [], "Deducciones": []}

    for row in structured_rows:
        for col in row["cols"]:
            group_type = mapping.get(int(col["x"] + col["w"]/2), "Percepciones")
            result = ocr_func(col["image_path"])
            text = result.strip()

            if re.match(r"^\$?\d+[.,]?\d*$", text):
                val = normalize_number(text)
                if grouped[group_type] and grouped[group_type][-1]["importe"] is None:
                    grouped[group_type][-1]["importe"] = val
                else:
                    grouped[group_type].append({"concepto": "", "importe": val})
            else:
                grouped[group_type].append({"concepto": text, "importe": None})

    return grouped
