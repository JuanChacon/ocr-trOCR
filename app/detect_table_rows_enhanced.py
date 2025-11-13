import cv2
import numpy as np
import os

def enhance_contrast(image):
    """
    Mejora contraste y brillo automáticamente para texto oscuro o fondos irregulares.
    Combina ecualización CLAHE + ajuste dinámico de gamma.
    """
    # Convertir a escala de grises si es necesario
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # --- 1️⃣ CLAHE: mejora contraste localmente ---
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # --- 2️⃣ Ajuste de gamma dinámico ---
    mean_intensity = np.mean(enhanced)
    gamma = 1.0
    if mean_intensity < 90:       # Imagen muy oscura
        gamma = 0.6
    elif mean_intensity > 170:    # Imagen muy clara
        gamma = 1.4

    inv_gamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** inv_gamma * 255 for i in np.arange(0, 256)]).astype("uint8")
    enhanced = cv2.LUT(enhanced, table)

    return enhanced


def detect_table_rows(image_path, output_dir="/tmp/rows", min_row_height=10, debug=False):
    """
    Detecta filas de texto en una tabla sin bordes, mejora el contraste y guarda cada fila como imagen independiente.
    """

    os.makedirs(output_dir, exist_ok=True)
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError(f"No se pudo abrir la imagen: {image_path}")

    # 🔧 Mejora visual antes de procesar
    enhanced = enhance_contrast(img)

    # Binarización adaptativa
    bin_img = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 25, 15)

    # Morfología horizontal: agrupar texto en filas
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
    morph = cv2.dilate(bin_img, kernel, iterations=2)

    # Proyección horizontal para detectar límites de filas
    horizontal_proj = np.sum(morph, axis=1)
    row_boundaries = []
    in_text = False

    for i, val in enumerate(horizontal_proj):
        if val > 0 and not in_text:
            start = i
            in_text = True
        elif val == 0 and in_text:
            end = i
            if end - start > min_row_height:
                row_boundaries.append((start, end))
            in_text = False

    # Copia de imagen para depuración
    color_img = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    rows_data = []
    for idx, (y1, y2) in enumerate(row_boundaries):
        row_crop = enhanced[y1:y2, :]
        out_path = os.path.join(output_dir, f"row_{idx:03d}.png")
        cv2.imwrite(out_path, row_crop)

        # Dibujar límites
        cv2.line(color_img, (0, y1), (img.shape[1], y1), (0, 255, 0), 1)
        cv2.line(color_img, (0, y2), (img.shape[1], y2), (0, 255, 0), 1)

        rows_data.append({
            "index": idx,
            "y_start": int(y1),
            "y_end": int(y2),
            "height": int(y2 - y1),
            "image_path": out_path
        })

    if debug:
        cv2.imshow("Detected Rows", color_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return rows_data, color_img




def retrieve_table_rows(image_path: str, num_percepciones=5, num_deducciones=4):
    """
    Detecta filas en una imagen de tabla (sin bordes visibles)
    y las separa como líneas de texto, agrupando columnas.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    # Detectar proyecciones horizontales (filas)
    horizontal_projection = np.sum(img, axis=1)
    threshold = np.max(horizontal_projection) * 0.3
    row_positions = []
    start = None

    for i, val in enumerate(horizontal_projection):
        if val > threshold and start is None:
            start = i
        elif val <= threshold and start is not None:
            row_positions.append((start, i))
            start = None

    rows = []
    for (y1, y2) in row_positions:
        row_img = img[y1:y2, :]
        rows.append(row_img)

    table_data = []
    for idx, row in enumerate(rows):
        height, width = row.shape
        col_width = width // (num_percepciones + num_deducciones)
        row_data = {
            "fila": idx + 1,
            "percepciones": [],
            "deducciones": []
        }

        for i in range(num_percepciones):
            x1, x2 = i * col_width, (i + 1) * col_width
            row_data["percepciones"].append((x1, x2, y1, y2))

        for i in range(num_deducciones):
            x1 = (num_percepciones + i) * col_width
            x2 = (num_percepciones + i + 1) * col_width
            row_data["deducciones"].append((x1, x2, y1, y2))

        table_data.append(row_data)

    return table_data