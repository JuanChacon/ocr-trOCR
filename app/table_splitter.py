import cv2
import numpy as np
import os

def segment_table(image_path: str, min_gap: int = 10):
    """
    Segmenta una imagen en filas detectando espacios horizontales vacíos.
    Retorna coordenadas [(y1, y2), ...] de las secciones detectadas.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("No se pudo cargar la imagen")

    # Binarización
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Proyección horizontal: sumamos píxeles negros por fila
    projection = np.sum(thresh, axis=1)
    threshold = np.max(projection) * 0.2  # umbral adaptable
    y_positions = []
    start = None

    for i, val in enumerate(projection):
        if val > threshold and start is None:
            start = i
        elif val <= threshold and start is not None:
            if i - start > min_gap:
                y_positions.append((start, i))
            start = None

    # Cortar subimágenes
    sections = []
    for idx, (y1, y2) in enumerate(y_positions):
        section_path = f"/tmp/section_{idx}.png"
        sub_img = img[y1:y2, :]
        cv2.imwrite(section_path, sub_img)
        sections.append({
            "index": idx,
            "coords": (y1, y2),
            "path": section_path
        })
    return sections


def segment_columns(image_path: str, num_columns: int):
    """
    Divide una fila en columnas iguales (por coordenadas horizontales).
    Devuelve coordenadas [(x1, x2)].
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    col_width = w // num_columns
    return [(i * col_width, (i + 1) * col_width) for i in range(num_columns)]
