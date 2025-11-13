import cv2
import numpy as np

def detect_table_structure(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("No se pudo abrir la imagen")

    # Binarización adaptativa
    bin_img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 15, 4)

    # Detección de líneas horizontales y verticales
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    horizontal = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, horizontal_kernel)
    vertical = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, vertical_kernel)

    grid = cv2.addWeighted(horizontal, 0.5, vertical, 0.5, 0.0)
    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 100]
    boxes = sorted(boxes, key=lambda b: (b[1], b[0]))  # orden fila/columna

    return boxes
