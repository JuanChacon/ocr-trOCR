import cv2
import numpy as np
from PIL import Image

def enhance_image(img_path, out_path="/tmp/enhanced.png"):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"No se pudo leer la imagen: {img_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # mejora contraste

    # Eliminar ruido con filtro bilateral (preserva bordes)
    smooth = cv2.bilateralFilter(gray, 5, 75, 75)

    # Aumentar contraste y brillo
    enhanced = cv2.convertScaleAbs(smooth, alpha=1.4, beta=20)

    cv2.imwrite(out_path, enhanced)
    return out_path
