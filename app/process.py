import cv2
import numpy as np
import os

def preprocess_image(path: str) -> str:
    image = cv2.imread(path)

    # 1️⃣ Convertir a escala de grises
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 2️⃣ Corrección de iluminación (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # 3️⃣ Reducción de ruido
    denoised = cv2.fastNlMeansDenoising(enhanced, None, 30, 7, 21)

    # 4️⃣ Binarización adaptativa (resalta texto)
    binary = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 11
    )

    # 5️⃣ Corrección de inclinación (deskew)
    coords = np.column_stack(np.where(binary > 0))
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    (h, w) = binary.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    deskewed = cv2.warpAffine(binary, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # 6️⃣ Guardar imagen procesada temporal
    processed_path = path.replace(".jpg", "_proc.jpg")
    cv2.imwrite(processed_path, deskewed)

    return processed_path