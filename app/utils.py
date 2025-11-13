import cv2
import numpy as np

def preprocess_image(path: str) -> str:
    image = cv2.imread(path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, None, 30, 7, 21)
    _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    processed_path = path.replace(".jpg", "_proc.jpg")
    cv2.imwrite(processed_path, binary)
    return processed_path
