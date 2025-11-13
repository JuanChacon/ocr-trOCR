from PIL import Image, ImageEnhance, ImageFilter
import cv2
import numpy as np

def enhance_image(path: str) -> str:
    """Mejora contraste, brillo y reduce ruido en la imagen"""
    image = Image.open(path).convert("RGB")
    
    # Aumentar contraste y brillo
    contrast = ImageEnhance.Contrast(image).enhance(2.0)
    bright = ImageEnhance.Brightness(contrast).enhance(1.2)
    
    # Convertir a escala de grises y reducir ruido
    img_cv = np.array(bright.convert("L"))
    img_cv = cv2.fastNlMeansDenoising(img_cv, None, 10, 7, 21)

    clean_path = path.replace(".png", "_clean.png")
    cv2.imwrite(clean_path, img_cv)
    return clean_path
