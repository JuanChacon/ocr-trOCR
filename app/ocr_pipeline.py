import torch
from transformers import VisionEncoderDecoderModel, TrOCRProcessor
from paddleocr import PaddleOCR
from PIL import Image
import cv2, numpy as np
from image_preprocessor import enhance_image

# --- Inicializar PaddleOCR ---
paddle = PaddleOCR(use_angle_cls=True, lang='es')

# --- Inicializar TrOCR ---
device = "cpu"
processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
trocr_model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-printed").to(device)

def run_trocr(image_path: str) -> str:
    image = Image.open(image_path).convert("RGB")
    pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)
    generated_ids = trocr_model.generate(pixel_values)
    return processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

def ocr_hybrid(image_path: str):
    """
    Usa PaddleOCR para casos fáciles y TrOCR como respaldo.
    """
    enhanced = enhance_image(image_path)
    cv2.imwrite("/tmp/cleaned.jpg", enhanced)

    # Paso 1: PaddleOCR
    result = paddle.ocr("/tmp/cleaned.jpg", cls=True)
    if result and result[0]:
        text = " ".join([line[1][0] for line in result[0]])
        if len(text.strip()) > 5:
            return {"engine": "paddleocr", "text": text}

    # Paso 2: TrOCR
    trocr_text = run_trocr(image_path)
    return {"engine": "trocr", "text": trocr_text}
