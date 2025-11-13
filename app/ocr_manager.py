from paddleocr import PaddleOCR
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from preprocess import enhance_image
from PIL import Image

class OCRManager:
    def __init__(self):
        print("🔹 Cargando PaddleOCR (ES)...")
        self.paddle = PaddleOCR(use_angle_cls=True, lang='es')
        print("🔹 Cargando TrOCR...")
        self.processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
        self.model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-printed")

    def ocr_paddle(self, image_path: str):
        result = self.paddle.ocr(image_path, cls=True)
        if not result or not result[0]:
            return ""
        return " ".join([r[1][0] for r in result[0]])

    def ocr_trocr(self, image_path: str):
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(image, return_tensors="pt").pixel_values
        outputs = self.model.generate(inputs)
        text = self.processor.batch_decode(outputs, skip_special_tokens=True)[0]
        return text.strip()

    def ocr_hybrid(self, image_path: str):
        clean_path = enhance_image(image_path)
        text_paddle = self.ocr_paddle(clean_path)
        if len(text_paddle) < 15 or any(c in text_paddle for c in ['�', '?']):
            print("⚙️ PaddleOCR falló, usando TrOCR...")
            text_trocr = self.ocr_trocr(clean_path)
            return text_trocr or text_paddle
        return text_paddle
