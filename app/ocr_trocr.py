import os
import warnings
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import torch

# Configurar entorno
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
warnings.filterwarnings('ignore', category=UserWarning, module='transformers')

device = "cpu"

# Lazy loading de modelos TrOCR
_processor = None
_model = None

def get_trocr_models():
    """Inicialización lazy de TrOCR"""
    global _processor, _model
    if _processor is None or _model is None:
        try:
            print("🔄 Cargando modelos TrOCR...")
            _processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
            _model = VisionEncoderDecoderModel.from_pretrained(
                "microsoft/trocr-base-printed",
                torchscript=False
            ).to(device)
            _model.eval()
            print("✅ TrOCR cargado exitosamente")
            
            # Precarga/warmup con imagen de prueba
            test_image_path = "/tmp/test.png"
            if os.path.exists(test_image_path):
                print("🔥 Precargando TrOCR con imagen de prueba...")
                try:
                    test_image = Image.open(test_image_path).convert("RGB")
                    if test_image.size[0] > 1024 or test_image.size[1] > 1024:
                        test_image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                    
                    pixel_values = _processor(images=test_image, return_tensors="pt").pixel_values.to(device)
                    generated_ids = _model.generate(
                        pixel_values, 
                        max_length=64,
                        num_beams=1,
                        early_stopping=True,
                        do_sample=False
                    )
                    warmup_text = _processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                    print(f"✅ TrOCR precargado - Texto de prueba: '{warmup_text[:50]}...'")
                except Exception as warmup_error:
                    print(f"⚠️ Error en precarga de TrOCR: {warmup_error}")
            else:
                print(f"⚠️ No se encontró imagen de prueba en {test_image_path}")
                
        except Exception as e:
            print(f"❌ Error cargando TrOCR: {e}")
            raise
    return _processor, _model

@torch.inference_mode()
def extract_text_trocr(image_path: str):
    """Extrae texto de una imagen usando TrOCR con timeout implícito"""
    try:
        processor, model = get_trocr_models()
        
        image = Image.open(image_path).convert("RGB")
        # Redimensionar imagen si es muy grande para acelerar procesamiento
        if image.size[0] > 1024 or image.size[1] > 1024:
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        
        pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)

        generated_ids = model.generate(
            pixel_values, 
            max_length=64,
            num_beams=1,  # Reducir complejidad para velocidad
            early_stopping=True,
            do_sample=False
        )
        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        confidence = 0.9 if text.strip() else 0.0
        return {
            "success": bool(text.strip()),
            "text": text,
            "confidence": confidence
        }
    
    except Exception as e:
        print(f"Error en extract_text_trocr: {e}")
        return {
            "success": False,
            "text": "",
            "confidence": 0.0
        }

