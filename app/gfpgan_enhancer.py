"""
Módulo para mejorar la calidad de imágenes usando GFPGAN (Generative Facial Prior GAN)
Especialmente útil para imágenes degradadas, borrosas o de baja resolución.
"""

import cv2
import numpy as np
from PIL import Image
import io
import os
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)

# Variables globales para almacenar el modelo
GFPGAN_AVAILABLE = False
gfpgan_enhancer = None

def init_gfpgan(model_path: str = "/app/gfpgan_models"):
    """
    Inicializa GFPGAN con los modelos pre-descargados.
    
    Args:
        model_path: Ruta donde están los modelos de GFPGAN
    
    Returns:
        bool: True si se inicializó correctamente
    """
    global GFPGAN_AVAILABLE, gfpgan_enhancer
    
    try:
        # Verificar que existan los modelos primero
        model_file = os.path.join(model_path, "GFPGANv1.4.pth")
        if not os.path.exists(model_file):
            logger.warning(f"Modelo GFPGAN no encontrado en {model_file}")
            return False
        
        # Intentar importar GFPGAN
        try:
            from gfpgan import GFPGANer
        except ImportError as e:
            logger.warning(f"No se pudo importar GFPGANer: {e}")
            return False
        
        # Intentar importar basicsr
        try:
            from basicsr.archs.rrdbnet_arch import RRDBNet
        except ImportError as e:
            logger.warning(f"No se pudo importar RRDBNet de basicsr: {e}")
            return False
        
        # Inicializar GFPGAN
        try:
            gfpgan_enhancer = GFPGANer(
                model_path=model_file,
                upscale=2,  # Factor de upscaling
                arch='clean',
                channel_multiplier=2,
                bg_upsampler=None,  # Podemos agregar RealESRGAN aquí si es necesario
                device='cpu'  # Forzar CPU ya que estamos en Dockerfile.cpu
            )
            
            GFPGAN_AVAILABLE = True
            logger.info("✅ GFPGAN inicializado correctamente")
            return True
            
        except Exception as e:
            logger.error(f"Error al crear instancia de GFPGANer: {e}")
            logger.error(f"Tipo de error: {type(e).__name__}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            return False
        
    except Exception as e:
        logger.error(f"Error general al inicializar GFPGAN: {e}")
        GFPGAN_AVAILABLE = False
        return False


def enhance_image_with_gfpgan(
    image: np.ndarray,
    upscale: int = 2,
    has_aligned: bool = False,
    only_center_face: bool = False,
    paste_back: bool = True,
    weight: float = 0.5
) -> Tuple[np.ndarray, bool]:
    """
    Mejora una imagen usando GFPGAN.
    
    Args:
        image: Imagen en formato numpy array (BGR)
        upscale: Factor de upscaling (1, 2, 3, 4)
        has_aligned: Si la imagen ya está alineada
        only_center_face: Solo procesar la cara central
        paste_back: Pegar la cara mejorada en la imagen original
        weight: Peso para mezclar resultado con original (0.0 a 1.0)
    
    Returns:
        Tuple[np.ndarray, bool]: (imagen mejorada, éxito)
    """
    global gfpgan_enhancer, GFPGAN_AVAILABLE
    
    if not GFPGAN_AVAILABLE or gfpgan_enhancer is None:
        logger.warning("GFPGAN no está disponible")
        return image, False
    
    try:
        # GFPGAN procesa imágenes BGR
        if len(image.shape) == 2:  # Grayscale
            image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:  # RGBA
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        else:
            image_bgr = image.copy()
        
        # Procesar con GFPGAN
        _, _, restored_img = gfpgan_enhancer.enhance(
            image_bgr,
            has_aligned=has_aligned,
            only_center_face=only_center_face,
            paste_back=paste_back,
            weight=weight
        )
        
        if restored_img is not None:
            logger.info(f"✅ Imagen mejorada con GFPGAN (upscale={upscale}x)")
            return restored_img, True
        else:
            logger.warning("GFPGAN no pudo mejorar la imagen")
            return image, False
            
    except Exception as e:
        logger.error(f"Error en GFPGAN enhancement: {e}")
        return image, False


def enhance_image_general(
    image: np.ndarray,
    upscale: int = 2,
    denoise: bool = True,
    sharpen: bool = True
) -> Tuple[np.ndarray, bool]:
    """
    Mejora general de imagen combinando GFPGAN con técnicas tradicionales.
    Útil para documentos, tablas y texto.
    
    Args:
        image: Imagen en formato numpy array
        upscale: Factor de upscaling
        denoise: Aplicar denoising
        sharpen: Aplicar sharpening
    
    Returns:
        Tuple[np.ndarray, bool]: (imagen mejorada, éxito)
    """
    global GFPGAN_AVAILABLE
    
    try:
        enhanced = image.copy()
        success = False
        
        # 1. Upscaling básico si GFPGAN no está disponible
        if upscale > 1:
            h, w = enhanced.shape[:2]
            enhanced = cv2.resize(
                enhanced,
                (w * upscale, h * upscale),
                interpolation=cv2.INTER_CUBIC
            )
        
        # 2. Denoising
        if denoise:
            if len(enhanced.shape) == 2:
                enhanced = cv2.fastNlMeansDenoising(enhanced, None, 10, 7, 21)
            else:
                enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 10, 10, 7, 21)
        
        # 3. Sharpening
        if sharpen:
            kernel = np.array([[-1,-1,-1],
                             [-1, 9,-1],
                             [-1,-1,-1]])
            enhanced = cv2.filter2D(enhanced, -1, kernel)
        
        # 4. CLAHE para mejorar contraste
        if len(enhanced.shape) == 2:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced = clahe.apply(enhanced)
        else:
            # Para imágenes a color, aplicar CLAHE en canal L
            lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            l = clahe.apply(l)
            enhanced = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        return enhanced, True
        
    except Exception as e:
        logger.error(f"Error en enhance_image_general: {e}")
        return image, False


def process_image_bytes_with_gfpgan(
    image_bytes: bytes,
    upscale: int = 2,
    use_gfpgan: bool = True,
    weight: float = 0.5
) -> Tuple[bytes, bool]:
    """
    Procesa bytes de imagen y retorna bytes mejorados.
    
    Args:
        image_bytes: Bytes de la imagen
        upscale: Factor de upscaling
        use_gfpgan: Usar GFPGAN si está disponible
        weight: Peso de mezcla con original
    
    Returns:
        Tuple[bytes, bool]: (bytes mejorados, éxito)
    """
    try:
        # Convertir bytes a numpy array
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return image_bytes, False
        
        # Aplicar mejora
        if use_gfpgan and GFPGAN_AVAILABLE:
            enhanced, success = enhance_image_with_gfpgan(
                image, 
                upscale=upscale,
                weight=weight
            )
        else:
            enhanced, success = enhance_image_general(
                image,
                upscale=upscale
            )
        
        if not success:
            return image_bytes, False
        
        # Convertir de vuelta a bytes
        success, buffer = cv2.imencode('.png', enhanced)
        if success:
            return buffer.tobytes(), True
        else:
            return image_bytes, False
            
    except Exception as e:
        logger.error(f"Error en process_image_bytes_with_gfpgan: {e}")
        return image_bytes, False


# Inicializar GFPGAN al importar el módulo
try:
    init_gfpgan()
except Exception as e:
    logger.warning(f"No se pudo inicializar GFPGAN automáticamente: {e}")
