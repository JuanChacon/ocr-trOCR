"""
Endpoint para mejorar imágenes usando GFPGAN
"""

from fastapi import UploadFile, File, HTTPException
from fastapi.responses import Response
import logging

logger = logging.getLogger(__name__)

async def gfpgan_enhance_endpoint(
    file: UploadFile = File(...),
    upscale: int = 2,
    use_gfpgan: bool = True,
    weight: float = 0.5,
    denoise: bool = True,
    sharpen: bool = True,
    gfpgan_available: bool = False
):
    """
    Endpoint para mejorar la calidad de imágenes usando GFPGAN.
    
    Args:
        file: Archivo de imagen a mejorar
        upscale: Factor de upscaling (1-4)
        use_gfpgan: Usar GFPGAN si está disponible
        weight: Peso de mezcla con imagen original (0.0-1.0)
        denoise: Aplicar denoising
        sharpen: Aplicar sharpening
        gfpgan_available: Si GFPGAN está disponible
    
    Returns:
        Imagen mejorada en formato PNG
    """
    try:
        from gfpgan_enhancer import (
            process_image_bytes_with_gfpgan,
            enhance_image_general,
            GFPGAN_AVAILABLE
        )
        import cv2
        import numpy as np
        
        # Validar parámetros
        if upscale < 1 or upscale > 4:
            raise HTTPException(status_code=400, detail="upscale debe estar entre 1 y 4")
        
        if weight < 0.0 or weight > 1.0:
            raise HTTPException(status_code=400, detail="weight debe estar entre 0.0 y 1.0")
        
        # Leer archivo
        contents = await file.read()
        
        if not contents:
            raise HTTPException(status_code=400, detail="Archivo vacío")
        
        # Procesar imagen
        if use_gfpgan and GFPGAN_AVAILABLE:
            logger.info("🎨 Procesando con GFPGAN...")
            enhanced_bytes, success = process_image_bytes_with_gfpgan(
                contents,
                upscale=upscale,
                use_gfpgan=True,
                weight=weight
            )
        else:
            logger.info("🎨 Procesando con técnicas tradicionales...")
            # Convertir a numpy array
            nparr = np.frombuffer(contents, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen")
            
            # Aplicar mejora general
            enhanced, success = enhance_image_general(
                image,
                upscale=upscale,
                denoise=denoise,
                sharpen=sharpen
            )
            
            # Convertir a bytes
            success_encode, buffer = cv2.imencode('.png', enhanced)
            if success_encode:
                enhanced_bytes = buffer.tobytes()
            else:
                raise HTTPException(status_code=500, detail="Error al codificar imagen mejorada")
        
        if not success:
            logger.warning("⚠️ La mejora no tuvo éxito, devolviendo imagen original")
            enhanced_bytes = contents
        
        # Retornar imagen mejorada
        return Response(
            content=enhanced_bytes,
            media_type="image/png",
            headers={
                "Content-Disposition": f"inline; filename=enhanced_{file.filename}",
                "X-Enhancement-Method": "GFPGAN" if (use_gfpgan and GFPGAN_AVAILABLE) else "Traditional",
                "X-Upscale-Factor": str(upscale),
                "X-Success": str(success)
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error en gfpgan_enhance_endpoint: {e}")
        raise HTTPException(status_code=500, detail=f"Error al procesar imagen: {str(e)}")
