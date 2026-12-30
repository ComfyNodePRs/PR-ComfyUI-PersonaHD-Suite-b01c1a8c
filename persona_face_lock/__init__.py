"""Persona HD ComfyUI node registration."""
from .nodes import PersonaFaceCropHD as _Crop, PersonaFaceCompositeVerifyHD as _Composite, PersonaVisionDirectorHD as _Director

NODE_CLASS_MAPPINGS = {
    "PersonaFaceCropHD": _Crop,
    "PersonaFaceCompositeVerifyHD": _Composite,
    "PersonaVisionDirectorHD": _Director,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PersonaFaceCropHD": "Persona Face Crop HD",
    "PersonaFaceCompositeVerifyHD": "Persona Face Composite Verify HD",
    "PersonaVisionDirectorHD": "Persona Vision Director HD",
}
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
