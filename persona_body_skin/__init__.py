"""ComfyUI registration; importing this package performs no image/device work."""

from .nodes import PersonaBodySkinHD, BodySkinAuditHD

NODE_CLASS_MAPPINGS = {'PersonaBodySkinHD': PersonaBodySkinHD, 'BodySkinAuditHD': BodySkinAuditHD}
NODE_DISPLAY_NAME_MAPPINGS = {'PersonaBodySkinHD': 'Persona Body Skin HD', 'BodySkinAuditHD': 'Body Skin Audit HD'}
__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
