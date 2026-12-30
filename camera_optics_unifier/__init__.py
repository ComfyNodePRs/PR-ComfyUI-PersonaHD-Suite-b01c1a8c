"""ComfyUI registration for the two CPU optics nodes."""
from .nodes import CameraOpticsUnifierHD as _CameraOpticsUnifierHD, SkinGridAuditHD as _SkinGridAuditHD

NODE_CLASS_MAPPINGS = {
    'CameraOpticsUnifierHD': _CameraOpticsUnifierHD,
    'SkinGridAuditHD': _SkinGridAuditHD,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    'CameraOpticsUnifierHD': 'Camera Optics Unifier HD',
    'SkinGridAuditHD': 'Skin Grid Audit HD',
}

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
