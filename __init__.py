"""PersonaHD Suite registration. Inference models are loaded only on execution."""
from . import persona_face_lock, persona_body_skin, camera_optics_unifier, persona_video_facelock

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
for _package in (persona_face_lock, persona_body_skin, camera_optics_unifier, persona_video_facelock):
    _duplicates = NODE_CLASS_MAPPINGS.keys() & _package.NODE_CLASS_MAPPINGS.keys()
    if _duplicates:
        raise RuntimeError(f"Duplicate node registration keys: {sorted(_duplicates)}")
    NODE_CLASS_MAPPINGS.update(_package.NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_package.NODE_DISPLAY_NAME_MAPPINGS)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
