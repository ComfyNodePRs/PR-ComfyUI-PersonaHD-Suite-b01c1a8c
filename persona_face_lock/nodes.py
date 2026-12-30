"""ComfyUI single-image face crop, composite verification and lighting nodes."""
from dataclasses import asdict
import json
import time

import numpy as np
import torch

from .face_geometry import load_face_models, detect_face, compute_crop_meta, warp_crop, build_occlusion_mask, _token, _transforms, _freeze_meta
from .compositing import composite_crop, verify_composite
from .vision_director import DirectorContext, DirectorResult, create_backend


def _image(tensor, shape=None):
    if isinstance(tensor, torch.Tensor) and tensor.ndim == 4 and tensor.shape[0] != 1:
        raise ValueError("batch_unsupported")
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 4 or tensor.shape[0] != 1 or tensor.shape[-1] not in (3, 4):
        raise ValueError("expected one RGB or RGBA image")
    if not tensor.is_floating_point() or min(tensor.shape[1:3]) < 1:
        raise ValueError("invalid image shape or type")
    result = tensor.detach().to(device="cpu", dtype=torch.float32).numpy()[0].copy()
    lo, hi = result.min(), result.max()
    if not np.isfinite(result).all() or not (np.float32(-.05) <= lo <= hi <= np.float32(1.05)):
        raise ValueError("image_out_of_range")
    if result.shape[-1] == 4:
        result = result[..., :3].copy()
    if lo < 0 or hi > 1:
        np.clip(result, 0, 1, out=result)
    if shape is not None and result.shape != shape:
        raise ValueError("invalid crop shape")
    return result


def _mask(tensor, hw=(1024, 1024), require_nonempty=True):
    if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != (1, *hw):
        raise ValueError("invalid mask shape")
    result = tensor.detach().to(device="cpu", dtype=torch.float32).numpy()[0].copy()
    if not np.isfinite(result).all() or (result < 0).any() or (result > 1).any():
        raise ValueError("invalid mask values")
    if require_nonempty and not (result > 0).any():
        raise ValueError("empty_safe_mask")
    return result


def _validate_meta(original, meta, *, token_verified=False):
    if isinstance(meta, dict) and meta.get('valid') is False:
        raise ValueError(meta.get('reason') or 'meta_mismatch')
    if not isinstance(meta, dict) or meta.get("version") != 1 or meta.get("valid") is not True:
        raise ValueError("meta_mismatch")
    if tuple(meta.get("source_hw", ())) != original.shape[:2] or not isinstance(meta.get("source_token"), str):
        raise ValueError("meta_mismatch")
    try:
        _transforms(meta, original.shape[:2])
    except ValueError:
        raise ValueError("meta_mismatch") from None
    if not token_verified and meta['source_token'] != _token(original):
        raise ValueError("meta_mismatch")
    hard = np.asarray(meta.get('protected_crop'))
    if hard.shape != (1024, 1024) or hard.dtype != bool:
        raise ValueError("meta_mismatch")
    return meta


def _failure(reference, reason="invalid_input"):
    return {"schema_version": 1, "status": "invalid_input", "passed": False,
            "reference_supplied": bool(reference), "identity_verified": False, "reason": reason,
            "metrics": dict.fromkeys(('cosine', 'best_cosine', 'cheek_l8', 'cheek_a8', 'skin_flag'))}


def _reason(error, fallback='invalid_input'):
    reason = str(error)
    known = ('models_unavailable', 'empty_safe_mask', 'batch_unsupported', 'meta_mismatch',
             'edited_out_of_range', 'image_out_of_range', 'no_face', 'empty_projected_mask')
    return reason if reason in known else fallback


def _json(value):
    def convert(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError("unsupported JSON value")
    return json.dumps(value, default=convert, allow_nan=False)


class PersonaFaceCropHD:
    CATEGORY = "image/persona/hd"
    FUNCTION = "crop"
    RETURN_TYPES = ("IMAGE", "MASK", "PFL_CROP_META")
    RETURN_NAMES = ("face_crop_1024", "occlusion_mask", "crop_meta")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "align_roll": ("BOOLEAN", {"default": False})},
                "optional": {"protect_mask": ("MASK",)}}

    def crop(self, image, align_roll=False, protect_mask=None):
        try:
            source = _image(image)
            protect = None if protect_mask is None else _mask(protect_mask, source.shape[:2], False)
            import folder_paths
            models = load_face_models(folder_paths.models_dir)
            face = detect_face(source, models)
            if face is None:
                raise ValueError("no_face")
            meta = compute_crop_meta(source, face, align_roll=align_roll)
            _validate_meta(source, meta, token_verified=True)
            crop = warp_crop(source, meta, token_verified=True)
            mask, protected = build_occlusion_mask(crop, meta, protect_mask=protect)
            if crop.shape != (1024, 1024, 3) or mask.shape != (1024, 1024) or protected.shape != (1024, 1024):
                raise ValueError("invalid_crop")
            if not np.isfinite(crop).all() or not np.isfinite(mask).all() or not (mask > 0).any():
                raise ValueError("empty_safe_mask")
            meta = _freeze_meta({**meta, "protected_crop": np.asarray(protected, dtype=bool).copy(),
                                 "protected_source": None if protect is None else (protect > .5)})
            return (torch.from_numpy(np.asarray(crop, dtype=np.float32).copy()[None]),
                    torch.from_numpy(np.asarray(mask, dtype=np.float32).copy()[None]), meta)
        except Exception as error:
            reason = "models_unavailable" if isinstance(error, (FileNotFoundError, ImportError)) else "crop_unavailable"
            reason = _reason(error, reason)
            return (torch.zeros((1, 1024, 1024, 3)), torch.zeros((1, 1024, 1024)),
                    {"version": 1, "valid": False, "reason": reason})


class PersonaFaceCompositeVerifyHD:
    CATEGORY = "image/persona/hd"
    FUNCTION = "composite_verify"
    RETURN_TYPES = ("IMAGE", "STRING", "BOOLEAN")
    RETURN_NAMES = ("image", "verdict_json", "passed")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"original": ("IMAGE",), "edited_crop": ("IMAGE",), "occlusion_mask": ("MASK",),
                             "crop_meta": ("PFL_CROP_META",)},
                "optional": {"reference_embedding_path": ("STRING", {"default": ""})}}

    def composite_verify(self, original, edited_crop, occlusion_mask, crop_meta, reference_embedding_path=""):
        try:
            if isinstance(crop_meta, dict) and crop_meta.get('valid') is False:
                reason = crop_meta.get('reason') or 'meta_mismatch'
                verdict = _failure(reference_embedding_path, reason)
                if reason == 'no_face':
                    verdict['status'] = 'no_face'
                verdict['metrics'].update(dict.fromkeys(
                    ('verdict', 'cosine_centroid', 'drift_count', 'skin_flag', 'cheek_lab')))
                return original, _json(verdict), False
            source = _image(original)
            try:
                crop = _image(edited_crop, (1024, 1024, 3))
            except ValueError as error:
                if str(error) == 'image_out_of_range':
                    raise ValueError('edited_out_of_range') from None
                raise
            mask = _mask(occlusion_mask)
            _validate_meta(source, crop_meta)
            composed = composite_crop(source, crop, mask, crop_meta, token_verified=True)
            if composed.shape != source.shape or not np.isfinite(composed).all():
                raise ValueError("invalid composite")
            verdict = dict(verify_composite(composed, reference_embedding_path))
            passed = verdict.get("passed") is True
            verdict["passed"] = passed
            encoded = _json(verdict)
            # A no-face result must preserve the caller's exact original tensor.
            if verdict.get("status") in ("no_face", "invalid_input"):
                verdict["passed"] = False
                return original, _json(verdict), False
            result = torch.from_numpy(np.asarray(composed, dtype=np.float32).copy()[None]).to(original)
            return result, encoded, passed
        except Exception as error:
            return original, _json(_failure(reference_embedding_path, _reason(error))), False


class PersonaVisionDirectorHD:
    CATEGORY = "image/persona/hd"
    OUTPUT_NODE = True
    FUNCTION = "direct"
    RETURN_TYPES = ("STRING", "FLOAT", "FLOAT", "FLOAT", "STRING", "BOOLEAN")
    RETURN_NAMES = ("director_json", "relight_x", "relight_y", "relight_strength", "suggested_prompt", "passed")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"original": ("IMAGE",), "face_crop_1024": ("IMAGE",),
                             "occlusion_mask": ("MASK",), "crop_meta": ("PFL_CROP_META",),
                             "backend": (["pure_math", "gemini_face_crop"], {"default": "pure_math"}),
                             "cloud_sfw_confirmed": ("BOOLEAN", {"default": False}),
                             "collarbone_y": ("INT", {"default": -1, "min": -1, "max": 65535})},
                "optional": {"verdict_json": ("STRING", {"default": ""})}}

    def direct(self, original, face_crop_1024, occlusion_mask, crop_meta, backend="pure_math",
               cloud_sfw_confirmed=False, collarbone_y=-1, verdict_json=""):
        started = time.perf_counter()
        try:
            source = _image(original)
            crop = _image(face_crop_1024, (1024, 1024, 3))
            mask = _mask(occlusion_mask)
            _validate_meta(source, crop_meta)
            verdict = json.loads(verdict_json) if verdict_json else {}
            if not isinstance(verdict, dict):
                raise ValueError("invalid verdict")
            context = DirectorContext(source, crop, mask, crop_meta, verdict, cloud_sfw_confirmed,
                                      collarbone_y, token_verified=True)
            result = create_backend(backend).analyze(context)
            payload = asdict(result)
            payload.update(schema_version=1, timing_ms=(time.perf_counter() - started) * 1000)
            return (_json(payload), result.relight_x, result.relight_y, result.relight_strength,
                    result.suggested_prompt, result.passed)
        except Exception as error:
            reason = (crop_meta.get('reason') if isinstance(crop_meta, dict) and crop_meta.get('valid') is False
                      else _reason(error))
            result = DirectorResult(backend, "none", reason, 0.0, 0.0, 0.0, "", False, _failure('none', reason)['metrics'])
            payload = asdict(result)
            payload.update(schema_version=1, timing_ms=(time.perf_counter() - started) * 1000)
            return _json(payload), 0.0, 0.0, 0.0, "", False
