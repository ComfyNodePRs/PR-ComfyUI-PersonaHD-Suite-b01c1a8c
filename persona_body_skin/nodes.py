"""CPU-only ComfyUI adapters with atomic batches and bounded JSON reports."""

import json
import math
from numbers import Real
from time import perf_counter

import cv2
import numpy as np
import torch

from .skin_masking import BodySkinError, build_protection_masks, normalize_crop_meta
from .specular_evenness import apply_specular_evenness
from .ambient_contact import apply_ambient_contact


_ERRORS = frozenset(("E_IMAGE", "E_DEVICE", "E_CONTROL", "E_CROP_META", "E_NUMERIC", "E_INTERNAL"))
_WARNINGS = frozenset(("W_NO_FACE", "W_NO_SKIN", "W_NO_AMBIENT", "W_NO_CONTACT", "W_BUDGET"))
_DEFAULTS = {
    "matte_skin_control": 0.35,
    "skin_evenness": 0.25,
    "ambient_bounce_strength": 0.15,
    "contact_shadow_depth": 0.10,
}


_FRAME_KEYS = frozenset(("index", "width", "height", "skin_fraction", "face_source",
                         "face_core_max_delta", "protected_max_delta", "texture_retention",
                         "elapsed_ms", "codes"))


def _report_number(value, *, nullable=False, integer=False, minimum=0, maximum=None):
    if nullable and value is None:
        return
    types = (int,) if integer else (int, float)
    if (type(value) not in types or not math.isfinite(value) or value < minimum
            or (maximum is not None and value > maximum)):
        raise ValueError("Invalid report number")


def _report_codes(codes):
    if not isinstance(codes, (list, tuple, set, frozenset)) or any(
            type(code) is not str or code not in (_ERRORS | _WARNINGS) for code in codes):
        raise ValueError("Invalid report code")
    return sorted(set(codes))


def make_report(node, status, codes, frames, controls, elapsed_ms, **unknown):
    """Serialize only the public v1 envelope; invalid values fail closed."""
    if (unknown or type(node) is not str or type(status) is not str
            or node not in ("PersonaBodySkinHD", "BodySkinAuditHD")
            or status not in ("ok", "warning", "error")):
        raise ValueError("Invalid report identity")
    codes = _report_codes(codes)
    if (type(frames) is not list or type(controls) is not dict
            or (status == "ok" and codes)
            or (status == "warning" and (not codes or set(codes) & _ERRORS))
            or (status == "error" and (not set(codes) & _ERRORS or frames))):
        raise ValueError("Invalid report status")
    _report_number(elapsed_ms)
    if node == "BodySkinAuditHD" or status == "error":
        if controls:
            raise ValueError("Invalid report controls")
    else:
        if set(controls) != set(_DEFAULTS):
            raise ValueError("Invalid report controls")
        for value in controls.values():
            if type(value) is not float:
                raise ValueError("Invalid report control type")
            _report_number(value, maximum=1)
    for frame in frames:
        if type(frame) is not dict or set(frame) != _FRAME_KEYS:
            raise ValueError("Invalid report frame keys")
        _report_number(frame["index"], integer=True)
        for key in ("width", "height"):
            _report_number(frame[key], integer=True, minimum=16)
        _report_number(frame["skin_fraction"], maximum=1)
        _report_number(frame["elapsed_ms"])
        if frame["face_source"] not in ("crop_meta", "heuristic", "none"):
            raise ValueError("Invalid report face source")
        frame_codes = _report_codes(frame["codes"])
        if type(frame["codes"]) is not list or frame["codes"] != frame_codes or set(frame_codes) & _ERRORS:
            raise ValueError("Invalid frame codes")
        for key in ("face_core_max_delta", "protected_max_delta", "texture_retention"):
            value = frame[key]
            if value is not None and (type(value) is not float or node == "BodySkinAuditHD"):
                raise ValueError("Invalid report metric")
            _report_number(value, nullable=True)
    return json.dumps({
        "schema_version": 1, "node": node, "status": status, "codes": codes,
        "frames": frames, "controls": controls, "elapsed_ms": float(elapsed_ms),
    }, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _elapsed(start):
    return max(0.0, (perf_counter() - start) * 1000.0)


def _zero_mask(image):
    shape = (1, 1, 1)
    if isinstance(image, torch.Tensor) and image.ndim == 4:
        shape = tuple(image.shape[:3])
    return torch.zeros(shape, dtype=torch.float32, device="cpu")


def _validate_image(image):
    if not isinstance(image, torch.Tensor):
        raise BodySkinError("E_IMAGE", "Expected an image tensor")
    if image.device.type != "cpu":
        raise BodySkinError("E_DEVICE", "Expected a CPU tensor")
    if (image.dtype != torch.float32 or image.ndim != 4 or image.shape[0] < 1
            or image.shape[1] < 16 or image.shape[2] < 16 or image.shape[3] != 3
            or image.layout != torch.strided):
        raise BodySkinError("E_IMAGE", "Invalid image format")
    array = image.detach().numpy()
    if (not np.isfinite(array).all() or array.min() < np.float32(-0.05)
            or array.max() > np.float32(1.05)):
        raise BodySkinError("E_IMAGE", "Invalid image values")
    # Tensor-backed NumPy arrays share storage; clamp only an independent copy.
    return np.clip(array.copy(), 0.0, 1.0)


def _validate_controls(controls):
    result = {}
    for name, value in controls.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise BodySkinError("E_CONTROL", "Expected a numeric control")
        try:
            value = float(value)
        except (OverflowError, ValueError, TypeError):
            raise BodySkinError("E_CONTROL", "Invalid control value") from None
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise BodySkinError("E_CONTROL", "Invalid control value")
        result[name] = value
    return result


def _warnings(codes):
    return {"W_NO_FACE" if code == "W_NO_FACE_META" else code for code in codes} & _WARNINGS


def _check_array(array, shape):
    if (not isinstance(array, np.ndarray) or array.shape != shape
            or array.dtype != np.float32 or not np.isfinite(array).all()
            or array.min() < 0.0 or array.max() > 1.0):
        raise BodySkinError("E_NUMERIC", "Invalid processing result")


def _texture_retention(before, after, skin):
    """RMS ratio of sigma-1.2 high-pass luminance on eroded unclipped skin."""
    support = (skin > 0).astype(np.uint8)
    x, y, width, height = cv2.boundingRect(support)
    if not width or not height:
        return None
    # Eight pixels exceed the sigma-1.2 Gaussian radius, preserving the exact
    # full-image result inside support while avoiding work far from the body.
    left, top = max(0, x - 8), max(0, y - 8)
    right, bottom = min(skin.shape[1], x + width + 8), min(skin.shape[0], y + height + 8)
    before, after = before[top:bottom, left:right], after[top:bottom, left:right]
    support = support[top:bottom, left:right]
    low = float(np.nextafter(np.float32(0), np.float32(1)))
    high = float(np.nextafter(np.float32(1), np.float32(0)))
    support = cv2.bitwise_and(support, cv2.inRange(before, (low,) * 3, (high,) * 3))
    support = cv2.bitwise_and(support, cv2.inRange(after, (low,) * 3, (high,) * 3))
    support = cv2.erode(support, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if not support.any():
        return None
    rms = []
    for rgb in (before, after):
        luminance = cv2.transform(rgb, np.array([[0.2126, 0.7152, 0.0722]], dtype=np.float32))
        highpass = luminance - cv2.GaussianBlur(luminance, (0, 0), 1.2)
        rms.append(math.sqrt(max(0.0, cv2.mean(highpass * highpass, mask=support)[0])))
    return None if rms[0] < 1e-6 else float(rms[1] / max(rms[0], 1e-6))


def _fatal_report(node, code, start):
    try:
        return make_report(node, "error", [code], [], {}, _elapsed(start))
    except Exception:
        # Literal fallback also works when the JSON serializer itself has failed.
        if node == "BodySkinAuditHD":
            return '{"codes":["E_INTERNAL"],"controls":{},"elapsed_ms":0.0,"frames":[],"node":"BodySkinAuditHD","schema_version":1,"status":"error"}'
        return '{"codes":["E_INTERNAL"],"controls":{},"elapsed_ms":0.0,"frames":[],"node":"PersonaBodySkinHD","schema_version":1,"status":"error"}'


def _run(image, crop_meta, controls, *, audit):
    start = perf_counter()
    node = "BodySkinAuditHD" if audit else "PersonaBodySkinHD"
    try:
        array = _validate_image(image)
        controls = {} if audit else _validate_controls(controls)
        # Validate ALL metadata before starting corrections on any frame.
        for index in range(len(array)):
            normalize_crop_meta(crop_meta, array.shape, frame_index=index)
        frames, masks, results = [], [], []
        all_codes = set()
        correct = not audit and any(controls.values())
        for index, original in enumerate(array):
            frame_start = perf_counter()
            # Core functions never receive a writable alias of the input tensor.
            working = original.copy()
            skin, face, warnings = build_protection_masks(working, crop_meta, frame_index=index)
            _check_array(skin, original.shape[:2])
            _check_array(face, original.shape[:2])
            codes = _warnings(warnings)
            has_face = bool((face == 1).any())
            if not has_face:
                codes.add("W_NO_FACE")
            if not skin.any():
                codes.add("W_NO_SKIN")
            texture = None
            if correct:
                working = apply_specular_evenness(
                    working, skin, matte_skin_control=controls["matte_skin_control"],
                    skin_evenness=controls["skin_evenness"],
                )
                _check_array(working, original.shape)
                working, warnings = apply_ambient_contact(
                    working, skin, face, ambient_bounce_strength=controls["ambient_bounce_strength"],
                    contact_shadow_depth=controls["contact_shadow_depth"],
                )
                codes.update(_warnings(warnings))
                _check_array(working, original.shape)
                cv2.copyTo(original, (skin == 0).astype(np.uint8), working)
                texture = _texture_retention(original, working, skin)
                if texture is not None and texture < 0.97:
                    raise BodySkinError("E_NUMERIC", "Texture preservation check failed")
            else:
                working = original
                if not audit:
                    texture = _texture_retention(original, original, skin)
            face_delta = float(cv2.norm(working, original, cv2.NORM_INF, mask=(face == 1).astype(np.uint8))) if has_face and not audit else None
            protected_delta = None if audit else float(cv2.norm(working, original, cv2.NORM_INF, mask=(skin == 0).astype(np.uint8)))
            if not audit and ((face_delta is not None and face_delta > 0.001) or protected_delta != 0.0):
                raise BodySkinError("E_NUMERIC", "Protection check failed")
            elapsed = _elapsed(frame_start)
            if elapsed > 150.0:
                codes.add("W_BUDGET")
            frames.append({
                "index": index, "width": int(original.shape[1]), "height": int(original.shape[0]),
                "skin_fraction": float(np.mean(skin > 0)),
                "face_source": ("crop_meta" if crop_meta is not None else "heuristic") if has_face else "none",
                "face_core_max_delta": face_delta, "protected_max_delta": protected_delta,
                "texture_retention": texture, "elapsed_ms": elapsed, "codes": sorted(codes),
            })
            all_codes.update(codes)
            masks.append(skin)
            if correct:
                results.append(working)
        mask = torch.from_numpy(masks[0][None] if len(masks) == 1 else np.stack(masks))
        output = image
        if correct:
            output = torch.from_numpy(results[0][None] if len(results) == 1 else np.stack(results))
        elif not audit and not np.array_equal(array, image.detach().numpy()):
            output = torch.from_numpy(array)
        report = make_report(node, "warning" if all_codes else "ok", all_codes, frames, controls, _elapsed(start))
        return (mask, report) if audit else (output, mask, report)
    except Exception as error:
        code = error.code if isinstance(error, BodySkinError) and error.code in _ERRORS else "E_INTERNAL"
        mask = _zero_mask(image)
        report = _fatal_report(node, code, start)
        return (mask, report) if audit else (image, mask, report)


class PersonaBodySkinHD:
    CATEGORY = "Persona/BodySkinHD"
    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "skin_mask", "report")

    @classmethod
    def INPUT_TYPES(cls):
        required = {"image": ("IMAGE",)}
        required.update({name: ("FLOAT", {"default": default, "min": 0.0, "max": 1.0, "step": 0.01})
                         for name, default in _DEFAULTS.items()})
        return {"required": required, "optional": {"crop_meta": ("PFL_CROP_META",)}}

    def apply(self, image, matte_skin_control=0.35, skin_evenness=0.25,
              ambient_bounce_strength=0.15, contact_shadow_depth=0.10, crop_meta=None):
        return _run(image, crop_meta, {
            "matte_skin_control": matte_skin_control, "skin_evenness": skin_evenness,
            "ambient_bounce_strength": ambient_bounce_strength, "contact_shadow_depth": contact_shadow_depth,
        }, audit=False)


class BodySkinAuditHD:
    CATEGORY = "Persona/BodySkinHD"
    FUNCTION = "audit"
    RETURN_TYPES = ("MASK", "STRING")
    RETURN_NAMES = ("skin_mask", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",)}, "optional": {"crop_meta": ("PFL_CROP_META",)}}

    def audit(self, image, crop_meta=None):
        return _run(image, crop_meta, {}, audit=True)
