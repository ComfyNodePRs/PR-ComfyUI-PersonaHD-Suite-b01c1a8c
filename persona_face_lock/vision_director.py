"""Local lighting guidance and an explicitly gated, crop-only cloud director."""
from dataclasses import dataclass
import base64
import json
import math
import os
import queue
import re
import threading
import time
from typing import Protocol
import urllib.request

import cv2
import numpy as np

from .face_geometry import warp_crop


@dataclass
class DirectorContext:
    scene_rgb: np.ndarray
    crop_rgb: np.ndarray
    mask: np.ndarray
    crop_meta: dict
    verdict: dict
    cloud_sfw_confirmed: bool = False
    collarbone_y: int = -1
    token_verified: bool = False


@dataclass
class DirectorResult:
    backend_requested: str
    backend_used: str
    fallback_reason: str
    relight_x: float
    relight_y: float
    relight_strength: float
    suggested_prompt: str
    passed: bool
    metrics: dict
    lighting_status: str = "ok"
    identity_status: str = "unverified"
    chin_y: float | None = None
    image_height: int | None = None


class VisionBackend(Protocol):
    def analyze(self, context: DirectorContext) -> DirectorResult: ...


def prepare_cloud_crop(context: DirectorContext) -> np.ndarray | None:
    """Return a detached crop redacted in source coordinates, or deny upload."""
    try:
        meta = context.crop_meta
        if context.cloud_sfw_confirmed is not True or meta.get("version") != 1 or meta.get("valid") is not True:
            return None
        source_hw = np.asarray(meta["source_hw"], dtype=np.float64)
        if source_hw.shape != (2,) or not np.isfinite(source_hw).all() or (source_hw <= 0).any() or (source_hw % 1).any():
            return None
        h, w = source_hw
        transform = np.asarray(meta["crop_to_source"], dtype=np.float64)
        if transform.shape != (3, 3) or not np.isfinite(transform).all() or abs(np.linalg.det(transform)) < 1e-12:
            return None
        landmarks = np.asarray(meta.get("landmarks_106", []), dtype=np.float64)
        if landmarks.shape == (106, 2) and np.isfinite(landmarks).all():
            chin_y = float(landmarks[:, 1].max())
        else:
            bbox = np.asarray(meta.get("face_bbox_xyxy", []), dtype=np.float64)
            if bbox.shape != (4,) or not np.isfinite(bbox).all() or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                return None
            chin_y = float(bbox[3])
        collarbone = context.collarbone_y
        if isinstance(collarbone, bool) or not isinstance(collarbone, (int, np.integer)) or not (0 <= chin_y < collarbone < h):
            return None
        crop = np.asarray(context.crop_rgb)
        if crop.shape != (1024, 1024, 3) or not np.isfinite(crop).all() or (crop < 0).any() or (crop > 1).any():
            return None
        trusted_crop = warp_crop(context.scene_rgb, meta, token_verified=context.token_verified)
        if np.mean(np.abs(crop.astype(np.float32) - trusted_crop.astype(np.float32))) > .05:
            return None
        yy, xx = np.ogrid[:1024, :1024]
        denom = transform[2, 0] * xx + transform[2, 1] * yy + transform[2, 2]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            sx = (transform[0, 0] * xx + transform[0, 1] * yy + transform[0, 2]) / denom
            sy = (transform[1, 0] * xx + transform[1, 1] * yy + transform[1, 2]) / denom
        safe = np.isfinite(sx) & np.isfinite(sy) & (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h) & (sy <= collarbone)
        if not safe.any():
            return None
        result = trusted_crop.copy()
        result[~safe] = 0.0
        return result
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError, np.linalg.LinAlgError, cv2.error):
        return None


def _biometric_ok(verdict):
    if (verdict.get("persona") in ("", "none", None) or
            verdict.get("status") in ("skipped", "unavailable") or
            verdict.get("identity_verified") is False and verdict.get("status") != "fail"):
        return None
    return verdict.get("passed") is True and verdict.get("status") not in (
        "fail", "unavailable", "invalid_input", "no_face")


def _small_rgb(rgb):
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError("invalid image")
    h, w = rgb.shape[:2]
    if max(h, w) > 256:
        scale = 256 / max(h, w)
        rgb = cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    if not np.isfinite(rgb).all():
        raise ValueError("nonfinite image")
    return np.clip(rgb, 0, 1)


def _cheek_lab(context):
    metrics = context.verdict.get("metrics") or {}
    lab = metrics.get("cheek_lab")
    if lab is not None:
        encoding = "opencv_lab8"
        if isinstance(lab, dict):
            encoding, lab = lab.get("encoding"), lab.get("values")
        values = np.asarray(lab, dtype=np.float64)
        if values.shape != (3,) or not np.isfinite(values).all():
            raise ValueError("invalid cheek LAB")
        if encoding == "cie_lab_float":
            if not 0 <= values[0] <= 100:
                raise ValueError("invalid CIE luminance")
            values = values * [255 / 100, 1, 1] + [0, 128, 128]
            # Remove conversion roundoff at the inclusive 145/182 L8 boundaries.
            values[0] = round(float(values[0]), 12)
        elif encoding != "opencv_lab8":
            raise ValueError("unknown cheek encoding")
        if (values < 0).any() or (values > 255).any():
            raise ValueError("invalid LAB range")
        return values
    rgb = _small_rgb(context.crop_rgb)
    h, w = rgb.shape[:2]
    mask = np.asarray(context.mask, dtype=np.float32)
    if mask.shape != np.asarray(context.crop_rgb).shape[:2] or not np.isfinite(mask).all():
        raise ValueError("invalid cheek mask")
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    # Sample lateral mid-face cheek regions; retain the editable mask boundary.
    cheeks = np.zeros((h, w), bool)
    cheeks[int(.42*h):int(.72*h), int(.20*w):int(.45*w)] = True
    cheeks[int(.42*h):int(.72*h), int(.55*w):int(.80*w)] = True
    selected = mask & cheeks
    if not selected.any():
        raise ValueError("empty cheek region")
    lab = cv2.cvtColor(np.rint(rgb * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    return np.median(lab[selected], axis=0)


def _surrounding_l8(context, source_crop):
    """Measure neck/surrounding skin in the source exposure, not edited cheeks."""
    rgb = _small_rgb(context.scene_rgb if source_crop is None else source_crop)
    u8 = np.rint(rgb * 255).astype(np.uint8)
    hsv = cv2.cvtColor(u8, cv2.COLOR_RGB2HSV)
    ycc = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb)
    skin = (((hsv[..., 0] <= 32) | (hsv[..., 0] >= 162)) &
            (hsv[..., 1] >= 20) & (hsv[..., 2] >= 22) &
            (ycc[..., 1] >= 125) & (ycc[..., 1] <= 180) &
            (ycc[..., 2] >= 75) & (ycc[..., 2] <= 135))
    lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB)
    if source_crop is not None:
        h, w = skin.shape
        neck = np.zeros_like(skin)
        neck[int(.72*h):int(.95*h), int(.25*w):int(.75*w)] = True
        selected = skin & neck
        if np.count_nonzero(selected) >= 16:
            return float(np.median(lab[..., 0][selected]))
        # Masked source cheeks are safer than guessing skin from a background.
        source_context = DirectorContext(context.scene_rgb, source_crop, context.mask,
                                         context.crop_meta, {})
        return float(_cheek_lab(source_context)[0])
    selected = skin if np.count_nonzero(skin) >= 16 else np.ones_like(skin)
    return float(np.median(lab[..., 0][selected]))


class PureMathBackend:
    def analyze(self, context: DirectorContext) -> DirectorResult:
        metrics, prompt = {}, []
        dx = dy = 0.0
        biometric = _biometric_ok(context.verdict)
        identity_optional = context.verdict.get("persona") in ("", "none", None)
        passed = biometric is True or identity_optional
        lighting_status = "ok"
        try:
            rgb = _small_rgb(context.scene_rgb)
            luminance = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) * 255
            h, w = luminance.shape
            if w > 1:
                dx = (float(np.median(luminance[:, w//2:])) - float(np.median(luminance[:, :w//2]))) / 255
            if h > 1:
                dy = (float(np.median(luminance[h//2:])) - float(np.median(luminance[:h//2]))) / 255
            l8, a8, b8 = map(float, _cheek_lab(context))
            metrics.update(cheek_l8=l8, cheek_l_star=l8 * 100 / 255, cheek_lab=[l8, a8, b8])
            # Use exactly the same cheek sampling/mask in the source crop.
            # If no source cheeks can be measured, avoid inventing a red cast.
            source_a8 = None
            source_crop = None
            # Verifier cheek metrics may use another region. Compare image
            # samples on BOTH sides so red-cast deltas share the same support.
            edited_context = DirectorContext(context.scene_rgb, context.crop_rgb, context.mask,
                                             context.crop_meta, {})
            edited_a8 = float(_cheek_lab(edited_context)[1])
            try:
                source_crop = warp_crop(context.scene_rgb, context.crop_meta,
                                        token_verified=context.token_verified)
                source_context = DirectorContext(context.scene_rgb, source_crop, context.mask,
                                                 context.crop_meta, {})
                source_a8 = float(_cheek_lab(source_context)[1])
            except (ValueError, TypeError, KeyError, AttributeError, cv2.error):
                pass
            delta_a8 = None if source_a8 is None else edited_a8 - source_a8
            reference_l8 = _surrounding_l8(context, source_crop)
            # Translate the neutral exposure window into the measured scene.
            # A dim warm room is valid when the cheeks agree with its neck.
            exposure_offset = reference_l8 - 163.5
            over = l8 > min(245., 182. + exposure_offset)
            under = l8 < max(20., 145. + exposure_offset)
            red = delta_a8 is not None and delta_a8 > 6.
            lighting_status = "overlit" if over else "underlit" if under else "red_cast" if red else "ok"
            metrics.update(source_cheek_a8=source_a8, delta_a8=delta_a8,
                           scene_reference_l8=reference_l8)
            metrics.update(over_bright=over, under_lit=under, red_shifted=red)
            if over:
                prompt.append("Reduce facial highlights and exposure.")
            if under:
                prompt.append("Add soft fill light to the face.")
            if red:
                prompt.append("Neutralize the red cast while preserving natural skin tone.")
            passed = passed and not (over or under or red)
        except (ValueError, TypeError, KeyError, AttributeError, cv2.error):
            passed = False
            metrics["reason"] = "invalid_lighting_input"
        identity_status = "unverified" if biometric is None else "verified" if biometric else "failed"
        metrics.update(dx=dx, dy=dy, biometric_ok=biometric,
                       lighting_status=lighting_status, identity_status=identity_status)
        return DirectorResult("pure_math", "pure_math", "", float(np.clip(2 * dx, -1, 1)),
                              float(np.clip(2 * dy, -1, 1)), float(min(.38, .38 * math.hypot(dx, dy))),
                              " ".join(prompt), bool(passed), metrics, lighting_status, identity_status)


_LIGHTING_PROMPT = (
    "Evaluate only facial lighting in this redacted crop. Do not identify the person. "
    "Return only JSON with numeric relight_x and relight_y (-1 to 1), numeric "
    "relight_strength (0 to 0.38), a short lighting-only suggested_prompt, and boolean lighting_ok."
)


def _strict_json(data):
    def reject_constant(value):
        raise ValueError("nonfinite JSON")
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result
    return json.loads(data, parse_constant=reject_constant, object_pairs_hook=pairs)


class GeminiFaceCropBackend:
    def _fallback(self, context, reason):
        result = PureMathBackend().analyze(context)
        result.backend_requested = "gemini_face_crop"
        result.fallback_reason = reason
        return result

    def analyze(self, context: DirectorContext) -> DirectorResult:
        started = time.monotonic()
        crop = prepare_cloud_crop(context)
        if crop is None:
            result = self._fallback(context, "cloud_crop_not_authorized")
            try:
                points = np.asarray(context.crop_meta.get("landmarks_106"), dtype=np.float64)
                chin = (float(points[:, 1].max()) if points.shape == (106, 2) and np.isfinite(points).all()
                        else float(context.crop_meta["face_bbox_xyxy"][3]))
                height = int(context.crop_meta["source_hw"][0])
                if np.isfinite(chin):
                    result.chin_y, result.image_height = chin, height
                    result.metrics.update(chin_y=chin, image_height=height)
            except (ValueError, TypeError, KeyError, IndexError, OverflowError):
                pass
            return result
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        model = os.environ.get("PFL_GEMINI_MODEL", "").strip()
        if not api_key or not model:
            return self._fallback(context, "cloud_configuration_missing")
        # A model is a single path segment, never a URL, query, or local path.
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", model):
            return self._fallback(context, "cloud_model_invalid")
        try:
            ok, png = cv2.imencode(".png", cv2.cvtColor(np.rint(crop * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
            if not ok:
                raise ValueError("encoding failed")
            body = {"contents": [{"parts": [{"text": _LIGHTING_PROMPT}, {"inline_data": {
                "mime_type": "image/png", "data": base64.b64encode(png).decode("ascii")}}]}],
                "generationConfig": {"responseMimeType": "application/json"}}
            request = urllib.request.Request(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
            # urllib must not forward the credential if a server redirects.
            request.add_unredirected_header("x-goog-api-key", api_key)
            mailbox = queue.Queue(maxsize=1)
            def fetch():
                try:
                    with urllib.request.urlopen(request, timeout=8.0) as response:
                        raw = response.read(65536)
                        if len(raw) >= 65536:
                            raise ValueError("response too large")
                    mailbox.put((True, raw))
                except Exception:
                    # Never transfer an exception containing credentials or response bodies.
                    mailbox.put((False, None))
            remaining = 10.0 - (time.monotonic() - started)
            if remaining <= 0:
                return self._fallback(context, "cloud_deadline_exceeded")
            threading.Thread(target=fetch, daemon=True, name="pfl-lighting-request").start()
            success, raw = mailbox.get(timeout=remaining)
            if not success:
                return self._fallback(context, "cloud_request_failed")
            envelope = _strict_json(raw)
            candidate = envelope["candidates"][0]
            if envelope.get("promptFeedback", {}).get("blockReason") or candidate.get("finishReason") != "STOP":
                raise ValueError("refused response")
            parts = candidate["content"]["parts"]
            if len(parts) != 1 or not isinstance(parts[0].get("text"), str):
                raise ValueError("invalid content")
            values = _strict_json(parts[0]["text"])
            numeric = [values[key] for key in ("relight_x", "relight_y", "relight_strength")]
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in numeric):
                raise ValueError("invalid lighting numbers")
            prompt, lighting_ok = values["suggested_prompt"], values["lighting_ok"]
            if not isinstance(prompt, str) or len(prompt) > 2048 or type(lighting_ok) is not bool:
                raise ValueError("invalid lighting fields")
            if time.monotonic() - started >= 10.0:
                return self._fallback(context, "cloud_deadline_exceeded")
            # Never echo a credential even if an untrusted response contains it.
            prompt = prompt.replace(api_key, "[redacted]")
            biometric = _biometric_ok(context.verdict)
            identity_status = "unverified" if biometric is None else "verified" if biometric else "failed"
            local = PureMathBackend().analyze(context)
            return DirectorResult("gemini_face_crop", "gemini_face_crop", "",
                                  float(np.clip(numeric[0], -1, 1)), float(np.clip(numeric[1], -1, 1)),
                                  float(np.clip(numeric[2], 0, .38)), prompt,
                                  bool(lighting_ok and (biometric is True or
                                       context.verdict.get("persona") in ("", "none", None))),
                                  {"lighting_ok": lighting_ok, "biometric_ok": biometric},
                                  local.lighting_status, identity_status)
        except queue.Empty:
            return self._fallback(context, "cloud_deadline_exceeded")
        except Exception:
            return self._fallback(context, "cloud_response_invalid")


def create_backend(name: str) -> VisionBackend:
    if name == "pure_math":
        return PureMathBackend()
    if name == "gemini_face_crop":
        return GeminiFaceCropBackend()
    raise ValueError("Unknown vision backend")
