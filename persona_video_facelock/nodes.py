"""CPU IMAGE boundaries for Persona video nodes.

Model modules and even torch are imported only while executing a node. The
replaceable get_backend factory is the sole route to a cached model backend.
"""
import json
import math
from numbers import Integral, Real
from pathlib import Path
from threading import RLock


_BACKEND_CACHE = {}
_DETECTOR_CACHE = {}
_BACKEND_CACHE_LOCK = RLock()
_MODELS = ["reswapper_256.onnx", "inswapper_128.onnx"]
_PROVIDERS = ["CPUExecutionProvider", "auto"]


def _core():
    from . import video_facelock_core
    return video_facelock_core


def _color():
    from . import video_color_lock
    return video_color_lock


def get_backend(model_name="reswapper_256.onnx", provider="CPUExecutionProvider"):
    """Share resolved swapper sessions and one lazy detector per provider/root."""
    with _BACKEND_CACHE_LOCK:
        request_key = (model_name, provider)
        if request_key in _BACKEND_CACHE:
            return _BACKEND_CACHE[request_key]
        core = _core()
        backend = core.InsightFaceOnnxBackend(model_name=model_name, provider=provider)
        # Injected inference adapters may be opaque objects without filesystem
        # or provider resolution. Their caller-supplied names remain their keys.
        if not hasattr(backend, "_model_path"):
            _BACKEND_CACHE[request_key] = backend
            return backend
        resolved_provider = backend._resolve_provider() if provider == "auto" else provider
        try:
            path = backend._model_path()
        except core.BackendError as exc:
            if exc.code != "missing_model_asset":
                raise
            # Construction stays lazy even on installations without models.
            path = Path(backend.models_dir) / model_name
        key = (str(path.resolve()), resolved_provider)
        if key not in _BACKEND_CACHE:
            detector_key = (str(Path(backend.models_dir).resolve()), resolved_provider)
            owner = _DETECTOR_CACHE.setdefault(detector_key, backend)
            if owner is not backend:
                backend._detector_source = owner
            backend.provider = resolved_provider
            _BACKEND_CACHE[key] = backend
        return _BACKEND_CACHE[key]


def clear_backend_cache():
    """Release cached references; subsequent execution constructs a new backend."""
    with _BACKEND_CACHE_LOCK:
        _BACKEND_CACHE.clear()
        _DETECTOR_CACHE.clear()


class _ValidationError(ValueError):
    code = "validation_error"


class _ReportedError(RuntimeError):
    def __init__(self, report):
        self.report = report
        errors = report.get("errors")
        detail = errors[0] if isinstance(errors, (list, tuple)) and errors else report.get("error")
        if isinstance(detail, dict):
            self.code = detail.get("code", "backend_error")
            message = detail.get("message", "Backend reported failure")
        else:
            self.code = report.get("error_code", "backend_error")
            message = "; ".join(str(item) for item in errors) if isinstance(errors, (list, tuple)) and errors else detail or "Backend reported failure"
        super().__init__(str(message))


def _image(value, name):
    import torch
    if not isinstance(value, torch.Tensor):
        raise _ValidationError(f"{name} must be a torch.Tensor")
    if value.device.type != "cpu" or value.dtype != torch.float32:
        raise _ValidationError(f"{name} must be CPU torch.float32")
    if value.ndim != 4 or any(size < 1 for size in value.shape[:3]) or value.shape[3] != 3:
        raise _ValidationError(f"{name} must have nonempty shape [B,H,W,3]")
    if value.layout != torch.strided:
        raise _ValidationError(f"{name} must be a dense tensor")
    if not torch.isfinite(value).all().item():
        raise _ValidationError(f"{name} contains NaN or infinity")
    # Tensor comparisons cast bounds to float32, accepting the exact endpoints.
    if (value < -0.05).any().item() or (value > 1.05).any().item():
        raise _ValidationError(f"{name} values must lie within [-0.05, 1.05]")
    return value.detach().clone().clamp_(0.0, 1.0).contiguous()


def _anchor(value, warnings):
    image = _image(value, "anchor_image")
    if image.shape[0] > 1:
        warnings.append("Extra anchor images ignored; using anchor_image[0].")
    return image[0].numpy()


def _controls(cls, values):
    """Validate the same bounds presented by ComfyUI, before loading a backend."""
    schema = cls.INPUT_TYPES()
    for name, value in values.items():
        kind, options = (schema.get("required", {}) | schema.get("optional", {}) |
                         getattr(cls, "EXECUTION_OPTIONS", {}))[name]
        if isinstance(kind, list):
            if not isinstance(value, str) or value not in kind:
                raise _ValidationError(f"{name} must be one of {kind}")
        elif kind == "STRING":
            if not isinstance(value, str):
                raise _ValidationError(f"{name} must be a string")
        elif (isinstance(value, bool) or not isinstance(value, Real)
              or (kind == "INT" and not isinstance(value, Integral))
              or not math.isfinite(value) or not options["min"] <= value <= options["max"]):
            raise _ValidationError(f"{name} must be finite {kind} in [{options['min']}, {options['max']}]")


def _json_safe(value):
    """Normalize numeric report scalars and unknown/nonfinite metrics to JSON."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    return str(value)


def _report(report=None, *, warnings=(), error=None, usable_bridge=None, persona_name=None,
            node=None):
    data = dict(report or getattr(error, "report", {}))
    if error is None and (data.get("status") in ("error", "failed") or data.get("ok") is False
                          or data.get("success") is False):
        raise _ReportedError(data)
    prior_warnings = data.get("warnings", [])
    if not isinstance(prior_warnings, (list, tuple)):
        prior_warnings = [prior_warnings]
    data["warnings"] = list(prior_warnings) + list(warnings)
    data.setdefault("schema_version", 1)
    data.setdefault("node", node or "PersonaVideo")
    data.setdefault("stage", "validation" if isinstance(error, _ValidationError) else "backend" if error else "complete")
    data.setdefault("errors", [])
    data.setdefault("metrics", {})
    data.setdefault("status", "ok")
    if error is not None:
        data["status"] = "error"
        data["error"] = {"code": str(getattr(error, "code", "backend_error")), "message": str(error)}
        if not data["errors"]:
            data["errors"] = [str(error)]
    if usable_bridge is not None:
        data["usable_bridge"] = usable_bridge
        metrics = data.get("metrics")
        data["metrics"] = {**(metrics if isinstance(metrics, dict) else {}), "usable_bridge": usable_bridge}
    if persona_name is not None:
        data["persona_name"] = persona_name
    if node == "PersonaVideoFaceLockHD":
        data.setdefault("model_resolved", None)
        data.setdefault("model_fallback", False)
        data.setdefault("provider_resolved", None)
        # Preserve the three output sockets. The JSON string can be passed to
        # initial_ema_json on the next chunk; null represents an empty state.
        data["final_ema_json"] = json.dumps(_json_safe(data["metrics"].get("final_ema_kps")), allow_nan=False)
    return json.dumps(_json_safe(data), sort_keys=True, allow_nan=False)


def _zero_mask(images):
    import torch
    shape = (0, 0, 0)
    if isinstance(images, torch.Tensor) and images.ndim == 4 and all(x > 0 for x in images.shape[:3]):
        shape = tuple(images.shape[:3])
    return torch.zeros(shape, dtype=torch.float32, device="cpu")


def _output_images(array, expected_shape):
    import numpy as np
    import torch
    result = torch.from_numpy(np.array(array, dtype=np.float32, copy=True))
    if tuple(result.shape) != tuple(expected_shape):
        raise RuntimeError("Backend returned an invalid frame shape")
    return _image(result, "backend output")


def _output_mask(array, expected_shape):
    import numpy as np
    import torch
    result = torch.from_numpy(np.array(array, dtype=np.float32, copy=True))
    if (tuple(result.shape) != tuple(expected_shape) or not torch.isfinite(result).all().item()
            or (result < 0).any().item() or (result > 1).any().item()):
        raise RuntimeError("Backend returned an invalid face mask")
    return result


def _float(default, low=0.0, high=1.0, step=0.01):
    return ("FLOAT", {"default": default, "min": low, "max": high, "step": step})


class PersonaVideoFaceLockHD:
    CATEGORY = "Persona/VideoHD"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("locked_frames", "face_masks", "report_json")
    FUNCTION = "execute"
    # Optional execution API controls. Keep INPUT_TYPES byte-for-byte compatible
    # with saved workflows and hosts enforcing the original registered schema.
    EXECUTION_OPTIONS = {
        "initial_ema_json": ("STRING", {"default": ""}),
        "dropout_hold_frames": ("INT", {"default": 0, "min": 0, "max": 2, "step": 1}),
        "min_target_cosine": _float(.25, -1.0, 1.0),
    }

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",), "anchor_image": ("IMAGE",),
            "model_name": (_MODELS.copy(), {"default": "reswapper_256.onnx"}),
            "blend_strength": _float(0.72), "ema_alpha": _float(0.65),
            "lab_luma_match": _float(0.85), "lab_chroma_match": _float(0.90),
            "high_frequency_detail_graft": _float(0.30),
            "ramp_frames": ("INT", {"default": 6, "min": 0, "max": 60, "step": 1}),
            "jump_reset_px": _float(40.0, 1.0, 500.0, 1.0),
            "provider": (_PROVIDERS.copy(), {"default": "CPUExecutionProvider"}),
        }, "optional": {"persona_name": ("STRING", {"default": ""})}}

    def execute(self, images, anchor_image, model_name="reswapper_256.onnx", blend_strength=0.72,
                ema_alpha=0.65, lab_luma_match=0.85, lab_chroma_match=0.90, high_frequency_detail_graft=0.30,
                ramp_frames=6, jump_reset_px=40.0, provider="CPUExecutionProvider", persona_name="",
                initial_ema_json="", dropout_hold_frames=0, min_target_cosine=.25):
        warnings = []
        try:
            frames = _image(images, "images")
            anchor = _anchor(anchor_image, warnings)
            controls = dict(model_name=model_name, blend_strength=blend_strength, ema_alpha=ema_alpha,
                            lab_luma_match=lab_luma_match, lab_chroma_match=lab_chroma_match,
                            high_frequency_detail_graft=high_frequency_detail_graft, ramp_frames=ramp_frames,
                            jump_reset_px=jump_reset_px, provider=provider, persona_name=persona_name,
                            dropout_hold_frames=dropout_hold_frames, min_target_cosine=min_target_cosine)
            _controls(type(self), controls)
            _controls(type(self), dict(initial_ema_json=initial_ema_json))
            initial = None
            if initial_ema_json.strip():
                import numpy as np
                try:
                    initial = json.loads(initial_ema_json)
                    if initial is not None:
                        initial = np.asarray(initial, dtype=np.float64)
                        if initial.shape != (5, 2) or not np.isfinite(initial).all():
                            raise ValueError("expected finite (5, 2) landmarks")
                except (ValueError, TypeError, OverflowError) as exc:
                    raise _ValidationError(f"Invalid initial_ema_json: {exc}") from exc
            core = _core()
            config = core.FaceLockConfig(**controls)
            backend = get_backend(model_name=model_name, provider=provider)
            state = {"initial_ema_kps": initial} if initial is not None else {}
            output, masks, report = core.lock_video_frames(frames.numpy(), anchor, config=config,
                                                          detector=backend, swapper=backend, **state)
            if report.get("model_resolved") is not None:
                report["model_fallback"] = report["model_resolved"] != model_name
            return (_output_images(output, frames.shape), _output_mask(masks, frames.shape[:3]),
                    _report(report, warnings=warnings, persona_name=persona_name,
                            node=type(self).__name__))
        except Exception as exc:
            return images, _zero_mask(images), _report(error=exc, warnings=warnings,
                persona_name=persona_name, node=type(self).__name__)


class PersonaVideoColorLockHD:
    CATEGORY = "Persona/VideoHD"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("color_locked_frames", "report_json")
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"reference_images": ("IMAGE",), "target_images": ("IMAGE",),
                             "strength": _float(1.0), "crispness_restore": _float(0.18, 0.0, 0.50),
                             "smooth_sigma": _float(1.2, 0.1, 5.0, 0.1)}}

    def execute(self, reference_images, target_images, strength=1.0, crispness_restore=0.18, smooth_sigma=1.2):
        try:
            frames = _image(target_images, "target_images")
            reference = _image(reference_images, "reference_images")[-1].numpy()
            controls = dict(strength=strength, crispness_restore=crispness_restore, smooth_sigma=smooth_sigma)
            _controls(type(self), controls)
            if strength == 0:
                return frames, _report({"metrics": {"bypassed": True, "strength": 0.0}}, node=type(self).__name__)
            output, report = _color().apply_video_color_lock(frames.numpy(), reference, **controls)
            return _output_images(output, frames.shape), _report(report, node=type(self).__name__)
        except Exception as exc:
            return target_images, _report(error=exc, node=type(self).__name__)


class PersonaVideoBridgeSelectHD:
    CATEGORY = "Persona/VideoHD"
    RETURN_TYPES = ("IMAGE", "IMAGE", "INT", "STRING")
    RETURN_NAMES = ("trimmed_prefix", "bridge_frame", "bridge_index", "report_json")
    FUNCTION = "execute"
    EXECUTION_OPTIONS = {"provider": (_PROVIDERS.copy(), {"default": "CPUExecutionProvider"})}

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "anchor_image": ("IMAGE",),
                             "search_start_ratio": _float(0.35), "search_end_ratio": _float(1.0),
                             "min_eye_openness": _float(0.18), "max_roll_deg": _float(20.0, 1.0, 90.0, 0.5),
                             "max_yaw_deg": _float(22.0, 1.0, 90.0, 0.5)}}

    def execute(self, images, anchor_image, search_start_ratio=0.35, search_end_ratio=1.0,
                min_eye_openness=0.18, max_roll_deg=20.0, max_yaw_deg=22.0,
                provider="CPUExecutionProvider"):
        warnings = []
        try:
            frames = _image(images, "images")
            anchor = _anchor(anchor_image, warnings)
            controls = dict(search_start_ratio=search_start_ratio, search_end_ratio=search_end_ratio,
                            min_eye_openness=min_eye_openness, max_roll_deg=max_roll_deg, max_yaw_deg=max_yaw_deg)
            _controls(type(self), controls)
            _controls(type(self), dict(provider=provider))
            if search_start_ratio > search_end_ratio:
                raise _ValidationError("search_start_ratio must not exceed search_end_ratio")
            backend = get_backend(provider=provider)
            best_idx, _, report = _core().select_best_bridge_frame(frames.numpy(), anchor, detector=backend, **controls)
            if isinstance(best_idx, bool) or not isinstance(best_idx, Integral) or not -1 <= best_idx < len(images):
                raise RuntimeError("Backend returned an invalid bridge index")
            if best_idx == -1:
                import torch
                empty = torch.empty((0, images.shape[1], images.shape[2], 3), dtype=torch.float32, device="cpu")
                return images.clone(), empty, -1, _report(report, warnings=warnings, usable_bridge=False, node=type(self).__name__)
            index = int(best_idx)
            return (images[:index + 1].clone(), images[index:index + 1].clone(), index,
                    _report(report, warnings=warnings, usable_bridge=True, node=type(self).__name__))
        except Exception as exc:
            return images, images, -1, _report(error=exc, warnings=warnings, usable_bridge=False, node=type(self).__name__)


class PersonaVideoVerifyAuditHD:
    CATEGORY = "Persona/VideoHD"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("audit_json",)
    FUNCTION = "execute"
    OUTPUT_NODE = True
    EXECUTION_OPTIONS = {"provider": (_PROVIDERS.copy(), {"default": "CPUExecutionProvider"})}

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "anchor_image": ("IMAGE",),
                             "sample_count": ("INT", {"default": 5, "min": 1, "max": 64, "step": 1}),
                             "drift_warn_threshold": _float(0.70)},
                "optional": {"persona_name": ("STRING", {"default": ""})}}

    def execute(self, images, anchor_image, sample_count=5, drift_warn_threshold=0.70, persona_name="",
                provider="CPUExecutionProvider"):
        warnings = []
        try:
            frames = _image(images, "images")
            anchor = _anchor(anchor_image, warnings)
            controls = dict(sample_count=sample_count, drift_warn_threshold=drift_warn_threshold, persona_name=persona_name)
            _controls(type(self), controls)
            _controls(type(self), dict(provider=provider))
            backend = get_backend(provider=provider)
            report = _core().audit_video_frames(frames.numpy(), anchor, detector=backend, **controls)
            return (_report(report, warnings=warnings, persona_name=persona_name, node=type(self).__name__),)
        except Exception as exc:
            return (_report(error=exc, warnings=warnings, persona_name=persona_name, node=type(self).__name__),)


class DepthTemporalSmoothHD:
    CATEGORY = "Persona/VideoHD"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("smoothed_depth",)
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "kernel_radius": ("INT", {"default": 2, "min": 0, "max": 5}),
            "global_range_lock": ("BOOLEAN", {"default": True}),
        }}

    def execute(self, images, kernel_radius=2, global_range_lock=True):
        import torch
        _controls(type(self), {"kernel_radius": kernel_radius})
        if not isinstance(global_range_lock, bool):
            raise _ValidationError("global_range_lock must be boolean")
        frames = _image(images, "images").numpy()
        result = _color().temporal_smooth_depth_batch(frames, kernel_radius, global_range_lock)
        return (torch.from_numpy(result),)


class ClipExposureStabilizeHD:
    CATEGORY = "Persona/VideoHD"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("stabilized_images",)
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "l_strength": _float(.85, step=.05),
            "ab_strength": _float(.70, step=.05),
            "ref_start_frame": ("INT", {"default": 5, "min": 0, "max": 64}),
        }}

    def execute(self, images, l_strength=.85, ab_strength=.70, ref_start_frame=5):
        import torch
        controls = dict(l_strength=l_strength, ab_strength=ab_strength, ref_start_frame=ref_start_frame)
        _controls(type(self), controls)
        frames = _image(images, "images").numpy()
        result = _color().stabilize_clip_exposure_lab(frames, **controls)
        return (torch.from_numpy(result),)


NODE_CLASS_MAPPINGS = {
    "DepthTemporalSmoothHD": DepthTemporalSmoothHD,
    "ClipExposureStabilizeHD": ClipExposureStabilizeHD,
    "PersonaVideoFaceLockHD": PersonaVideoFaceLockHD,
    "PersonaVideoColorLockHD": PersonaVideoColorLockHD,
    "PersonaVideoBridgeSelectHD": PersonaVideoBridgeSelectHD,
    "PersonaVideoVerifyAuditHD": PersonaVideoVerifyAuditHD,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "DepthTemporalSmoothHD": "Depth Temporal Smooth HD (Anti-Flicker)",
    "ClipExposureStabilizeHD": "Clip Exposure Stabilize HD (Anti-Flicker)",
    "PersonaVideoFaceLockHD": "Persona Video Face Lock HD",
    "PersonaVideoColorLockHD": "Persona Video Color Lock HD",
    "PersonaVideoBridgeSelectHD": "Persona Video Bridge Select HD",
    "PersonaVideoVerifyAuditHD": "Persona Video Verify Audit HD",
}
