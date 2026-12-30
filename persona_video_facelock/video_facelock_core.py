"""CPU-safe face continuity primitives with injectable, lazily loaded inference.

Images crossing the public boundary are float32 RGB. Detector/swapper images
are uint8 BGR, matching InsightFace's conventions. No model imports or model
filesystem operations occur until a backend is actually executed.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
from pathlib import Path
from threading import RLock
from typing import Protocol

import cv2
import numpy as np

from .video_color_lock import _color_stats, _number, _report as _base_report, _validate_rgb


def _default_models_dir():
    """Resolve the host model directory only when inference is requested."""
    try:
        import folder_paths
        return Path(folder_paths.models_dir) / 'insightface'
    except ImportError:
        return Path.home() / '.insightface'


def _report(node):
    report = _base_report(node)
    report.update(schema_version=1, stage='validation')
    return report


ARCFACE_DST_112 = np.array([[38.2946, 51.6963], [73.5318, 51.5014],
                            [56.0252, 71.7366], [41.5493, 92.3655],
                            [70.7299, 92.2041]], dtype=np.float32)
ARCFACE_DST_128 = ARCFACE_DST_112 + np.array([8.0, 0.0], dtype=np.float32)
ARCFACE_DST_256 = (ARCFACE_DST_112 + np.array([8.0, 0.0], dtype=np.float32)) * 2.0


@dataclass
class FaceObservation:
    bbox: np.ndarray
    kps: np.ndarray
    embedding: np.ndarray
    confidence: float
    landmarks_68: np.ndarray | None = None
    landmarks_106: np.ndarray | None = None
    yaw_deg: float | None = None
    roll_deg: float | None = None


@dataclass
class FaceLockConfig:
    model_name: str = 'reswapper_256.onnx'
    blend_strength: float = 0.72
    ema_alpha: float = 0.65
    lab_luma_match: float = 0.85
    lab_chroma_match: float = 0.90
    high_frequency_detail_graft: float = 0.30
    ramp_frames: int = 6
    jump_reset_px: float = 40.0
    provider: str = 'CPUExecutionProvider'
    persona_name: str = ''
    models_dir: str | None = None
    dropout_hold_frames: int = 0
    min_target_cosine: float = .25


class FaceDetectorProtocol(Protocol):
    def detect(self, image_bgr: np.ndarray) -> list[FaceObservation]: ...


class SwapperBackendProtocol(Protocol):
    crop_size: int
    emap: np.ndarray

    def swap(self, aligned_bgr: np.ndarray, latent: np.ndarray) -> np.ndarray: ...


class BackendError(RuntimeError):
    """A backend failure whose stable code is retained in public error reports."""
    def __init__(self, code, message):
        self.code = code
        super().__init__(f'{code}: {message}')


class InsightFaceOnnxBackend:
    """Local-only InsightFace detection/recognition and ONNX face swapping.

    Construction only stores settings. Detection uses explicit existing model
    paths rather than FaceAnalysis, whose model-pack loader can download assets.
    """
    def __init__(self, model_name='reswapper_256.onnx',
                 models_dir=None,
                 provider='CPUExecutionProvider'):
        self.model_name = model_name
        self.models_dir = str(models_dir or _default_models_dir())
        self.provider = provider
        self._session = None
        self._detector = None
        self._detector_source = None
        self._detector_lock = RLock()
        self._recognizer = None
        self._lmk106 = None
        self._lmk3d68 = None
        self._face_type = None
        self._emap = None
        self._crop_size = None
        self.provider_resolved = None
        self.model_resolved = None
        self.model_fallback = False

    def _resolve_provider(self, ort=None):
        if ort is None:
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise BackendError('backend_dependency_missing', str(exc)) from exc
        available = ort.get_available_providers()
        resolved = self.provider
        if resolved == 'auto':
            resolved = ('CPUExecutionProvider' if 'CPUExecutionProvider' in available
                        else available[0] if available else None)
        if resolved not in available or resolved is None:
            raise BackendError('provider_unavailable', str(self.provider))
        self.provider_resolved = resolved
        return resolved

    def _runtime(self):
        try:
            import onnx
            import onnxruntime
            import insightface
        except ImportError as exc:
            raise BackendError('backend_dependency_missing', str(exc)) from exc
        self._resolve_provider(onnxruntime)
        return onnx, onnxruntime, insightface

    def _model_path(self):
        if self.model_name not in {'reswapper_256.onnx', 'inswapper_128.onnx'}:
            raise BackendError('unsupported_model', str(self.model_name))
        path = Path(self.models_dir) / self.model_name
        if not path.is_file() and self.model_name == 'reswapper_256.onnx':
            path = Path(self.models_dir) / 'inswapper_128.onnx'
        if not path.is_file():
            raise BackendError('missing_model_asset', str(path))
        self.model_resolved = path.name
        self.model_fallback = path.name != self.model_name
        return path

    def _load_swapper(self):
        if self._session is not None:
            return
        path = self._model_path()
        onnx, ort, _ = self._runtime()
        model = onnx.load(str(path), load_external_data=False)
        emap = None
        names = ('emap',) if path.name == 'reswapper_256.onnx' else ('emap', 'buff2fs')
        for name in names:
            initializer = next((item for item in model.graph.initializer
                                if item.name == name and tuple(item.dims) == (512, 512)), None)
            if initializer is not None:
                emap = onnx.numpy_helper.to_array(initializer).copy()
                break
        if emap is None or emap.shape != (512, 512) or not np.isfinite(emap).all():
            raise BackendError('invalid_emap', 'expected finite named emap/buff2fs (512, 512) initializer')
        session = ort.InferenceSession(str(path), providers=[self.provider_resolved])
        inputs = session.get_inputs()
        if len(inputs) != 2:
            raise BackendError('invalid_model_inputs', 'expected image and identity inputs')
        target = next((item for item in inputs if item.name == 'target'), None)
        if target is None:
            target = next((item for item in inputs if len(item.shape) == 4), None)
        if target is None:
            raise BackendError('invalid_model_inputs', 'missing NCHW image input')
        source = next((item for item in inputs if item.name != target.name), None)
        size = 256 if path.name == 'reswapper_256.onnx' else 128
        if len(target.shape) != 4 or any(isinstance(n, int) and n != size for n in target.shape[-2:]):
            raise BackendError('invalid_crop_size', 'model crop does not match its template')
        self._target_name, self._source_name = target.name, source.name
        self._emap, self._crop_size, self._session = emap, size, session

    @property
    def crop_size(self):
        self._load_swapper()
        return self._crop_size

    @property
    def emap(self):
        self._load_swapper()
        return self._emap.copy()

    def _load_detector(self):
        with self._detector_lock:
            self._load_detector_models()

    def _load_detector_models(self):
        if self._detector is not None:
            return
        # Common local layouts are supported, without directory discovery
        # or a model-pack API that could fetch missing assets.
        roots = (Path(self.models_dir) / 'models' / 'buffalo_l',
                 Path(self.models_dir) / 'buffalo_l', Path(self.models_dir),
                 Path.home() / '.insightface' / 'models' / 'buffalo_l')
        pair = next(((root / 'det_10g.onnx', root / 'w600k_r50.onnx')
                     for root in roots if (root / 'det_10g.onnx').is_file() and
                     (root / 'w600k_r50.onnx').is_file()), None)
        if pair is None:
            raise BackendError('missing_model_asset', 'local det_10g.onnx and w600k_r50.onnx required')
        _, _, insightface = self._runtime()
        providers = [self.provider_resolved]
        detector = insightface.model_zoo.get_model(str(pair[0]), providers=providers)
        recognizer = insightface.model_zoo.get_model(str(pair[1]), providers=providers)
        ctx_id = -1 if self.provider_resolved == 'CPUExecutionProvider' else 0
        detector.prepare(ctx_id=ctx_id, input_size=(640, 640), det_thresh=.5)
        recognizer.prepare(ctx_id=ctx_id)
        landmarks = []
        for filename in ('2d106det.onnx', '1k3d68.onnx'):
            path = pair[0].parent / filename
            model = None
            if path.is_file():
                model = insightface.model_zoo.get_model(str(path), providers=providers)
                model.prepare(ctx_id=ctx_id)
            landmarks.append(model)
        if any(model is not None for model in landmarks):
            self._face_type = insightface.app.common.Face
        self._lmk106, self._lmk3d68 = landmarks
        self._detector, self._recognizer = detector, recognizer

    def detect(self, image_bgr: np.ndarray) -> list[FaceObservation]:
        if self._detector_source is not None:
            result = self._detector_source.detect(image_bgr)
            self.provider_resolved = self._detector_source.provider_resolved
            return result
        self._load_detector()
        bboxes, keypoints = self._detector.detect(image_bgr, max_num=0)
        result = []
        for bbox, kps in zip(bboxes, keypoints if keypoints is not None else []):
            transform = _similarity(kps, ARCFACE_DST_112)
            aligned = cv2.warpAffine(image_bgr, transform, (112, 112))
            embedding = np.asarray(self._recognizer.get_feat(aligned)).reshape(-1).copy()
            landmarks_106 = landmarks_68 = yaw = roll = None
            if self._face_type is not None:
                face = self._face_type(bbox=np.asarray(bbox[:4]).copy(),
                                       kps=np.asarray(kps).copy(), det_score=float(bbox[4]))
                if self._lmk106 is not None:
                    self._lmk106.get(image_bgr, face)
                    landmarks_106 = np.asarray(face.landmark_2d_106).copy()
                if self._lmk3d68 is not None:
                    self._lmk3d68.get(image_bgr, face)
                    landmarks_68 = np.asarray(face.landmark_3d_68)[:, :2].copy()
                pose = getattr(face, 'pose', None)
                if pose is not None:
                    yaw, roll = float(pose[1]), float(pose[2])
            result.append(FaceObservation(np.asarray(bbox[:4]).copy(), np.asarray(kps).copy(),
                                          embedding, float(bbox[4]), landmarks_68=landmarks_68,
                                          landmarks_106=landmarks_106, yaw_deg=yaw, roll_deg=roll))
        return result

    def swap(self, aligned_bgr: np.ndarray, latent: np.ndarray) -> np.ndarray:
        self._load_swapper()
        size = self._crop_size
        if aligned_bgr.shape != (size, size, 3):
            raise BackendError('invalid_crop', 'incorrect aligned crop shape')
        blob = cv2.dnn.blobFromImage(aligned_bgr, 1.0 / 255, (size, size),
                                     (0, 0, 0), swapRB=True)
        result = np.asarray(self._session.run(None, {
            self._target_name: blob,
            self._source_name: np.asarray(latent, dtype=np.float32).reshape(1, 512)})[0])
        if result.shape != (1, 3, size, size) or not np.isfinite(result).all():
            raise BackendError('invalid_swap_output', 'expected finite [1,3,H,W]')
        return np.rint(np.clip(result[0].transpose(1, 2, 0)[..., ::-1], 0, 1) * 255).astype(np.uint8)


def build_soft_face_mask(size: int = 256) -> np.ndarray:
    if isinstance(size, bool) or not isinstance(size, numbers.Integral) or size < 1:
        raise ValueError('size must be a positive integer')
    size = int(size)
    mask = np.zeros((size, size), np.float32)
    cv2.ellipse(mask, (size // 2, int(size * .50)),
                (int(size * .34), int(size * .38)), 0, 0, 360, 1, -1)
    return np.clip(cv2.GaussianBlur(mask, (0, 0), size * .05,
                                   borderType=cv2.BORDER_CONSTANT), 0, 1).astype(np.float32)


def _bgr_float(image):
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[-1] != 3 or
            any(n < 1 for n in image.shape)):
        raise ValueError('expected nonempty BGR image')
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255
    return _validate_rgb(image, name='BGR image')


def match_lab_color(swapped_bgr: np.ndarray, crop_bgr: np.ndarray, mask: np.ndarray,
                    luma_weight: float = .85, chroma_weight: float = .90) -> np.ndarray:
    """Match masked float CIELAB statistics, preserving the swapped image dtype."""
    swapped, crop = _bgr_float(swapped_bgr), _bgr_float(crop_bgr)
    luma_weight = _number(luma_weight, 'luma_weight', 0, 1)
    chroma_weight = _number(chroma_weight, 'chroma_weight', 0, 1)
    if (swapped.shape != crop.shape or not isinstance(mask, np.ndarray) or
            mask.shape != swapped.shape[:2] or not np.isfinite(mask).all()):
        raise ValueError('mask and image dimensions must agree and be finite')
    support = mask > .35
    if np.count_nonzero(support) < 10:
        return swapped_bgr.copy()
    lab_src = cv2.cvtColor(swapped, cv2.COLOR_BGR2LAB)
    lab_ref = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    src_values, ref_values = lab_src[support].astype(np.float64), lab_ref[support].astype(np.float64)
    mean_src, mean_ref = src_values.mean(0), ref_values.mean(0)
    std_src, std_ref = src_values.std(0), ref_values.std(0)
    gain = np.clip(std_ref / np.maximum(std_src, 1e-6), .65, 1.50)
    matched = (lab_src - mean_src) * gain + mean_ref
    weights = np.array([luma_weight, chroma_weight, chroma_weight])
    lab_out = (lab_src + weights * (matched - lab_src)).astype(np.float32)
    result = np.clip(cv2.cvtColor(lab_out, cv2.COLOR_LAB2BGR), 0, 1)
    return (np.rint(result * 255).astype(np.uint8) if swapped_bgr.dtype == np.uint8
            else result.astype(np.float32))


def _bgr(rgb):
    return np.rint(rgb[..., ::-1] * 255).astype(np.uint8)


def _unit_embedding(embedding):
    emb = np.asarray(embedding, dtype=np.float64)
    if emb.shape != (512,) or not np.isfinite(emb).all():
        raise ValueError('embedding must be a finite vector of length 512')
    norm = np.linalg.norm(emb)
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError('embedding norm must be finite and nonzero')
    return emb / norm


def _geometry(obs):
    bbox = np.asarray(obs.bbox, dtype=np.float64)
    kps = np.asarray(obs.kps, dtype=np.float64)
    if (bbox.shape != (4,) or kps.shape != (5, 2) or not np.isfinite(bbox).all() or
            not np.isfinite(kps).all() or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]):
        raise ValueError('invalid face box or five-point landmarks')
    return float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])), kps.copy()


def _anchor(detector, image):
    observations = detector.detect(_bgr(image))
    if not observations:
        raise ValueError('missing_anchor_face')
    chosen = max(enumerate(observations), key=lambda pair: (_geometry(pair[1])[0], -pair[0]))[1]
    return _unit_embedding(chosen.embedding)


def _target(observations, anchor):
    candidates = []
    for order, obs in enumerate(observations):
        try:
            area, _ = _geometry(obs)
            emb = _unit_embedding(obs.embedding)
            cosine = float(np.clip(np.dot(emb, anchor), -1, 1))
            candidates.append((cosine, area, -order, obs))
        except (ValueError, TypeError, AttributeError):
            continue
    if not candidates:
        return None, None
    best = max(candidates, key=lambda item: item[:3])
    return best[3], best[0]


def _similarity(source, destination):
    source = np.asarray(source, dtype=np.float64)
    destination = np.asarray(destination, dtype=np.float64)
    matrix = np.zeros((10, 4), np.float64)
    matrix[0::2, 0], matrix[0::2, 1], matrix[0::2, 2] = source[:, 0], -source[:, 1], 1
    matrix[1::2, 0], matrix[1::2, 1], matrix[1::2, 3] = source[:, 1], source[:, 0], 1
    params, _, rank, _ = np.linalg.lstsq(matrix, destination.ravel(), rcond=None)
    a, b, tx, ty = params
    if rank < 4 or not np.isfinite(params).all() or a * a + b * b <= 1e-12:
        raise ValueError('degenerate face alignment')
    return np.array([[a, -b, tx], [b, a, ty]], dtype=np.float64)


def _config(config):
    cfg = FaceLockConfig() if config is None else config
    if not isinstance(cfg, FaceLockConfig):
        raise ValueError('config must be FaceLockConfig')
    for name in ('blend_strength', 'ema_alpha', 'lab_luma_match', 'lab_chroma_match', 'high_frequency_detail_graft'):
        _number(getattr(cfg, name), name, 0, 1)
    _number(cfg.jump_reset_px, 'jump_reset_px', positive=True)
    _number(cfg.min_target_cosine, 'min_target_cosine', -1, 1)
    if (isinstance(cfg.dropout_hold_frames, bool) or
            not isinstance(cfg.dropout_hold_frames, numbers.Integral) or
            not 0 <= cfg.dropout_hold_frames <= 2):
        raise ValueError('dropout_hold_frames must be an integer in [0, 2]')
    if isinstance(cfg.ramp_frames, bool) or not isinstance(cfg.ramp_frames, numbers.Integral) or cfg.ramp_frames < 0:
        raise ValueError('ramp_frames must be a nonnegative integer')
    for name in ('model_name', 'provider'):
        if not isinstance(getattr(cfg, name), str) or not getattr(cfg, name):
            raise ValueError(f'{name} must be a nonempty string')
    if not isinstance(cfg.persona_name, str):
        raise ValueError('persona_name must be a string')
    if cfg.models_dir is not None and (not isinstance(cfg.models_dir, str) or not cfg.models_dir):
        raise ValueError("models_dir must be a nonempty path or None")
    return cfg


def _fallback(frames):
    original = frames.copy() if isinstance(frames, np.ndarray) else frames
    shape = frames.shape[:3] if isinstance(frames, np.ndarray) and frames.ndim == 4 else (0, 0, 0)
    return original, np.zeros(shape, dtype=np.float32)


def _failure(report, exc):
    report['status'] = 'error'
    report['errors'].append(str(exc))
    report['metrics'].update(processed_count=0, final_ema_kps=None)


def lock_video_frames(frames, anchor_image, *, config: FaceLockConfig | None = None,
                      detector=None, swapper=None, initial_ema_kps=None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Align, swap and composite a tracked identity, preserving isolated failed frames."""
    original, zero_masks = _fallback(frames)
    report = _report('PersonaVideoFaceLockHD')
    report.update(model_resolved=None, model_fallback=False, provider_resolved=None,
                  persona_name=getattr(config, 'persona_name', ''))
    detector_backend = swapper_backend = None
    metrics = report['metrics']
    metrics.update(ramp_weights=[], reset_indices=[], skipped_indices=[], processed_count=0,
                   final_ema_kps=None, held_indices=[], rejected_identity_indices=[])
    try:
        video = _validate_rgb(frames, batch=True, name='frames')
        anchor_image = _validate_rgb(anchor_image, name='anchor_image')
        cfg = _config(config)
        report['persona_name'] = cfg.persona_name
        ema = None
        if initial_ema_kps is not None:
            ema = np.array(initial_ema_kps, dtype=np.float64, copy=True)
            if ema.shape != (5, 2) or not np.isfinite(ema).all():
                raise ValueError('initial_ema_kps must be finite (5, 2)')
        backend = None
        if detector is None or swapper is None:
            backend = InsightFaceOnnxBackend(cfg.model_name, cfg.models_dir, cfg.provider)
        detector = detector if detector is not None else backend
        swapper = swapper if swapper is not None else backend
        detector_backend = detector
        swapper_backend = swapper
        report['stage'] = 'backend'
        anchor = _anchor(detector, anchor_image)
        emap = np.asarray(swapper.emap, dtype=np.float64)
        if emap.shape != (512, 512) or not np.isfinite(emap).all():
            raise ValueError('invalid_emap: expected finite (512, 512) matrix')
        latent = _unit_embedding(anchor @ emap).astype(np.float32).reshape(1, 512)
        size = swapper.crop_size
        if size not in (128, 256):
            raise ValueError('swapper crop_size must be 128 or 256')
        destination = ARCFACE_DST_256 if size == 256 else ARCFACE_DST_128
        soft_mask = build_soft_face_mask(size)
        output = video.copy()
        masks = zero_masks.copy()
        report['stage'] = 'frames'
        missed = 0
        for index, frame in enumerate(video):
            weight = cfg.blend_strength * (.35 + .65 * min(index / (cfg.ramp_frames - 1), 1.0)) if cfg.ramp_frames > 1 else cfg.blend_strength
            metrics['ramp_weights'].append(float(weight))
            try:
                obs, cosine = _target(detector.detect(_bgr(frame)), anchor)
                if obs is not None and cosine < cfg.min_target_cosine:
                    # A detected stranger is not a detector dropout: never hold
                    # the old alignment over an explicitly rejected identity.
                    ema = None
                    missed = 0
                    metrics['rejected_identity_indices'].append(index)
                    metrics['skipped_indices'].append(index)
                    continue
                if obs is None:
                    missed += 1
                    if ema is None or missed > cfg.dropout_hold_frames:
                        ema = None
                        metrics['skipped_indices'].append(index)
                        continue
                    metrics['held_indices'].append(index)
                else:
                    missed = 0
                    _, kps = _geometry(obs)
                    ipd = float(np.linalg.norm(kps[1] - kps[0]))
                    threshold = max(cfg.jump_reset_px, .75 * ipd)
                    if ema is None:
                        ema = kps.copy()
                    elif np.linalg.norm(kps - ema) > threshold:
                        ema = kps.copy()
                        metrics['reset_indices'].append(index)
                    else:
                        ema = cfg.ema_alpha * kps + (1 - cfg.ema_alpha) * ema
                transform = _similarity(ema, destination)
                # Keep the original float texture for HF graft and compositing.
                crop_f = cv2.warpAffine(frame[..., ::-1], transform, (size, size),
                                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                crop_u8 = np.rint(crop_f * 255).astype(np.uint8)
                swapped = swapper.swap(crop_u8.copy(), latent.copy())
                swapped_f = _bgr_float(swapped)
                if swapped_f.shape != crop_f.shape:
                    raise ValueError('invalid_swap_output: incorrect crop shape')
                swapped_f = match_lab_color(swapped_f, crop_f, soft_mask,
                                            cfg.lab_luma_match, cfg.lab_chroma_match)
                if cfg.high_frequency_detail_graft:
                    swapped_f += cfg.high_frequency_detail_graft * (crop_f - cv2.GaussianBlur(crop_f, (0, 0), 1.8))
                swapped_f = np.clip(swapped_f, 0, 1)
                inverse = cv2.invertAffineTransform(transform)
                scale = float(np.hypot(inverse[0, 0], inverse[1, 0]))
                composite_mask = soft_mask
                if scale < .95:
                    sigma = .5 * math.sqrt(1 / max(scale * scale, 1e-12) - 1)
                    swapped_f = cv2.GaussianBlur(swapped_f, (0, 0), sigma)
                    composite_mask = cv2.GaussianBlur(soft_mask, (0, 0), sigma,
                                                     borderType=cv2.BORDER_CONSTANT)
                height, width = frame.shape[:2]
                face = cv2.warpAffine(swapped_f[..., ::-1], inverse, (width, height))
                effective = np.clip(cv2.warpAffine(composite_mask, inverse, (width, height)), 0, 1) * weight
                output[index] = np.clip(frame + effective[..., None] * (face - frame), 0, 1)
                masks[index] = effective
                metrics['processed_count'] += 1
            except Exception as exc:
                output[index] = frame
                masks[index] = 0
                ema = None
                missed = 0
                metrics['skipped_indices'].append(index)
                report['warnings'].append(f'frame_{index}_error: {exc}')
        metrics['final_ema_kps'] = ema.tolist() if ema is not None else None
        if metrics['skipped_indices']:
            report['warnings'].append('missing_or_invalid_target_face')
            report['status'] = 'warning'
        report['stage'] = 'complete'
        return output.astype(np.float32), masks.astype(np.float32), report
    except Exception as exc:
        _failure(report, exc)
        return original, zero_masks, report
    finally:
        report['model_resolved'] = getattr(swapper_backend, 'model_resolved', None)
        report['model_fallback'] = bool(getattr(swapper_backend, 'model_fallback', False))
        report['provider_resolved'] = (getattr(swapper_backend, 'provider_resolved', None)
                                       or getattr(detector_backend, 'provider_resolved', None))


def _ear(eye):
    width = np.linalg.norm(eye[0] - eye[3])
    if width <= 1e-8:
        raise ValueError('degenerate eye landmarks')
    return float((np.linalg.norm(eye[1] - eye[5]) + np.linalg.norm(eye[2] - eye[4])) / (2 * width))


def _eye_openness(obs):
    if obs.landmarks_68 is not None:
        points = np.asarray(obs.landmarks_68, dtype=np.float64)
        if points.shape != (68, 2) or not np.isfinite(points).all():
            raise ValueError('invalid 68-point landmarks')
        return .5 * (_ear(points[36:42]) + _ear(points[42:48])), True
    if obs.landmarks_106 is not None:
        # InsightFace 2d106det: eye corners and paired upper/lower contour points,
        # ordered as the six-point EAR polygon for each eye.
        points = np.asarray(obs.landmarks_106, dtype=np.float64)
        if points.shape != (106, 2) or not np.isfinite(points).all():
            raise ValueError('invalid 106-point landmarks')
        return .5 * (_ear(points[[35, 36, 33, 39, 42, 40]]) +
                     _ear(points[[89, 90, 87, 93, 96, 94]])), True
    return .28, False


def _pose(obs):
    _, kps = _geometry(obs)
    delta = kps[1] - kps[0]
    distance = np.linalg.norm(delta)
    if distance <= 1e-8:
        raise ValueError('degenerate eye line')
    roll = math.degrees(math.atan2(float(delta[1]), float(delta[0])))
    if obs.roll_deg is not None:
        roll = _number(obs.roll_deg, 'roll_deg')
    if obs.yaw_deg is not None:
        yaw = _number(obs.yaw_deg, 'yaw_deg')
    else:
        # Project the nose onto the eye line so roll does not distort yaw.
        offset = float(np.dot(kps[2] - (kps[0] + kps[1]) / 2, delta / distance))
        yaw = 90 * offset / (distance / 2)
    return float(yaw), float(roll), obs.yaw_deg is not None


def _mouth_ratio(obs):
    """Inner lip opening relative to mouth width; absent landmarks are neutral."""
    if obs.landmarks_68 is not None:
        points = np.asarray(obs.landmarks_68)
        left, right, top, bottom = points[[48, 54, 62, 66]]
    elif obs.landmarks_106 is not None:
        points = np.asarray(obs.landmarks_106)
        left, right, top, bottom = points[[52, 61, 62, 60]]
    else:
        return 0.0
    width = float(np.linalg.norm(right - left))
    return float(np.linalg.norm(bottom - top) / width) if width > 1e-8 else 0.0


def select_best_bridge_frame(frames, anchor_image, *, search_start_ratio: float = .35,
                             search_end_ratio: float = 1.0, min_eye_openness: float = .18,
                             max_roll_deg: float = 20.0, max_yaw_deg: float = 22.0,
                             detector=None) -> tuple[int, np.ndarray, dict]:
    """Select a verified open-eyed bridge, preferring later frames on score ties."""
    report = _report('PersonaVideoBridgeSelectHD')
    metrics = report['metrics']
    metrics.update(usable_bridge=False, candidates=[], selected_index=-1)
    empty = frames[0:0].copy() if isinstance(frames, np.ndarray) and frames.ndim else np.empty((0,), np.float32)
    try:
        video = _validate_rgb(frames, batch=True, name='frames')
        anchor_image = _validate_rgb(anchor_image, name='anchor_image')
        start = _number(search_start_ratio, 'search_start_ratio', 0, 1)
        end = _number(search_end_ratio, 'search_end_ratio', 0, 1)
        if start > end:
            raise ValueError('search_start_ratio must not exceed search_end_ratio')
        minimum = _number(min_eye_openness, 'min_eye_openness', 0, 1)
        max_roll = _number(max_roll_deg, 'max_roll_deg', positive=True)
        max_yaw = _number(max_yaw_deg, 'max_yaw_deg', positive=True)
        detector = detector if detector is not None else InsightFaceOnnxBackend()
        report['stage'] = 'backend'
        anchor = _anchor(detector, anchor_image)
        report['stage'] = 'frames'
        first, last = math.floor(start * (len(video) - 1)), math.floor(end * (len(video) - 1))
        metrics['search_indices'] = list(range(first, last + 1))
        best = None
        for index in range(first, last + 1):
            obs, cosine = _target(detector.detect(_bgr(video[index])), anchor)
            if obs is None:
                metrics['candidates'].append(dict(frame_index=index, face_detected=False, eligible=False))
                continue
            try:
                openness, eye_verified = _eye_openness(obs)
                yaw, roll, pose_verified = _pose(obs)
            except (ValueError, TypeError):
                metrics['candidates'].append(dict(frame_index=index, face_detected=True,
                                                   eligible=False, eye_state='unknown', eye_verified=False))
                continue
            closed_or_extreme = openness < minimum or abs(roll) > max_roll or abs(yaw) > max_yaw
            score = .55 * cosine + .30 * min(openness / .28, 1.0) - .008 * (abs(yaw) + abs(roll)) - (.35 if closed_or_extreme else 0.0)
            x1, y1, x2, y2 = np.asarray(obs.bbox, dtype=int)
            height, width = video[index].shape[:2]
            face_region = video[index, max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
            sharpness = 0.0
            if face_region.size:
                gray = cv2.cvtColor(_bgr(face_region), cv2.COLOR_BGR2GRAY)
                sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
            mouth_ratio = _mouth_ratio(obs)
            frame_ratio = index / (len(video) - 1) if len(video) > 1 else 0.0
            score += .08 * sharpness / (sharpness + 100) + .04 * frame_ratio
            score -= .20 * min(max((mouth_ratio - .45) / .4, 0), 1)
            eligible = bool(eye_verified and not closed_or_extreme)
            candidate = dict(frame_index=index, face_detected=True, cosine_anchor=cosine,
                             eye_open=float(openness), eye_state=('open' if openness >= minimum else 'closed') if eye_verified else 'unknown',
                             eye_verified=bool(eye_verified), pose_verified=bool(pose_verified),
                             yaw_deg=yaw, roll_deg=roll, sharpness=sharpness,
                             mouth_ratio=mouth_ratio, score=float(score), eligible=eligible)
            metrics['candidates'].append(candidate)
            if eligible and (best is None or (score, index) > best):
                best = (score, index)
        report['stage'] = 'complete'
        if best is None:
            report['status'] = 'warning'
            report['warnings'].append('no_safe_bridge')
            return -1, empty, report
        index = best[1]
        metrics.update(usable_bridge=True, selected_index=index)
        return index, video[index].copy(), report
    except Exception as exc:
        _failure(report, exc)
        return -1, empty, report


def audit_video_frames(frames, anchor_image, *, sample_count: int = 5,
                        drift_warn_threshold: float = .70, persona_name: str = '',
                        detector=None) -> dict:
    """Sample identity and color drift without inventing timestamps or an FPS."""
    report = _report('PersonaVideoVerifyAuditHD')
    metrics = report['metrics']
    metrics.update(samples=[], sample_indices=[], observed_min_cosine=None)
    try:
        video = _validate_rgb(frames, batch=True, name='frames')
        anchor_image = _validate_rgb(anchor_image, name='anchor_image')
        if isinstance(sample_count, bool) or not isinstance(sample_count, numbers.Integral) or sample_count < 1:
            raise ValueError('sample_count must be a positive integer')
        threshold = _number(drift_warn_threshold, 'drift_warn_threshold', 0, 1)
        if not isinstance(persona_name, str):
            raise ValueError('persona_name must be a string')
        detector = detector if detector is not None else InsightFaceOnnxBackend()
        report['stage'] = 'backend'
        anchor = _anchor(detector, anchor_image)
        report['stage'] = 'frames'
        indices = np.unique(np.rint(np.linspace(0, len(video) - 1, min(int(sample_count), len(video)))).astype(int))
        metrics.update(sample_indices=indices.tolist(), persona_name=persona_name)
        first_stats = _color_stats(video[0])
        first_cosine = None
        for index in indices:
            index = int(index)
            stats = _color_stats(video[index])
            obs, cosine = _target(detector.detect(_bgr(video[index])), anchor)
            if cosine is not None and math.isfinite(cosine):
                previous = metrics['observed_min_cosine']
                metrics['observed_min_cosine'] = float(cosine if previous is None else min(previous, cosine))
            warnings = []
            if obs is None:
                warnings.append('missing_face')
            else:
                if index == 0:
                    first_cosine = cosine
                if cosine < threshold:
                    warnings.append('identity_drift')
                if cosine < .70:
                    warnings.append('identity_below_0_70')
            drift = {key: stats[key] - first_stats[key] for key in first_stats}
            drift['cosine_anchor'] = (cosine - first_cosine if cosine is not None and first_cosine is not None else None)
            sample = dict(frame_index=index, normalized_position=float(index / (len(video) - 1)) if len(video) > 1 else 0.0,
                          timestamp_seconds=None, timing_status='fps_unavailable',
                          face_detected=obs is not None, cosine_anchor=cosine, warnings=warnings,
                          drift_vs_first=drift, **stats)
            metrics['samples'].append(sample)
            for warning in warnings:
                if warning not in report['warnings']:
                    report['warnings'].append(warning)
        if report['warnings']:
            report['status'] = 'warning'
        report['stage'] = 'complete'
    except Exception as exc:
        _failure(report, exc)
    return report
