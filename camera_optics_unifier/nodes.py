"""Fail-closed ComfyUI IMAGE adapters for the CPU optics pipeline."""
from __future__ import annotations

import json
import numbers
import sys
from time import perf_counter

import cv2
import numpy as np

from .exposure_harmony import harmonize_face_exposure, _validated_crop_meta
from .grid_sanitizer import analyze_periodic_grid, sanitize_periodic_grid, estimate_skin_and_smooth_weights
from .optics_core import (PRESET_MULTIPLIERS, apply_lateral_ca, apply_corner_softness,
                          apply_highlight_halation, apply_iso_sensor_noise)
from .optics_core import njit, _run_kernel
if njit is not None:
    from .optics_core import _valid_pixels


class _BoundaryError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _json_value(value):
    """Strip image previews and normalize NumPy scalars for strict JSON."""
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items() if k != 'heatmap_preview'}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _encode(report):
    return json.dumps(_json_value(report), allow_nan=False, separators=(',', ':'))


def _report(node, image):
    torch = sys.modules.get('torch')
    shape = image.shape if (isinstance(image, np.ndarray) or
                           (torch is not None and isinstance(image, torch.Tensor))) else ()
    return dict(schema_version=1, node=node, status='skipped', ok=True,
                batch_size=int(shape[0]) if len(shape) == 4 else 0, parameters={}, input_clipped=False,
                frames=[], warnings=[], errors=[])


def _error(exc, report, stage):
    code = exc.code if isinstance(exc, _BoundaryError) else 'processing_failed'
    error = dict(code=code, stage=stage, message=str(exc))
    # Retain the old coarse error alias; the canonical errors list is precise.
    legacy = 'invalid_image' if code in ('invalid_shape', 'invalid_dtype', 'nonfinite_input', 'out_of_range') else code
    if legacy == 'processing_failed':
        legacy = 'processing_error'
    report.update(ok=False, status='error', errors=[error], error=dict(error, code=legacy))
    return _encode(report)


def _number(value, name, low, high, integral=False):
    kind = numbers.Integral if integral else numbers.Real
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, kind)
            or not low <= value <= high):
        raise _BoundaryError('invalid_control', name + ' is outside its valid range/type')
    return int(value) if integral else float(value)


def _image_boundary(image):
    device = getattr(image, 'device', None)
    if device is not None and getattr(device, 'type', str(device)) != 'cpu':
        raise _BoundaryError('unsupported_device', 'IMAGE must be on CPU')
    torch = sys.modules.get('torch')
    if isinstance(image, np.ndarray):
        array, wrap = image, lambda data: data
    elif torch is not None and isinstance(image, torch.Tensor):
        if image.dtype != torch.float32 or image.layout != torch.strided:
            raise _BoundaryError('invalid_dtype', 'IMAGE must be dense float32')
        array, wrap = image.detach().numpy(), torch.from_numpy
    else:
        raise _BoundaryError('invalid_dtype', 'IMAGE must be a NumPy array or CPU torch tensor')
    if array.dtype != np.float32:
        raise _BoundaryError('invalid_dtype', 'IMAGE must be float32')
    if array.ndim != 4 or array.shape[-1] != 3 or any(n < 1 for n in array.shape):
        raise _BoundaryError('invalid_shape', 'IMAGE must be nonempty BHWC with C=3')
    minimum, maximum = float(np.min(array)), float(np.max(array))
    if not np.isfinite(minimum) or not np.isfinite(maximum):
        raise _BoundaryError('nonfinite_input', 'IMAGE values must be finite')
    if minimum < float(np.float32(-.05)) or maximum > float(np.float32(1.05)):
        raise _BoundaryError('out_of_range', 'IMAGE values must be within [-0.05,1.05]')
    clipped = minimum < 0 or maximum > 1
    private = np.array(array, dtype=np.float32, order='C', copy=True)
    if clipped:
        np.clip(private, 0, 1, out=private)
    return private, wrap, clipped


def _metadata(crop_meta, batch, height, width):
    warnings = []
    if isinstance(crop_meta, (list, tuple)):
        if len(crop_meta) != batch:
            return [None] * batch, [dict(code='invalid_batch_metadata', message='Metadata count must match batch')]
        metas = list(crop_meta)
    elif batch > 1 and crop_meta is not None:
        return [None] * batch, [dict(code='ambiguous_batch_metadata', message='Use per-frame metadata for batches')]
    else:
        metas = [crop_meta] * batch
    for index, meta in enumerate(metas):
        _, invalid = _validated_crop_meta(meta, height, width)
        warnings.extend(dict(w, frame=index) for w in invalid)
        if invalid:
            metas[index] = None
    return metas, warnings


def _checked_frame(frame, shape):
    if (not isinstance(frame, np.ndarray) or frame.shape != shape or frame.dtype != np.float32
            or not (_run_kernel(_valid_pixels, frame) if njit is not None and frame.flags.c_contiguous else
                    cv2.checkRange(frame, quiet=True, minVal=0., maxVal=float(np.nextafter(np.float32(1.), np.float32(2.))))[0])):
        raise _BoundaryError('processing_failed', 'A pipeline stage returned an invalid frame')
    return frame


class CameraOpticsUnifierHD:
    CATEGORY = 'Persona/OpticsHD'
    RETURN_TYPES = ('IMAGE', 'STRING')
    RETURN_NAMES = ('image', 'optics_report_json')
    FUNCTION = 'execute'

    @classmethod
    def INPUT_TYPES(cls):
        required = dict(image=('IMAGE',), preset=(['iphone_16_pro_indoor', 'iphone_16_pro_daylight',
                         'sony_35mm_candid', 'custom'], {'default': 'iphone_16_pro_indoor'}))
        for name, default in [('fft_demesh_strength', .75), ('face_harmony_strength', .35),
                              ('ca_strength', .20), ('edge_softness', .25),
                              ('halation_strength', .20), ('iso_grain_strength', .35)]:
            required[name] = ('FLOAT', dict(default=default, min=0., max=1., step=.01))
        required['seed'] = ('INT', dict(default=0, min=0, max=(1 << 64) - 1))
        return dict(required=required, optional=dict(crop_meta=('PFL_CROP_META',)))

    def execute(self, image, preset='iphone_16_pro_indoor', fft_demesh_strength=.75,
                face_harmony_strength=.35, ca_strength=.20, edge_softness=.25,
                halation_strength=.20, iso_grain_strength=.35, seed=0, crop_meta=None):
        report = _report('CameraOpticsUnifierHD', image)
        active_stage = 'validate'
        try:
            if not isinstance(preset, str) or preset not in PRESET_MULTIPLIERS:
                raise _BoundaryError('invalid_control', 'Unknown optics preset')
            values = dict(fft=fft_demesh_strength, harmony=face_harmony_strength, ca=ca_strength,
                          softness=edge_softness, halation=halation_strength, grain=iso_grain_strength)
            strengths = {key: _number(value, key, 0, 1) * PRESET_MULTIPLIERS[preset][key]
                         for key, value in values.items()}
            seed = _number(seed, 'seed', 0, (1 << 64) - 1, integral=True)
            batch, wrap, clipped = _image_boundary(image)
            metas, warnings = _metadata(crop_meta, *batch.shape[:3])
            parameters = dict(zip(('fft_demesh_strength', 'face_harmony_strength', 'ca_strength',
                                   'edge_softness', 'halation_strength', 'iso_grain_strength'),
                                  (float(value) for value in values.values())))
            parameters.update(seed=seed, preset=preset)
            report.update(batch_size=len(batch), preset=preset, parameters=parameters,
                          input_clipped=clipped, warnings=warnings)
            frames, reports = [], []
            baseline = image if isinstance(image, np.ndarray) else image.detach().numpy()
            changed = clipped
            for index, original in enumerate(batch):
                started = perf_counter()
                # The boundary owns this private storage; the caller's separate
                # read-only baseline also detects in-place stage mutations.
                frame = original
                shape = frame.shape
                stages = {}
                if strengths['fft'] > 0:
                    active_stage = 'grid'
                    frame, stages['grid'] = sanitize_periodic_grid(frame, strength=strengths['fft'],
                                                                   peak_threshold=3.2, skin_only=True, include_preview=False)
                    _checked_frame(frame, shape)
                else:
                    stages['grid'] = dict(reason='disabled')
                active_stage = 'harmony'
                frame, stages['harmony'] = harmonize_face_exposure(frame, strength=strengths['harmony'],
                                                                   crop_meta=metas[index])
                _checked_frame(frame, shape)
                for key, function in [('ca', apply_lateral_ca), ('softness', apply_corner_softness),
                                      ('halation', apply_highlight_halation)]:
                    if strengths[key] > 0:
                        active_stage = key
                        frame = _checked_frame(function(frame, strengths[key]), shape)
                    stages[key] = dict(strength=strengths[key], reason='enabled' if strengths[key] > 0 else 'disabled')
                frame_seed = (seed + index) % (1 << 64)
                if strengths['grain'] > 0:
                    active_stage = 'grain'
                    frame = _checked_frame(apply_iso_sensor_noise(frame, strengths['grain'], frame_seed), shape)
                stages['grain'] = dict(strength=strengths['grain'], seed=frame_seed)
                changed = changed or cv2.norm(frame, baseline[index], cv2.NORM_INF) != 0.
                frames.append(frame)
                reports.append(dict(index=index, frame=index, seed=frame_seed,
                                    elapsed_ms=(perf_counter()-started)*1000.,
                                    effective_strengths=dict(strengths), stages=stages))
                report['frames'] = reports
            active_stage = 'wrap'
            result = wrap(frames[0][None] if len(frames) == 1 else np.stack(frames)) if changed else image
            report.update(status='ok' if changed else 'skipped')
            return result, _encode(report)
        except Exception as exc:
            return image, _error(exc, report, active_stage)


class SkinGridAuditHD:
    CATEGORY = 'Persona/OpticsHD'
    RETURN_TYPES = ('IMAGE', 'STRING')
    RETURN_NAMES = ('heatmap_preview', 'audit_json')
    FUNCTION = 'execute'
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return dict(required=dict(image=('IMAGE',), peak_threshold=('FLOAT',
                         dict(default=3.2, min=.01, max=1000., step=.1))),
                    optional=dict(crop_meta=('PFL_CROP_META',)))

    def execute(self, image, peak_threshold=3.2, crop_meta=None):
        envelope = _report('SkinGridAuditHD', image)
        active_stage = 'validate'
        try:
            threshold = _number(peak_threshold, 'peak_threshold', .01, 1000)
            batch, wrap, clipped = _image_boundary(image)
            metas, warnings = _metadata(crop_meta, *batch.shape[:3])
            envelope.update(batch_size=len(batch), input_clipped=clipped, warnings=warnings,
                            parameters=dict(peak_threshold=threshold))
            previews, reports = [], []
            for index, frame in enumerate(batch):
                started = perf_counter()
                active_stage = 'grid'
                box, _ = _validated_crop_meta(metas[index], *frame.shape[:2])
                roi_mask = None
                if box is not None:
                    skin, _ = estimate_skin_and_smooth_weights(frame)
                    x0, y0, x1, y1 = box
                    roi = np.zeros(frame.shape[:2], np.float32)
                    roi[y0:y1, x0:x1] = 1.
                    roi = cv2.GaussianBlur(roi, (0, 0), 2.)
                    roi_mask = roi*skin
                report = dict(analyze_periodic_grid(frame, skin_mask=roi_mask))
                preview = np.asarray(report.pop('heatmap_preview'), dtype=np.float32)
                if preview.ndim == 2:
                    preview = np.repeat(preview[..., None], 3, axis=-1)
                if preview.shape[:2] != frame.shape[:2]:
                    preview = cv2.resize(preview, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
                previews.append(_checked_frame(preview, frame.shape))
                detected = bool(report.get('eligible') and report['peak_ratio'] >= threshold
                                and report.get('isolated_pairs', 0) > 0)
                grid_stage = dict(report, grid_detected=detected)
                report.update(index=index, frame=index, seed=None, elapsed_ms=(perf_counter()-started)*1000.,
                              effective_strengths={}, stages=dict(grid=grid_stage), peak_threshold=threshold,
                              grid_detected=detected)
                reports.append(report)
                envelope['frames'] = reports
            active_stage = 'wrap'
            envelope.update(status='ok')
            text = _encode(envelope)
            result = wrap(np.stack(previews)), text
        except Exception as exc:
            text = _error(exc, envelope, active_stage)
            result = image, text
        return dict(ui=dict(text=[text]), result=result)
