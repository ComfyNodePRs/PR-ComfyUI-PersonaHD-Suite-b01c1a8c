"""Temporal depth smoothing, exposure stabilization and RGB color correction.

This module has no model dependencies and never modifies its input arrays.
"""
from __future__ import annotations

import numbers

import cv2
import numpy as np


def _number(value, name, lower=None, upper=None, *, positive=False):
    if not isinstance(value, numbers.Real) or isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be a finite number')
    value = float(value)
    if (not np.isfinite(value) or (positive and value <= 0) or
            (lower is not None and value < lower) or
            (upper is not None and value > upper)):
        raise ValueError(f'{name} is out of range')
    return value


def _validate_rgb(value, *, batch=False, name='image'):
    ndim = 4 if batch else 3
    if (not isinstance(value, np.ndarray) or value.dtype != np.float32 or
            value.ndim != ndim or value.shape[-1] != 3 or any(n < 1 for n in value.shape)):
        raise ValueError(f'{name} must be nonempty float32 RGB with {ndim} dimensions')
    if (not np.isfinite(value).all() or value.min() < np.float32(-0.05) or
            value.max() > np.float32(1.05)):
        raise ValueError(f'{name} must be finite RGB in [-0.05, 1.05]')
    return np.clip(value, 0.0, 1.0).astype(np.float32, copy=True)


def temporal_smooth_depth_batch(frames_rgb_f32: np.ndarray, kernel_radius: int = 2,
                                global_range_lock: bool = True) -> np.ndarray:
    """Normalize depth contrast across the clip and filter time with replicated edges."""
    frames = frames_rgb_f32
    if len(frames) <= 1:
        return frames.copy()
    if not isinstance(kernel_radius, numbers.Integral) or kernel_radius < 0:
        raise ValueError('kernel_radius must be a nonnegative integer')
    gray = frames.mean(axis=-1, dtype=np.float32) if frames.ndim == 4 else frames.copy()
    if global_range_lock:
        means = gray.mean(axis=(1, 2), dtype=np.float64)
        stds = gray.std(axis=(1, 2))
        target_mean, target_std = np.median(means), np.median(stds)
        for frame, mean, std in zip(gray, means, stds):
            frame -= mean
            if std >= 1e-4:
                frame *= target_std / std
            frame += target_mean

    if kernel_radius:
        offsets = range(-kernel_radius, kernel_radius + 1)
        if kernel_radius == 2:
            weights = np.array([.10, .20, .40, .20, .10], dtype=np.float32)
        else:
            sigma = max(.8, kernel_radius * .55)
            weights = np.exp(-.5 * (np.asarray(offsets) / sigma) ** 2)
            weights = (weights / weights.sum()).astype(np.float32)
        # Accumulate one frame at a time to avoid stacking full HD clips.
        filtered = np.zeros_like(gray)
        for index, dest in enumerate(filtered):
            for offset, weight in zip(offsets, weights):
                dest += weight * gray[min(max(index + offset, 0), len(gray) - 1)]
        gray = filtered
    np.clip(gray, 0, 1, out=gray)
    if frames.ndim == 3:
        return gray
    return np.repeat(gray[..., None], frames.shape[-1], axis=-1)


def stabilize_clip_exposure_lab(frames_rgb_f32: np.ndarray, l_strength: float = .85,
                                ab_strength: float = .70, ref_start_frame: int = 5) -> np.ndarray:
    """Shift LAB frame means toward a median reference after the startup frames."""
    frames = frames_rgb_f32
    if len(frames) <= 1:
        return frames.copy()
    start = min(max(0, ref_start_frame), len(frames) - 1)
    strengths = np.array([l_strength, ab_strength, ab_strength], dtype=np.float32)
    # Reuse the output buffer for LAB to keep only one extra float clip in memory.
    output = np.empty_like(frames, order='C')
    for rgb, lab in zip(frames, output):
        pixels = np.rint(rgb * 255).astype(np.uint8)
        lab[:] = cv2.cvtColor(pixels, cv2.COLOR_RGB2LAB)
    means = output.mean(axis=(1, 2), dtype=np.float64)
    reference = np.median(means[start:], axis=0)
    for lab, mean in zip(output, means):
        lab += (reference - mean) * strengths
        np.clip(lab, 0, 255, out=lab)
        pixels = np.rint(lab).astype(np.uint8)
        lab[:] = cv2.cvtColor(pixels, cv2.COLOR_LAB2RGB)
        lab /= 255
    return output


def _report(node):
    return dict(schema_version=1, node=node, status='ok', errors=[], warnings=[], metrics={})


def _color_stats(rgb):
    image = np.ascontiguousarray(rgb.reshape(-1, rgb.shape[-2], 3), dtype=np.float32)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    luma = lab[..., 0]
    saturation = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[..., 1]
    return dict(L_mean=float(luma.mean(dtype=np.float64)),
                L_std=float(luma.std(dtype=np.float64)),
                p2=float(np.percentile(luma, 2)), p98=float(np.percentile(luma, 98)),
                a_mean=float(lab[..., 1].mean(dtype=np.float64)),
                b_mean=float(lab[..., 2].mean(dtype=np.float64)),
                saturation_mean=float(saturation.mean(dtype=np.float64)))


def build_cdf_color_luts(src_rgb_u8: np.ndarray, ref_rgb_u8: np.ndarray,
                         smooth_sigma: float = 1.2) -> list[np.ndarray]:
    """Return three strictly increasing float64 LUTs, using identity for flat channels."""
    sigma = _number(smooth_sigma, 'smooth_sigma', positive=True)
    for image in (src_rgb_u8, ref_rgb_u8):
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
                image.ndim != 3 or image.shape[-1] != 3 or any(n == 0 for n in image.shape)):
            raise ValueError('LUT inputs must be nonempty uint8 RGB [H, W, 3]')
    levels = np.arange(256, dtype=np.float64)
    luts = []
    for channel in range(3):
        src, ref = src_rgb_u8[..., channel], ref_rgb_u8[..., channel]
        if src.min() == src.max() or ref.min() == ref.max():
            luts.append(levels.copy())
            continue
        src_cdf = np.bincount(src.ravel(), minlength=256).cumsum(dtype=np.float64) / src.size
        ref_cdf = np.bincount(ref.ravel(), minlength=256).cumsum(dtype=np.float64) / ref.size
        # Use the first intensity attaining each cumulative probability. Keeping
        # the end of the final plateau would map the last occupied bin to 255,
        # even when the reference channel's maximum is substantially lower.
        ref_min, ref_max = int(ref.min()), int(ref.max())
        occupied = np.flatnonzero(np.bincount(ref.ravel(), minlength=256))
        knots, values = ref_cdf[occupied], levels[occupied]
        lut = np.interp(src_cdf, knots, values)
        lut = cv2.GaussianBlur(lut[None, :], (7, 1), sigmaX=sigma).ravel()
        lut = np.clip(lut, ref_min, ref_max)
        # Only frame zero defines the transfer. Outside its robust exposure
        # range retain unit slope, so unseen shadows/highlights keep contrast.
        low, high = np.percentile(src, [.5, 99.5])
        low, high = int(np.floor(low)), int(np.ceil(high))
        lut[:low] = lut[low] + levels[:low] - low
        lut[high + 1:] = lut[high] + levels[high + 1:] - high
        lut = np.maximum.accumulate(np.clip(lut, 0, 255))
        luts.append((1.0 - 1e-6) * lut + 1e-6 * levels)
    return luts


def apply_video_color_lock(target_frames: np.ndarray, ref_frame: np.ndarray,
                           strength: float = 1.0, crispness_restore: float = 0.18,
                           smooth_sigma: float = 1.2) -> tuple[np.ndarray, dict]:
    """Apply one first-frame LUT set to the entire clip; invalid inputs raise ValueError."""
    frames = _validate_rgb(target_frames, batch=True, name='target_frames')
    reference = _validate_rgb(ref_frame, name='ref_frame')
    strength = _number(strength, 'strength', 0, 1)
    crispness_restore = _number(crispness_restore, 'crispness_restore', 0, .5)
    _number(smooth_sigma, 'smooth_sigma', positive=True)
    report = _report('PersonaVideoColorLock')
    output = frames.copy()
    clipped_count = 0
    if strength != 0:
        src_u8 = np.rint(frames[0] * 255).astype(np.uint8)
        ref_u8 = np.rint(reference * 255).astype(np.uint8)
        degenerate = [c for c in range(3) if np.ptp(src_u8[..., c]) == 0 or
                      np.ptp(ref_u8[..., c]) == 0]
        if degenerate:
            report['warnings'].append('flat_channel_degeneracy')
        report['metrics']['degenerate_channels'] = degenerate
        luts = build_cdf_color_luts(src_u8, ref_u8, smooth_sigma)
        levels = np.arange(256, dtype=np.float64)
        for index, frame in enumerate(frames):
            matched = np.stack([np.interp(frame[..., c] * 255.0, levels, luts[c]) / 255.0
                                for c in range(3)], axis=-1).astype(np.float32)
            corrected = frame + strength * (matched - frame)
            if crispness_restore > 0:
                corrected += crispness_restore * (corrected - cv2.GaussianBlur(corrected, (0, 0), 1.0))
            clipped_count += int(np.count_nonzero((corrected < 0) | (corrected > 1)))
            output[index] = np.clip(corrected, 0, 1)
    stats = dict(reference=_color_stats(reference), before=_color_stats(frames[0]), after=_color_stats(output[0]))
    ref_saturation = stats['reference']['saturation_mean']
    for entry in stats.values():
        entry['saturation_delta'] = entry['saturation_mean'] - ref_saturation
    stats['residual'] = {key: stats['after'][key] - stats['reference'][key]
                         for key in stats['reference']}
    stats['clip_aggregates'] = dict(
        input_clamped_values=int(np.count_nonzero((target_frames < 0) | (target_frames > 1))),
        reference_clamped_values=int(np.count_nonzero((ref_frame < 0) | (ref_frame > 1))),
        output_clipped_values=clipped_count,
        output_clipped_fraction=float(clipped_count / output.size),
        frames=int(len(frames)),
        input_rgb_mean=[float(frames[..., c].mean(dtype=np.float64)) for c in range(3)],
        output_rgb_mean=[float(output[..., c].mean(dtype=np.float64)) for c in range(3)])
    report['metrics'].update(stats)
    if report['warnings']:
        report['status'] = 'warning'
    return output, report
