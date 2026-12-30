"""Skin-weighted CPU face/body exposure and color matching in CIE Lab."""
from __future__ import annotations
from collections.abc import Mapping
from functools import lru_cache

import cv2
import numpy as np

from .grid_sanitizer import estimate_skin_and_smooth_weights
from .optics_core import njit, _run_kernel


if njit is not None:
    from numba import prange

    @njit(cache=False, nogil=True, parallel=True)
    def _shift_lightness(lab, base, mask, shift):
        for y in prange(lab.shape[0]):
            for x in range(lab.shape[1]):
                light = lab[y, x, 0]
                t = min(np.float32(1.), max(np.float32(0.), (light-base[y, x]-np.float32(2.5))/np.float32(3.5)))
                h = min(np.float32(1.), max(np.float32(0.), (light-np.float32(75.))/np.float32(15.)))
                protect = np.float32(1.)-t*t*(np.float32(3.)-np.float32(2.)*t)*h*h*(np.float32(3.)-np.float32(2.)*h)
                mask[y, x] *= protect
                lab[y, x, 0] = min(np.float32(100.), max(np.float32(0.), light+shift*mask[y, x]))

    @njit(cache=False, nogil=True, parallel=True)
    def _paste_region(out, changed, mask, y0, x0):
        for y in prange(changed.shape[0]):
            for x in range(changed.shape[1]):
                if mask[y, x] > 0:
                    for c in range(3):
                        out[y+y0, x+x0, c] = min(np.float32(1.), max(np.float32(0.), changed[y, x, c]))


def _clamped_bbox(value, height, width):
    """Accept only finite xyxy coordinates with nonempty clipped support."""
    box = np.asarray(value, dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError('face_bbox_xyxy must contain four finite coordinates')
    x0, y0, x1, y1 = box
    if x1 <= x0 or y1 <= y0:
        raise ValueError('face_bbox_xyxy is empty or reversed')
    x0, x1 = np.clip((x0, x1), 0, width)
    y0, y1 = np.clip((y0, y1), 0, height)
    box = (int(np.floor(x0)), int(np.floor(y0)), int(np.ceil(x1)), int(np.ceil(y1)))
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError('face_bbox_xyxy is outside the image')
    return box


def _validated_crop_meta(meta, height, width):
    """Return the producer's verified bbox or a structured fallback warning."""
    if meta is None:
        return None, []
    try:
        if not isinstance(meta, Mapping):
            raise ValueError('crop_meta must be a mapping')
        if meta.get('version') != 1 or meta.get('valid') is not True:
            raise ValueError('crop_meta version/valid fields are invalid')
        if tuple(meta.get('source_hw', ())) != (height, width):
            return None, [dict(code='stale_crop_metadata', message='source_hw does not match IMAGE')]
        return _clamped_bbox(meta.get('face_bbox_xyxy'), height, width), []
    except (ValueError, TypeError, OverflowError):
        return None, [dict(code='invalid_crop_metadata', message='Invalid producer crop metadata; using heuristic')]


def _low_frequency(lightness):
    height, width = lightness.shape
    if min(height, width) >= 512:
        small = cv2.resize(lightness, ((width + 3) // 4, (height + 3) // 4), interpolation=cv2.INTER_AREA)
        base = cv2.GaussianBlur(small, (0, 0), sigmaX=7.0)
        return cv2.resize(base, (width, height), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(lightness, (0, 0), sigmaX=28.0)


def _smoothstep(low, high, value):
    t = np.clip((value-low)/(high-low), 0., 1.)
    return t*t*(3.-2.*t)


def _face_candidate(skin):
    height, width = skin.shape
    upper = (skin > .25).astype(np.uint8)
    upper[int(.60*height):] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(upper, connectivity=8)
    candidates = []
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if (.01*height*width <= area <= .35*height*width
                and .5 <= w/max(h, 1) <= 2. and area >= .40*w*h
                and y+h < .60*height):
            # A body reference must exist below, outside this component.
            lower = skin[min(height, y+h+max(2, h//10)):]
            if np.count_nonzero(lower > .25) >= max(16, .01*height*width):
                candidates.append((int(area), (int(x), int(y), int(x+w), int(y+h))))
    return max(candidates, default=(0, None))[1]


@lru_cache(maxsize=2)
def _feather(height, width):
    yy, xx = np.ogrid[:height, :width]
    fx = np.minimum(xx, width-1-xx)/max(1., .15*width)
    fy = np.minimum(yy, height-1-yy)/max(1., .15*height)
    mask = (np.sin(np.clip(fx, 0, 1)*(np.pi/2))**2
            * np.sin(np.clip(fy, 0, 1)*(np.pi/2))**2).astype(np.float32)
    mask.setflags(write=False)
    return mask


def harmonize_face_exposure(
    rgb: np.ndarray,
    strength: float = 0.35,
    face_bbox: tuple[int, int, int, int] | None = None,
    crop_meta: Mapping | None = None,
) -> tuple[np.ndarray, dict]:
    """Match face lightness and temperature, retaining texture and highlights."""
    report = dict(harmony_applied=False, region_source='heuristic', face_l=None, body_l=None,
                  delta_before=None, delta_after=None, requested_shift=0.0, applied_shift=0.0,
                  warnings=[], reason='disabled')
    if strength <= 0:
        return rgb, report
    height, width = rgb.shape[:2]
    box, warnings = _validated_crop_meta(crop_meta, height, width)
    report['warnings'].extend(warnings)
    if box is not None:
        report['region_source'] = 'crop_meta'
    elif face_bbox is not None:
        try:
            box = _clamped_bbox(face_bbox, height, width)
            report['region_source'] = 'face_bbox'
        except (ValueError, TypeError, OverflowError):
            report['warnings'].append(dict(code='invalid_face_bbox', message='Using heuristic face region'))
    # All detection/median work is bounded before any full-size Lab or blur.
    scale = min(1., 384./max(height, width))
    sw, sh = max(1, int(round(width*scale))), max(1, int(round(height*scale)))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    skin, smooth = estimate_skin_and_smooth_weights(small, skin_only=True)
    if box is None:
        candidate = _face_candidate(skin)
        if candidate is None:
            report['reason'] = 'insufficient_skin'
            return rgb, report
        box = _clamped_bbox((candidate[0]*width/sw, candidate[1]*height/sh,
                             candidate[2]*width/sw, candidate[3]*height/sh), height, width)
    x0, y0, x1, y1 = box
    bw, bh = x1-x0, y1-y0
    sx0, sy0 = int(x0*sw/width), int(y0*sh/height)
    sx1, sy1 = min(sw, int(np.ceil(x1*sw/width))), min(sh, int(np.ceil(y1*sh/height)))
    sbw, sbh = sx1-sx0, sy1-sy0
    small_lab = cv2.cvtColor(small, cv2.COLOR_RGB2Lab)
    lightness = small_lab[..., 0]
    gx = cv2.Sobel(lightness, cv2.CV_32F, 1, 0, ksize=3, scale=.125)
    gy = cv2.Sobel(lightness, cv2.CV_32F, 0, 1, ksize=3, scale=.125)
    reliable = ((skin > .25) & (smooth > .10) & (gx * gx + gy * gy < 9)
                & (lightness <= 88))
    # Inner cheeks avoid the silhouette/hairline; body support starts below the face.
    cheek = (slice(sy0 + int(.25 * sbh), sy1 - int(.20 * sbh)),
             slice(sx0 + int(.15 * sbw), sx1 - int(.15 * sbw)))
    # A centered neck/chest band avoids distant bedding and warm furniture.
    body = (slice(sy1, min(sh, sy1 + max(1, int(1.2*sbh)))),
            slice(sx0 + int(.10*sbw), sx1 - int(.10*sbw)))
    face_good, body_good = reliable[cheek], reliable[body]
    if any(np.count_nonzero(mask) < max(16, .01 * mask.size) for mask in (face_good, body_good)):
        report['reason'] = 'insufficient_skin'
        return rgb, report
    face_l = float(np.median(lightness[cheek][face_good]))
    body_l = float(np.median(lightness[body][body_good]))
    delta = face_l - body_l
    face_ab = np.median(small_lab[cheek][face_good, 1:], axis=0)
    body_ab = np.median(small_lab[body][body_good, 1:], axis=0)
    amount = float(np.clip(strength, 0., 1.))
    shift = float(np.clip(-delta, -14., 14.))*amount if abs(delta) > 6. else 0.
    color_delta = body_ab-face_ab
    color_shift = np.where(np.abs(color_delta) > 2., np.clip(color_delta, -8., 8.), 0.)*amount
    report.update(face_l=face_l, body_l=body_l, delta_before=delta, delta_after=delta)
    if shift == 0. and not np.any(color_shift):
        report['reason'] = 'balanced_or_darker'
        return rgb, report
    # Raised-cosine feather has a broad flat center, preserving pore contrast.
    mask = _feather(bh, bw).copy()
    # Convert just the affected region after the cheap gate. Applying an
    # additive low-frequency shift directly to L* preserves its residual,
    # without the redundant sigma=28 decomposition/reconstruction.
    local_lab = cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1]), cv2.COLOR_RGB2Lab)
    local_rgb = rgb[y0:y1, x0:x1]
    local_skin, _ = estimate_skin_and_smooth_weights(local_rgb, skin_only=True)
    # The detector smooths skin likelihood. Gate its support with native pixel
    # chroma so that smoothing never changes adjacent hair/background pixels.
    red, green, blue = (local_rgb[..., c] for c in range(3))
    light = .2126*red+.7152*green+.0722*blue
    cr, cb = .5+.713*(red-light), .5+.564*(blue-light)
    support = ((red-green > .005) & (red-blue > .015) & (light > .02)
               & (cr > .515) & (cr < .75) & (cb > .28) & (cb < .53))
    mask *= local_skin*support
    local_l = local_lab[..., 0]
    if min(height, width) >= 512:
        small_l = cv2.resize(local_l, (max(1, (bw+1)//2), max(1, (bh+1)//2)), interpolation=cv2.INTER_AREA)
        small_base = cv2.resize(cv2.GaussianBlur(small_l, (0, 0), sigmaX=2.), (bw, bh), interpolation=cv2.INTER_LINEAR)
    else:
        small_base = cv2.GaussianBlur(local_l, (0, 0), sigmaX=4.)
    # base + detail equals the original L*: retain that sum without cancellation.
    if njit is not None:
        _run_kernel(_shift_lightness, local_lab, small_base, mask, np.float32(shift))
    else:
        small_detail = local_l-small_base
        protector = 1.-_smoothstep(2.5, 6., small_detail)*_smoothstep(75., 90., local_l)
        mask *= protector
        local_lab[..., 0] = np.clip(local_l+shift*mask, 0, 100)
    local_lab[..., 1:] += mask[..., None]*color_shift
    changed = cv2.cvtColor(local_lab, cv2.COLOR_Lab2RGB)
    out = rgb.copy()
    if njit is not None:
        _run_kernel(_paste_region, out, changed, mask, y0, x0)
    else:
        np.copyto(out[y0:y1, x0:x1], np.clip(changed, 0, 1), where=(mask > 0)[..., None])
    after_local = cv2.resize(out[y0:y1, x0:x1], (sbw, sbh), interpolation=cv2.INTER_AREA)
    local_cheek = (slice(int(.25*sbh), sbh-int(.20*sbh)),
                   slice(int(.15*sbw), sbw-int(.15*sbw)))
    after_l = cv2.cvtColor(after_local[local_cheek], cv2.COLOR_RGB2Lab)[..., 0]
    applied = float(np.median(after_l[face_good])) - face_l
    report.update(harmony_applied=True, reason='applied', requested_shift=shift,
                  applied_shift=applied, delta_after=delta + applied)
    return out, report
