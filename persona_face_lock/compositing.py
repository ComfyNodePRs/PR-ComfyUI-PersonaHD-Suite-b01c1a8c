"""Float LAB transfer, protected compositing and optional local identity checks."""
import hashlib
from pathlib import Path

import cv2
import numpy as np

from .face_geometry import _mask, _rgb, _token, _transforms, warp_crop


def _inputs(source_rgb, edited_rgb, mask):
    source, edited = _rgb(source_rgb), _rgb(edited_rgb)
    if source.shape != edited.shape:
        raise ValueError("Source and edited shapes must match")
    return source, edited, _mask(mask, source.shape[:2])


def match_lab(source_rgb, edited_rgb, mask):
    source, edited, mask = _inputs(source_rgb, edited_rgb, mask)
    selected = mask > .5
    if not selected.any():
        return edited.copy()
    src_lab = cv2.cvtColor(source, cv2.COLOR_RGB2LAB)
    dst_lab = cv2.cvtColor(edited, cv2.COLOR_RGB2LAB)
    # Winsorization suppresses outliers without changing constant-patch statistics.
    def stats(values):
        lo, hi = np.percentile(values, [5, 95], axis=0)
        values = np.clip(values, lo, hi)
        return values.mean(axis=0), values.std(axis=0)
    src_mean, src_std = stats(src_lab[selected])
    dst_mean, dst_std = stats(dst_lab[selected])
    gain = float(np.clip(src_std[0] / dst_std[0], .85, 1.15)) if dst_std[0] > 1e-6 else 1.
    shift = np.clip(src_mean - dst_mean, (-14., -8., -8.), (14., 8., 8.))
    result = dst_lab.copy()
    sigma = max(1., 24. * (edited.shape[0] / 1024.))
    low = cv2.GaussianBlur(dst_lab[..., 0], (0, 0), sigmaX=sigma)
    high = dst_lab[..., 0] - low
    # Float OpenCV LAB uses L*=0..100 (equivalent to L8=0..255).
    shift_l = float(shift[0])
    result[..., 0] = np.clip((low - dst_mean[0]) * gain + dst_mean[0] + shift_l + high, 0, 100)
    result[..., 1:] = np.clip(result[..., 1:] + shift[1:], -127, 127)
    return np.clip(cv2.cvtColor(result, cv2.COLOR_LAB2RGB), 0, 1).astype(np.float32)


def laplacian_blend(source_rgb, edited_rgb, mask, levels: int = 4):
    source, edited, mask = _inputs(source_rgb, edited_rgb, mask)
    if isinstance(levels, bool) or not isinstance(levels, int) or levels != 4:
        raise ValueError("Version 1 requires four Laplacian bands plus residual")
    edited = edited.copy()
    edited[mask == 0] = source[mask == 0]
    sp = [np.power(np.clip(source, 0, 1), 2.2)]
    ep = [np.power(np.clip(edited, 0, 1), 2.2)]
    mp = [mask]
    for _ in range(levels):
        sp.append(cv2.pyrDown(sp[-1]))
        ep.append(cv2.pyrDown(ep[-1]))
        mp.append(cv2.pyrDown(mp[-1]))
    residual = sp[-1] * (1 - mp[-1][..., None]) + ep[-1] * mp[-1][..., None]
    for i in range(levels-1, -1, -1):
        size = (sp[i].shape[1], sp[i].shape[0])
        src_band = sp[i] - cv2.pyrUp(sp[i+1], dstsize=size)
        edit_band = ep[i] - cv2.pyrUp(ep[i+1], dstsize=size)
        weight = mp[i][..., None]
        residual = cv2.pyrUp(residual, dstsize=size) + src_band*(1-weight) + edit_band*weight
    result = np.power(np.clip(residual, 0, 1), 1 / 2.2).astype(np.float32)
    result[mask == 0] = source[mask == 0]
    # Avoid gamma round-trip noise for unchanged pixels/edits.
    if np.array_equal(source, edited):
        return source.copy()
    return result


def _match_source_grain(original: np.ndarray, placed: np.ndarray, alpha_src: np.ndarray,
                        protected_src: np.ndarray, source_token: str) -> np.ndarray:
    """Restore a measured source-noise deficit only inside editable support."""
    selected = (alpha_src > .5) & ~protected_src
    if np.count_nonzero(selected) < 64:
        return placed

    def noise_sigma(image):
        luminance = .299 * image[..., 0] + .587 * image[..., 1] + .114 * image[..., 2]
        high_pass = luminance - cv2.GaussianBlur(luminance, (0, 0), sigmaX=1.2)
        return float(1.4826 * np.median(np.abs(high_pass[selected])))

    orig_sigma, placed_sigma = noise_sigma(original), noise_sigma(placed)
    if orig_sigma <= placed_sigma + .0015 or orig_sigma > .08:
        return placed
    sigma_add = min(np.sqrt(max(0., orig_sigma**2 - placed_sigma**2)), .025)
    seed = int.from_bytes(hashlib.sha256(str(source_token).encode('utf-8')).digest()[:8], 'little')
    noise = np.random.default_rng(seed).normal(0., sigma_add, alpha_src.shape).astype(np.float32)
    weight = alpha_src * ~protected_src
    return np.clip(placed + weight[..., None] * noise[..., None], 0., 1.).astype(np.float32)


def composite_crop(original_rgb, edited_crop, mask, meta: dict, *, token_verified: bool = False):
    original, edited = _rgb(original_rgb), _rgb(edited_crop)
    if edited.shape != (1024, 1024, 3):
        raise ValueError("Expected 1024 edited crop")
    forward, inverse = _transforms(meta, original.shape[:2])
    if not token_verified and meta.get('source_token') != _token(original):
        raise ValueError("Crop metadata does not match source pixels")
    hard = np.asarray(meta.get('protected_crop'))
    if hard.shape != (1024, 1024) or hard.dtype != bool:
        raise ValueError("Invalid hard protection")
    effective = _mask(mask, (1024, 1024)).copy()
    h, w = original.shape[:2]
    # Padding must not contribute to LAB statistics or blend support.
    yy, xx = np.indices((1024, 1024), dtype=np.float32)
    sx = inverse[0, 0]*xx + inverse[0, 1]*yy + inverse[0, 2]
    sy = inverse[1, 0]*xx + inverse[1, 1]*yy + inverse[1, 2]
    valid = (sx >= 0) & (sx <= w-1) & (sy >= 0) & (sy <= h-1)
    effective[hard | ~valid] = 0
    if not np.any(effective > 0):
        raise ValueError("empty_safe_mask")
    source_crop = warp_crop(original, meta, token_verified=True)
    matched = match_lab(source_crop, edited, effective)
    frozen = hard | (effective == 0)
    matched[frozen] = source_crop[frozen]
    blended = laplacian_blend(source_crop, matched, effective)
    blended[hard | (effective == 0)] = source_crop[hard | (effective == 0)]
    crop_delta = blended - source_crop
    inv_m = inverse[:2]
    inv_scale = float(np.sqrt(max(1e-12, abs(np.linalg.det(inv_m[:, :2])))))
    if inv_scale < .95:
        # warpAffine has no area resampler: filter in crop pixels first, with
        # a Gaussian footprint that grows with the inverse destination scale.
        sigma = .5 * np.sqrt(1. / inv_scale**2 - 1.)
        crop_delta = cv2.GaussianBlur(crop_delta, (0, 0), sigmaX=float(sigma))
        interpolation = cv2.INTER_LINEAR
    else:
        interpolation = cv2.INTER_LANCZOS4
    delta = cv2.warpAffine(crop_delta, inv_m, (w, h), flags=interpolation)
    if inv_scale >= .95:
        # Bound each color channel so Lanczos ringing cannot create halos.
        delta = np.clip(delta, crop_delta.min(axis=(0, 1)), crop_delta.max(axis=(0, 1)))
    alpha = cv2.warpAffine(effective, inverse[:2], (w, h), flags=cv2.INTER_LINEAR)
    # Any interpolating support from a protected pixel freezes the destination.
    projected_hard = hard.astype(np.uint8)
    scale = float(np.linalg.svd(forward[:2, :2], compute_uv=False).min())
    if scale > 2.:
        radius = int(np.ceil(scale / 2))
        projected_hard = cv2.dilate(projected_hard, np.ones((2*radius+1, 2*radius+1), np.uint8))
    protected_source = cv2.warpAffine(projected_hard.astype(np.float32), inverse[:2], (w, h),
                                      flags=cv2.INTER_LINEAR) > 0
    roi = np.asarray(meta.get('clamped_roi_xyxy'))
    if (roi.shape != (4,) or not np.isfinite(roi).all() or not np.equal(roi, np.rint(roi)).all()):
        raise ValueError("Invalid source ROI")
    x0, y0, x1, y1 = map(int, roi)
    if not (0 <= x0 <= x1 <= w and 0 <= y0 <= y1 <= h):
        raise ValueError("Invalid source ROI")
    support = np.zeros((h, w), bool)
    support[y0:y1, x0:x1] = True
    alpha[protected_source | ~support] = 0
    manual_source = meta.get('protected_source')
    if manual_source is not None:
        manual_source = np.asarray(manual_source)
        if manual_source.shape != (h, w) or manual_source.dtype != bool:
            raise ValueError("Invalid source protection")
        alpha[manual_source] = 0
    if not np.any(alpha > 0):
        raise ValueError('empty_projected_mask')
    result = original.copy()
    active = alpha > 0
    # The Laplacian pyramid already applied the soft mask to this delta.
    # Projected alpha gates support/protection only; multiplying it again
    # would attenuate feathered jaw/hairline corrections twice.
    result[active] = original[active] + delta[active]
    result = np.clip(result, 0, 1).astype(np.float32)
    grain_protected = protected_source if manual_source is None else protected_source | manual_source
    result = _match_source_grain(original, result, alpha, grain_protected, meta.get('source_token', ''))
    if manual_source is not None:
        result[manual_source] = original[manual_source]
    return result


def verify_composite(rgb, reference_embedding_path="") -> dict:
    """Compare a local numeric embedding with the largest detected face.

    Empty input skips verification. Model files must already exist locally.
    Numeric arrays are read without pickle support. No reference path is logged.
    """
    result = dict(schema_version=1, status='unavailable', passed=False,
                  identity_verified=False, reason='', metrics={'cosine': None, 'threshold': .35})
    try:
        image = _rgb(rgb)
        if not isinstance(reference_embedding_path, str):
            raise ValueError('Reference must be a path string')
        if not reference_embedding_path.strip():
            result.update(status='skipped', passed=True, reason='Identity verification not requested')
            return result
        path = Path(reference_embedding_path).expanduser()
        if path.suffix.lower() != '.npy':
            raise ValueError('Expected a numeric .npy embedding')
        reference = np.load(path, allow_pickle=False)
        if reference.ndim != 1 or reference.size < 2 or reference.dtype.kind not in 'fiu':
            raise ValueError('Expected a finite embedding vector')
        reference = reference.astype(np.float64)
        norm = np.linalg.norm(reference)
        if not np.isfinite(reference).all() or not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError('Invalid embedding norm')
        reference /= norm
        from ..persona_video_facelock.video_facelock_core import InsightFaceOnnxBackend
        backend = InsightFaceOnnxBackend(provider='CPUExecutionProvider')
        backend.provider_resolved = 'CPUExecutionProvider'
        bgr = cv2.cvtColor(np.rint(image * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        faces = backend.detect(bgr)
        if not faces:
            result.update(status='no_face', reason='No face detected')
            return result
        face = max(faces, key=lambda f: max(0., float(f.bbox[2]-f.bbox[0])) *
                                       max(0., float(f.bbox[3]-f.bbox[1])))
        embedding = np.asarray(face.embedding, dtype=np.float64).reshape(-1)
        norm = np.linalg.norm(embedding)
        if embedding.shape != reference.shape or not np.isfinite(embedding).all() or not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError('Embedding dimensions or values are invalid')
        cosine = float(np.clip(np.dot(reference, embedding / norm), -1., 1.))
        passed = cosine >= result['metrics']['threshold']
        result['metrics']['cosine'] = cosine
        result.update(status='pass' if passed else 'fail', passed=passed,
                      identity_verified=passed, reason='' if passed else 'Identity similarity below threshold')
    except (FileNotFoundError, ImportError, OSError):
        result.update(status='unavailable', reason='Reference file or optional local models unavailable')
    except (ValueError, TypeError):
        result.update(status='invalid_input', reason='Invalid image or reference embedding')
    except Exception:
        result.update(status='unavailable', reason='Optional local identity backend unavailable')
    return result
