"""CPU RGB skin eligibility and immutable PFL_CROP_META validation.

Images are floating point HWC RGB in [0, 1]; masks are HW float32.
``normalize_crop_meta`` returns a detached dict (or None), with a canonical
``face_bboxes_xyxy`` tuple including the primary face. ``build_protection_masks``
returns (skin_mask, face_mask, warning_codes). Face boxes use half-open bounds.
Color eligibility is deliberately conservative; it is not semantic segmentation.
"""
from collections.abc import Mapping
from numbers import Integral, Real

import cv2
import numpy as np

try:
    from numba import njit as _njit, prange as _prange
except ImportError:
    _njit = None
    _prange = range


if _njit is not None:
    @_njit(nogil=True, cache=False, parallel=True)
    def _reduce_skin(rgb, mask):
        h, w = mask.shape
        small = np.empty((h // 4, w // 4, 3), np.float32)
        weight = np.empty((h // 4, w // 4), np.float32)
        for y in _prange(h // 4):
            for x in range(w // 4):
                sw, sr, sg, sb = 0., 0., 0., 0.
                for dy in range(4):
                    for dx in range(4):
                        iy, ix = y * 4 + dy, x * 4 + dx
                        m = mask[iy, ix]
                        sw += m
                        sr += rgb[iy, ix, 0] * m
                        sg += rgb[iy, ix, 1] * m
                        sb += rgb[iy, ix, 2] * m
                weight[y, x] = sw / 16
                denominator = max(sw, 1.6e-5)
                small[y, x, 0] = sr / denominator
                small[y, x, 1] = sg / denominator
                small[y, x, 2] = sb / denominator
        return small, weight

    @_njit(nogil=True, cache=False, parallel=True)
    def _skin_eligibility(rgb, face):
        h, w = rgb.shape[:2]
        result = np.zeros((h, w), np.uint8)
        for y in _prange(h):
            for x in range(w):
                r, g, b = rgb[y, x, 0], rgb[y, x, 1], rgb[y, x, 2]
                luma = .299*r+.587*g+.114*b
                cr, cb = (r-luma)*.713+.5, (b-luma)*.564+.5
                if not (.045 <= luma <= .98 and .515 <= cr <= .72 and .335 <= cb <= .525):
                    continue
                up, down = max(y-1, 0), min(y+1, h-1)
                left, right = max(x-1, 0), min(x+1, w-1)
                neighbors = 0.
                for c in range(3):
                    coefficient = .299 if c == 0 else (.587 if c == 1 else .114)
                    neighbors += coefficient*(rgb[up, x, c]+rgb[down, x, c]+rgb[y, left, c]+rgb[y, right, c])
                if abs(4*luma-neighbors) <= .20:
                    result[y, x] = 255
        return result

    @_njit(nogil=True, cache=False, parallel=True)
    def _valid_range(values):
        invalid = 0
        for i in _prange(values.size):
            if not (0 <= values[i] <= 1):
                invalid += 1
        return invalid == 0

    @_njit(nogil=True, cache=False, parallel=True)
    def _label_support(labels, keep):
        result = np.empty(labels.shape, np.uint8)
        for y in _prange(labels.shape[0]):
            for x in range(labels.shape[1]):
                result[y, x] = keep[labels[y, x]]
        return result

    @_njit(nogil=True, cache=False, parallel=True)
    def _inward_mask(distance, face, radius):
        result = np.empty(distance.shape, np.float32)
        for y in _prange(distance.shape[0]):
            for x in range(distance.shape[1]):
                t = min(distance[y, x]/radius, 1.)
                result[y, x] = t*t*(3-2*t)*(1-face[y, x])
        return result

else:
    _reduce_skin = None
    _skin_eligibility = None
    _valid_range = None
    _label_support = None
    _inward_mask = None


class BodySkinError(ValueError):
    """Validation failure with a stable machine-readable code."""

    def __init__(self, code, message):
        self.code = code
        self.message = message
        super().__init__(f'{code}: {message}')


def _range_ok(values):
    if _valid_range is not None:
        return _valid_range(values.ravel())
    upper = float(np.nextafter(values.dtype.type(1), values.dtype.type(2)))
    return cv2.checkRange(values, quiet=True, minVal=0, maxVal=upper)[0]


def _image(image):
    if (not isinstance(image, np.ndarray) or image.ndim != 3
            or image.shape[2] != 3 or min(image.shape[:2]) < 16
            or image.dtype != np.float32):
        raise BodySkinError('E_IMAGE', 'Expected float32 HWC RGB with height and width at least 16.')
    checked = np.ascontiguousarray(image)
    if not _range_ok(checked):
        raise BodySkinError('E_IMAGE', 'RGB values must be finite and in [0, 1].')
    return np.ascontiguousarray(image, dtype=np.float32)


def _mask(mask, hw):
    if (not isinstance(mask, np.ndarray) or mask.shape != hw
            or mask.dtype.kind not in 'fbiu'):
        raise BodySkinError('E_IMAGE', 'Expected an HW mask matching the image.')
    checked = mask if mask.dtype == np.float64 else np.ascontiguousarray(mask, dtype=np.float32)
    if not _range_ok(checked):
        raise BodySkinError('E_IMAGE', 'Mask values must be finite and in [0, 1].')
    return np.ascontiguousarray(checked, dtype=np.float32)


def _copy_result(output, result, support):
    if output.dtype in (np.float32, np.float64):
        cv2.copyTo(result.astype(output.dtype, copy=False), cv2.compare(support, 0, cv2.CMP_GT), output)
    else:
        np.copyto(output, result, where=(support > 0)[..., None], casting='unsafe')
    return output


def _strength(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or not 0 <= value <= 1):
        raise BodySkinError('E_CONTROL', f'{name} must be finite and in [0, 1].')
    return float(value)


def _small_rgb_mask(rgb, mask):
    """Area reduction without admitting protected colors into a skin base."""
    h, w = mask.shape
    if _reduce_skin is not None and h % 4 == 0 and w % 4 == 0:
        return _reduce_skin(rgb, mask)
    size = (max(1, (w + 3) // 4), max(1, (h + 3) // 4))
    weight = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
    weighted = cv2.resize(cv2.multiply(rgb, cv2.merge((mask, mask, mask))), size, interpolation=cv2.INTER_AREA)
    return weighted / np.maximum(weight[..., None], 1e-6), weight


def _box(value, h, w, *, bounded=True):
    try:
        # Inspect the original scalars: array coercion erases bool coordinates.
        values = tuple(value)
        if len(values) != 4 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) for v in values):
            raise ValueError
        raw = np.asarray(values)
        if raw.shape != (4,) or raw.dtype.kind not in 'fiu':
            raise ValueError
        x0, y0, x1, y1 = (float(v) for v in raw)
        if (not np.isfinite((x0, y0, x1, y1)).all()
                or not (x0 < x1 and y0 < y1)
                or (bounded and not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h))):
            raise ValueError
        return x0, y0, x1, y1
    except (TypeError, ValueError, OverflowError) as exc:
        raise BodySkinError('E_CROP_META', 'Face/ROI boxes must be finite, ordered, and in frame.') from exc


def _detached(value):
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, Mapping):
        return {k: _detached(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_detached(v) for v in value)
    return value


def normalize_crop_meta(crop_meta, image_shape, *, frame_index=0):
    """Validate PFL v1 metadata, selecting explicit batch frames when supplied.

    HWC/HW shapes permit any available frame_index; BHWC requires an exact
    frames count and an index within B. Optional landmarks/ROI/roll are validated
    when present. No caller-owned mapping, list, or array is modified or aliased.
    """
    def fail(message):
        raise BodySkinError('E_CROP_META', message)

    if (isinstance(frame_index, (bool, np.bool_)) or not isinstance(frame_index, Integral)
            or frame_index < 0):
        fail('frame_index must be a nonnegative integer.')
    try:
        shape = tuple(image_shape)
    except TypeError:
        fail('Invalid image shape.')
    if (len(shape) not in (2, 3, 4)
            or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) or v <= 0 for v in shape)
            or (len(shape) in (3, 4) and shape[-1] != 3)):
        fail('Expected HW, HWC RGB, or BHWC RGB image shape.')
    batch = shape[0] if len(shape) == 4 else None
    h, w = shape[-3:-1] if len(shape) > 2 else shape
    if batch is not None and frame_index >= batch:
        fail('frame_index is outside the batch.')
    if crop_meta is None:
        return None
    allowed = {'version', 'valid', 'reason', 'source_hw', 'source_token',
               'face_bbox_xyxy', 'face_bboxes_xyxy', 'landmarks_106',
               'clamped_roi_xyxy', 'roll_degrees', 'frames', 'requested_square_xyxy',
               'padding_ltrb', 'source_to_crop', 'crop_to_source', 'protected_crop', 'protected_source'}
    if not isinstance(crop_meta, Mapping) or set(crop_meta) - allowed:
        fail('Unrecognized crop metadata mapping.')
    if 'frames' in crop_meta:
        if {'face_bbox_xyxy', 'face_bboxes_xyxy'} & set(crop_meta):
            fail('A frames envelope cannot also declare face boxes.')
        frames = crop_meta['frames']
        if (not isinstance(frames, (list, tuple)) or not frames
                or (batch is not None and len(frames) != batch) or frame_index >= len(frames)):
            fail('frames must match the batch or contain frame_index.')
        selected = frames[frame_index]
        if selected is None or not isinstance(selected, Mapping) or 'frames' in selected:
            fail('Each frames entry must be a PFL record, without nested frames.')
        result = normalize_crop_meta(selected, (h, w, 3))
        if len(crop_meta) > 1:
            normalize_crop_meta(dict(selected, **{k: v for k, v in crop_meta.items() if k != 'frames'}), (h, w, 3))
        return result
    required = {'version', 'valid', 'reason', 'source_hw', 'source_token', 'face_bbox_xyxy'}
    if not required.issubset(crop_meta):
        fail('Missing required PFL v1 metadata fields.')
    version = crop_meta['version']
    if isinstance(version, (bool, np.bool_)) or not isinstance(version, Integral) or version != 1:
        fail('Only PFL metadata version 1 is supported.')
    if crop_meta['valid'] is not True:
        fail('PFL metadata is not valid.')
    if not isinstance(crop_meta['reason'], str) or not isinstance(crop_meta['source_token'], str):
        fail('reason and source_token must be strings.')
    source_hw = crop_meta['source_hw']
    if (not isinstance(source_hw, (tuple, list)) or len(source_hw) != 2
            or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) for v in source_hw)
            or tuple(source_hw) != (h, w)):
        fail('source_hw does not match the image.')
    def face_box(value):
        # SCRFD can report a valid close-up extending beyond the source frame.
        x0, y0, x1, y1 = _box(value, h, w, bounded=False)
        return _box((max(0., x0), max(0., y0), min(float(w), x1), min(float(h), y1)), h, w)

    primary = face_box(crop_meta['face_bbox_xyxy'])
    boxes = [primary]
    if 'face_bboxes_xyxy' in crop_meta:
        extra = crop_meta['face_bboxes_xyxy']
        if not isinstance(extra, (list, tuple)):
            fail('face_bboxes_xyxy must be a list or tuple of boxes.')
        for value in extra:
            box = face_box(value)
            if box not in boxes:
                boxes.append(box)
    result = _detached(crop_meta)
    result.update(source_hw=(int(h), int(w)), face_bbox_xyxy=primary, face_bboxes_xyxy=tuple(boxes))
    if 'landmarks_106' in crop_meta:
        landmarks = crop_meta['landmarks_106']
        if (not isinstance(landmarks, np.ndarray) or landmarks.dtype != np.float32
                or landmarks.shape != (106, 2) or not np.isfinite(landmarks).all()):
            fail('landmarks_106 must be a finite float32 (106, 2) array.')
        result['landmarks_106'] = landmarks.copy()
    if 'clamped_roi_xyxy' in crop_meta:
        result['clamped_roi_xyxy'] = _box(crop_meta['clamped_roi_xyxy'], h, w)
    if 'requested_square_xyxy' in crop_meta:
        result['requested_square_xyxy'] = _box(crop_meta['requested_square_xyxy'], h, w, bounded=False)
    if 'roll_degrees' in crop_meta:
        roll = crop_meta['roll_degrees']
        if isinstance(roll, (bool, np.bool_)) or not isinstance(roll, Real) or not np.isfinite(roll):
            fail('roll_degrees must be a finite real number.')
        result['roll_degrees'] = float(roll)
    return result


def _eligible_support(rgb):
    """Color is only a proposal; texture and geometry must also authorize it."""
    if _skin_eligibility is not None:
        eligible = _skin_eligibility(rgb, None)
    else:
        ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
        eligible = cv2.inRange(ycc, (.045, .515, .335), (.98, .72, .525))
        texture = cv2.absdiff(cv2.Laplacian(ycc[..., 0], cv2.CV_32F, borderType=cv2.BORDER_REPLICATE), 0)
        eligible[texture > .20] = 0
    # Opening cuts thin bridges before connected-component/body admission.
    return cv2.morphologyEx(eligible, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)


def _localize_face(support):
    """Abstaining CPU heuristic: exactly one compact upper-frame oval."""
    h, w = support.shape
    scale = 4
    small = cv2.resize(support, ((w + 3)//4, (h + 3)//4), interpolation=cv2.INTER_AREA)
    upper = (small[:int(.50*h/scale)] > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(upper, connectivity=8)
    candidates = []
    for label in range(1, count):
        x, y, bw, bh, area = stats[label]
        # A bare neck joins the head to a much wider shoulder component. Find
        # the first neck constriction after a plausible head height, then judge
        # that upper oval independently of the shoulders or band boundary.
        component = labels[y:y+bh, x:x+bw] == label
        widths = np.count_nonzero(component, axis=1)
        for row in range(max(2, int(np.ceil(.06*h/scale))), min(bh, int(.40*h/scale)+1)):
            if 0 < widths[row] < .70 * widths[:row].max():
                yy, xx = np.nonzero(component[:row])
                x += int(xx.min())
                bw = int(xx.max()-xx.min()+1)
                bh, area = row, len(xx)
                break
        fill = area / (bw * bh)
        if (x > 0 and y > 0 and x + bw < upper.shape[1]
                and .04*w <= bw*scale <= .35*w and .06*h <= bh*scale <= .40*h
                and .55 <= bw/bh <= 1.35 and .50 <= fill <= .90
                and .002*h*w <= area*scale*scale <= .09*h*w):
            candidates.append((max(0., (x-.2*bw)*scale), max(0., (y-.2*bh)*scale),
                               min(float(w), (x+1.2*bw)*scale), min(float(h), (y+1.2*bh)*scale)))
    return candidates if len(candidates) == 1 else []


def _body_support(proposal, boxes, rgb):
    """Anchor a body below a face, then admit matching detached skin regions."""
    h, w = proposal.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(proposal, connectivity=8)
    keep = np.zeros(count, np.uint8)
    for x0, y0, x1, y1 in boxes:
        fw, fh = x1-x0, y1-y0
        xa, xb = max(0, int(x0-.25*fw)), min(w, int(np.ceil(x1+.25*fw)))
        ya, yb = max(0, int(y1-.25*fh)), min(h, int(np.ceil(y1+.75*fh)))
        anchored = np.unique(labels[ya:yb, xa:xb])
        candidates = []
        for label in anchored:
            if label == 0:
                continue
            x, y, bw, bh, area = stats[label]
            if (area >= max(32, .003*h*w) and bw >= max(5, .4*fw)
                    and bh >= max(5, .5*fh) and y+bh >= y1+.4*fh
                    and area/(bw*bh) >= .30):
                candidates.append(int(label))
        if candidates:
            # Detached, competing components are uncertain; retain one body.
            largest = max(candidates, key=lambda label: stats[label, cv2.CC_STAT_AREA])
            if len(candidates) == 1 or all(stats[largest, 4] >= 2*stats[label, 4] for label in candidates if label != largest):
                keep[largest] = 1
    if np.any(keep):
        # Compare intensity-normalized chromaticity so limbs in softer light
        # can match. Proposal coverage still rejects texture and thin bridges.
        chroma = rgb / np.maximum(rgb.sum(axis=2, keepdims=True), .03)
        primary = keep[labels] > 0
        reference = np.median(chroma[primary], axis=0)
        face_bottom = min(box[3] for box in boxes)
        for label in range(1, count):
            if keep[label]:
                continue
            x, y, bw, bh, area = stats[label]
            if (y+bh <= face_bottom or area < max(32, .003*h*w)
                    or min(bw, bh) < 5 or area/(bw*bh) < .50):
                continue
            region = labels[y:y+bh, x:x+bw] == label
            colors = chroma[y:y+bh, x:x+bw][region]
            match = np.linalg.norm(colors-reference, axis=1) <= .035
            if np.mean(match) >= .85:
                keep[label] = 1
    return _label_support(labels, keep) if _label_support is not None else keep[labels]


def build_protection_masks(image, crop_meta=None, *, frame_index=0):
    """Return inward-only body support, immutable face protection, and warnings.

    Missing metadata requires an unambiguous heuristic face. Otherwise all edits
    abstain. Detached components require strong skin and body chroma agreement.
    """
    rgb = _image(image)
    h, w = rgb.shape[:2]
    meta = normalize_crop_meta(crop_meta, rgb.shape, frame_index=frame_index)
    face = np.zeros((h, w), np.float32)
    proposal = _eligible_support(rgb)
    boxes = meta['face_bboxes_xyxy'] if meta is not None else _localize_face(proposal)
    if not boxes:
        return np.zeros_like(face), face, ('W_NO_FACE',)
    for x0, y0, x1, y1 in boxes:
        guard = max(8., .08 * min(x1 - x0, y1 - y0))
        left, top = int(np.floor(x0)), int(np.floor(y0))
        right, bottom = int(np.ceil(x1)), int(np.ceil(y1))
        xa, ya = max(0, int(left - guard)), max(0, int(top - guard))
        xb, yb = min(w, int(np.ceil(right + guard))), min(h, int(np.ceil(bottom + guard)))
        xx = np.arange(xa, xb, dtype=np.float32)[None, :]
        yy = np.arange(ya, yb, dtype=np.float32)[:, None]
        dx = np.maximum(np.maximum(left - xx, xx - (right - 1)), 0)
        dy = np.maximum(np.maximum(top - yy, yy - (bottom - 1)), 0)
        t = np.minimum(np.sqrt(dx * dx + dy * dy) / guard, 1)
        protection = 1 - t * t * (3 - 2 * t)
        np.maximum(face[ya:yb, xa:xb], protection, out=face[ya:yb, xa:xb])
    support = _body_support(proposal, boxes, rgb)
    erosion = max(2, round(.002*min(h, w)))
    support = cv2.erode(support, np.ones((2*erosion+1, 2*erosion+1), np.uint8),
                        borderType=cv2.BORDER_CONSTANT, borderValue=0)
    distance = cv2.distanceTransform(support, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    radius = max(4, round(.005*min(h, w)))
    if _inward_mask is not None:
        mask = _inward_mask(distance, face, radius)
    else:
        t = np.minimum(distance/radius, 1)
        mask = t*t*(3-2*t)*(1-face)
    return mask, face, ()
