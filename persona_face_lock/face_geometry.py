"""CPU-only face geometry. Integer coordinates denote pixel centers throughout."""
from functools import lru_cache
import hashlib
from pathlib import Path

import cv2
import numpy as np


def _rgb(value):
    value = np.asarray(value)
    if (value.dtype != np.float32 or value.ndim != 3 or value.shape[2] != 3
            or min(value.shape[:2]) < 1):
        raise ValueError("Expected finite float32 RGB [H,W,3] in [0,1]")
    # Scalar reductions avoid three full-image boolean temporaries. NaNs
    # propagate through min/max, including a NaN away from the first pixel.
    lo, hi = value.min(), value.max()
    if not (0 <= lo <= hi <= 1):
        raise ValueError("Expected finite float32 RGB [H,W,3] in [0,1]")
    return value


def _mask(value, hw):
    value = np.asarray(value)
    if (value.shape != tuple(hw) or not np.isfinite(value).all()
            or np.any(value < 0) or np.any(value > 1)):
        raise ValueError("Expected finite mask matching image in [0,1]")
    return value.astype(np.float32)


def _token(rgb):
    return hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest()


def _freeze_meta(meta):
    for value in meta.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    return meta


def _transforms(meta, source_hw):
    try:
        forward = np.asarray(meta['source_to_crop'], dtype=np.float64)
        inverse = np.asarray(meta['crop_to_source'], dtype=np.float64)
        valid = (meta['version'] == 1 and meta['valid'] is True
                 and tuple(meta['source_hw']) == tuple(source_hw)
                 and forward.shape == inverse.shape == (3, 3)
                 and np.isfinite(forward).all() and np.isfinite(inverse).all()
                 and np.allclose(forward[2], (0, 0, 1))
                 and np.allclose(inverse[2], (0, 0, 1))
                 and np.allclose(forward @ inverse, np.eye(3), atol=1e-7))
    except (KeyError, TypeError, ValueError):
        raise ValueError("Invalid crop metadata") from None
    if not valid:
        raise ValueError("Invalid crop metadata or inverse transforms")
    return forward, inverse


@lru_cache(maxsize=4)
def load_face_models(models_dir: str):
    """Load exactly two existing ONNX files; never invoke FaceAnalysis/downloads."""
    root = Path(models_dir) / 'insightface' / 'models' / 'buffalo_l'
    paths = [root / 'det_10g.onnx', root / '2d106det.onnx']
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("Install local det_10g.onnx and 2d106det.onnx in insightface/models/buffalo_l")
    from insightface.model_zoo import get_model
    detector, landmarker = [get_model(str(path), providers=['CPUExecutionProvider']) for path in paths]
    if detector is None or landmarker is None:
        raise RuntimeError("Local face model adapter unavailable")
    detector.prepare(ctx_id=-1, input_size=(640, 640), det_thresh=0.5)
    landmarker.prepare(ctx_id=-1)
    return detector, landmarker


def detect_face(rgb, models) -> dict | None:
    """Largest positive bbox, ties resolved leftmost, with local 106-point landmarks."""
    rgb = _rgb(rgb)
    bgr = cv2.cvtColor(np.rint(rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    detector, landmarker = models
    boxes, _ = detector.detect(bgr, max_num=0)
    if boxes is None or len(boxes) == 0:
        return None
    h, w = rgb.shape[:2]
    candidates = []
    for box in boxes:
        if len(box) < 4 or not np.isfinite(box[:4]).all():
            continue
        bbox = np.clip(np.asarray(box[:4], dtype=np.float64), (0, 0, 0, 0), (w, h, w, h))
        # Rank only visible, positive-area boxes, and never pass an off-frame
        # or collapsed bbox into the local landmark adapter.
        if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
            candidates.append(bbox)
    if not candidates:
        return None
    bbox = min(candidates, key=lambda b: (-(b[2]-b[0])*(b[3]-b[1]), b[0], b[1]))
    # Landmark adapters read bbox as an attribute and write results as dict keys.
    class FaceRecord(dict):
        @property
        def bbox(self):
            return self['bbox']
    record = FaceRecord(bbox=bbox.astype(np.float32))
    points = landmarker.get(bgr, record)
    points = getattr(record, 'landmark_2d_106', record.get('landmark_2d_106', points))
    points = np.asarray(points, dtype=np.float32)
    if points.shape != (106, 2) or not np.isfinite(points).all():
        raise ValueError("Local landmarker must return 106 finite points")
    return {'bbox_xyxy': tuple(bbox), 'landmarks_106': points.copy()}


def compute_crop_meta(source_rgb, face: dict, align_roll: bool = False) -> dict:
    rgb = _rgb(source_rgb)
    try:
        bbox = np.asarray(face['bbox_xyxy'], dtype=np.float64)
        points = np.asarray(face['landmarks_106'], dtype=np.float32)
    except (KeyError, TypeError, ValueError):
        raise ValueError("Invalid face geometry") from None
    if (bbox.shape != (4,) or not np.isfinite(bbox).all() or bbox[2] <= bbox[0]
            or bbox[3] <= bbox[1] or points.shape != (106, 2) or not np.isfinite(points).all()):
        raise ValueError("Invalid face geometry")
    center = (bbox[:2] + bbox[2:]) / 2
    side = 2.4 * max(bbox[2:] - bbox[:2])
    roll = 0.
    if align_roll:
        eyes = points[87:97].mean(axis=0) - points[33:43].mean(axis=0)
        if eyes[0] < 0:
            eyes = -eyes
        if np.linalg.norm(eyes) > 1e-6:
            roll = float(np.arctan2(eyes[1], eyes[0]))
    co, si = np.cos(roll), np.sin(roll)
    rotation = np.array([[co, si], [-si, co]], dtype=np.float64)
    forward = np.eye(3)
    forward[:2, :2] = (1024 / side) * rotation
    forward[:2, 2] = 511.5 - forward[:2, :2] @ center
    inverse = np.linalg.inv(forward)
    # Outer crop edges, not just its unrotated bbox, define padding/ROI.
    corners = np.array([[-.5, -.5, 1], [1023.5, -.5, 1],
                        [1023.5, 1023.5, 1], [-.5, 1023.5, 1]]) @ inverse.T
    lo = np.floor(corners[:, :2].min(axis=0) + 1e-9).astype(int)
    hi = np.ceil(corners[:, :2].max(axis=0) - 1e-9).astype(int)
    h, w = rgb.shape[:2]
    # Keep the low-level geometry result mutable for callers constructing masks;
    # the node freezes its completed metadata at the ComfyUI cache boundary.
    return {'version': 1, 'valid': True, 'reason': '', 'source_hw': (h, w),
            'source_token': _token(rgb), 'face_bbox_xyxy': tuple(bbox),
            'landmarks_106': points.copy(),
            'requested_square_xyxy': tuple(np.concatenate((center-side/2, center+side/2))),
            'clamped_roi_xyxy': (int(np.clip(lo[0], 0, w)), int(np.clip(lo[1], 0, h)),
                                 int(np.clip(hi[0], 0, w)), int(np.clip(hi[1], 0, h))),
            'padding_ltrb': (max(0, int(-lo[0])), max(0, int(-lo[1])),
                             max(0, int(hi[0]-w)), max(0, int(hi[1]-h))),
            'source_to_crop': forward, 'crop_to_source': inverse,
            'protected_crop': np.zeros((1024, 1024), dtype=bool),
            'protected_source': None,
            'roll_degrees': float(np.degrees(roll))}


def validate_crop_meta(source_rgb, meta: dict, *, token_verified: bool = False):
    """Validate source and metadata; only trusted internal callers skip hashing."""
    rgb = _rgb(source_rgb)
    _transforms(meta, rgb.shape[:2])
    if not isinstance(meta.get('source_token'), str):
        raise ValueError("Invalid source token")
    if not token_verified and meta['source_token'] != _token(rgb):
        raise ValueError("Crop metadata does not match source pixels")
    hard = np.asarray(meta.get('protected_crop'))
    if hard.shape != (1024, 1024) or hard.dtype != bool:
        raise ValueError("Invalid hard protection")
    return meta


def warp_crop(source_rgb, meta: dict, *, token_verified: bool = False):
    validate_crop_meta(source_rgb, meta, token_verified=token_verified)
    rgb = np.asarray(source_rgb)
    forward = np.asarray(meta['source_to_crop'])
    border = cv2.BORDER_REPLICATE if 1 in rgb.shape[:2] else cv2.BORDER_REFLECT_101
    scale = float(np.linalg.svd(forward[:2, :2], compute_uv=False).min())
    interpolation = cv2.INTER_CUBIC if scale > 1. else cv2.INTER_LINEAR
    filtered = rgb
    if scale < 1. / 1.5:
        sigma = .5 * np.sqrt(1. / scale**2 - 1.)
        filtered = cv2.GaussianBlur(rgb, (0, 0), sigmaX=float(sigma), borderType=border)
    crop = cv2.warpAffine(filtered, forward[:2], (1024, 1024), flags=interpolation,
                          borderMode=border).astype(np.float32)
    # Bound cubic ringing and floating roundoff, including constant fields.
    np.clip(crop, rgb.min(), rgb.max(), out=crop)
    return crop


def build_occlusion_mask(crop_rgb, meta: dict, protect_mask=None):
    """Conservative color/geometry heuristic, not semantic hand segmentation.

    Freeze compact peripheral intrusions, retaining the dominant facial skin.
    Manual protection handles disconnected or indistinguishable same-color hands.
    """
    crop = _rgb(crop_rgb)
    if crop.shape[:2] != (1024, 1024):
        raise ValueError("Expected 1024 crop")
    forward, inverse = _transforms(meta, meta.get('source_hw', ()))
    points = np.asarray(meta.get('landmarks_106'), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Invalid landmarks")
    mapped = np.column_stack((points, np.ones(len(points)))) @ forward.T
    hull = np.zeros((1024, 1024), np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.rint(np.clip(mapped[:, :2], -32768, 32767)).astype(np.int32)), 1)
    u8 = np.rint(crop * 255).astype(np.uint8)
    hsv = cv2.cvtColor(u8, cv2.COLOR_RGB2HSV)
    ycc = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb)
    skin = ((ycc[..., 1] >= 125) & (ycc[..., 1] <= 180) &
            (ycc[..., 2] >= 75) & (ycc[..., 2] <= 135) &
            ((hsv[..., 0] <= 32) | (hsv[..., 0] >= 162)) &
            (hsv[..., 1] >= 20) & (hsv[..., 2] >= 22))
    # Shadow skin is editable; only genuinely dark/non-skin pixels are hair.
    dark_seed = (hsv[..., 2] < 22) | ((hsv[..., 2] < 55) & ~skin)
    dark = cv2.dilate(dark_seed.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    lo, hi = mapped[:, :2].min(axis=0), mapped[:, :2].max(axis=0)
    extent = np.maximum(hi - lo, 1)
    features = np.zeros_like(hull)
    brow_points = []
    # Check standard 2d106det groups geometrically: synthetic fixtures often
    # contain 106 points around an ellipse rather than anatomically ordered data.
    groups = ((33, 43, .30, .36, .09, .035), (43, 52, .30, .29, .12, .03),
              (87, 97, .70, .36, .09, .035), (97, 106, .70, .29, .12, .03),
              (52, 72, .50, .73, .15, .05))
    anatomical = False
    if len(points) == 106:
        grouped = [mapped[start:end, :2] for start, end, *_ in groups]
        le, lb, re, rb, mouth = [group.mean(axis=0) for group in grouped]
        # Relative topology works when the upper hull begins at the brows,
        # unlike a fixed brow fraction of the full synthetic ellipse.
        anatomical = (all(np.all(np.ptp(group, axis=0) < extent*(.45, .25)) for group in grouped)
                      and .15*extent[0] < abs(le[0]-re[0]) < .85*extent[0]
                      and abs(le[1]-re[1]) < .30*extent[1]
                      and lb[1] < le[1] and rb[1] < re[1]
                      and abs(lb[0]-le[0]) < .20*extent[0]
                      and abs(rb[0]-re[0]) < .20*extent[0]
                      and mouth[1] > max(le[1], re[1]) + .15*extent[1])
    for start, end, fx, fy, rx, ry in groups:
        center = lo + extent * (fx, fy)
        group = mapped[start:end, :2]
        if anatomical:
            polygon = cv2.convexHull(np.rint(np.clip(group, -32768, 32767)).astype(np.int32))
            cv2.fillConvexPoly(features, polygon, 1)
        else:
            cv2.ellipse(features, tuple(np.rint(center).astype(int)),
                        tuple(np.maximum(1, np.rint(extent*(rx, ry))).astype(int)), 0, 0, 360, 1, -1)
        if start in (43, 97):
            brow_points.extend(group.tolist() if anatomical else [center.tolist()])
    brow = np.asarray(brow_points)
    forehead = brow.copy()
    forehead[:, 1] -= .35 * max(1., hi[1] - float(brow[:, 1].mean()))
    # Extend only onto visible skin, never across dark hair or non-skin objects.
    extended = np.zeros_like(hull)
    cv2.fillConvexPoly(extended, cv2.convexHull(np.rint(np.clip(
        np.vstack((mapped[:, :2], forehead)), -32768, 32767)).astype(np.int32)), 1)
    hull = np.maximum(hull, extended * (skin & ~dark).astype(np.uint8))
    features = (features != 0) & (hull != 0)
    # Eyes and brows may be dark, but a long connected hair bar is an occluder
    # even where it crosses a feature polygon.
    nd, dl, ds, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    overlap = np.bincount(dl[features], minlength=nd)
    compact = ((ds[:, cv2.CC_STAT_WIDTH] < .35*extent[0]) &
               (ds[:, cv2.CC_STAT_HEIGHT] < .14*extent[1]) &
               (overlap > .5*ds[:, cv2.CC_STAT_AREA]))
    compact[0] = False
    feature_dark = features & compact[dl]
    # Interior edges can separate a touching hand from otherwise connected skin.
    edges = cv2.Canny(cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY), 50, 120)
    edge_barrier = cv2.dilate(edges, np.ones((3, 3), np.uint8)) != 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (skin & ~edge_barrier).astype(np.uint8), connectivity=8)
    inside = np.bincount(labels[hull != 0], minlength=count)
    outside = np.bincount(labels[hull == 0], minlength=count)
    crossing = (inside > 0) & (outside > 16)
    crossing[0] = False
    # Hull margin and non-skin boundaries stay hard protected after feathering.
    interior = cv2.erode(hull, np.ones((9, 9), np.uint8)).astype(bool)
    # A broad connected forehead/neck is normal, not an occluder. Restrict the
    # automatic crossing rule to compact intrusions occupying <25% of the face.
    area = stats[:, cv2.CC_STAT_AREA]
    box_area = stats[:, cv2.CC_STAT_WIDTH] * stats[:, cv2.CC_STAT_HEIGHT]
    crossing &= (inside < .25 * np.count_nonzero(interior)) & (area >= .2 * box_area)
    center, radii = (lo + hi) / 2, np.maximum((hi - lo) * .3, 1)
    cy, cx = np.ogrid[:1024, :1024]
    core = interior & (((cx-center[0])/radii[0])**2 + ((cy-center[1])/radii[1])**2 <= 1)
    core_counts = np.bincount(labels[core], minlength=count)
    crossing &= core_counts < .5 * max(1, np.count_nonzero(core))
    # Include the boundary pixels removed when splitting components at edges.
    intrusions = cv2.dilate(crossing[labels].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & skin
    if np.count_nonzero(intrusions & core) >= .5 * max(1, np.count_nonzero(core)):
        intrusions[core] = False
    protected = ~interior | (~skin & ~features) | (dark & ~feature_dark) | intrusions
    h, w = meta['source_hw']
    yy, xx = np.indices((1024, 1024), dtype=np.float32)
    sx = inverse[0, 0]*xx + inverse[0, 1]*yy + inverse[0, 2]
    sy = inverse[1, 0]*xx + inverse[1, 1]*yy + inverse[1, 2]
    protected |= (sx < 0) | (sx > w-1) | (sy < 0) | (sy > h-1)
    existing = np.asarray(meta.get('protected_crop'))
    if existing.shape != (1024, 1024) or existing.dtype != bool:
        raise ValueError("Invalid hard protection")
    protected |= existing
    scale = float(np.linalg.svd(forward[:2, :2], compute_uv=False).min())
    if protect_mask is not None:
        manual = (_mask(protect_mask, (h, w)) > .5).astype(np.uint8)
        if scale < 1:
            # Cover each destination pixel's source footprint before sampling;
            # nearest-neighbor sampling can miss a one-pixel source line entirely.
            radius = int(np.ceil(.5 / scale))
            manual = cv2.dilate(manual, np.ones((2*radius+1, 2*radius+1), np.uint8))
        projected = cv2.warpAffine(manual.astype(np.float32), forward[:2], (1024, 1024),
                                   flags=cv2.INTER_LINEAR) > 0
        if scale < 1:
            projected = cv2.dilate(projected.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        protected |= projected
    distance = cv2.distanceTransform((~protected).astype(np.uint8), cv2.DIST_L2, 3)
    soft = cv2.GaussianBlur(np.minimum(distance / (12. * max(1., scale)), 1), (0, 0), 2)
    soft[protected] = 0
    return soft.astype(np.float32), protected
