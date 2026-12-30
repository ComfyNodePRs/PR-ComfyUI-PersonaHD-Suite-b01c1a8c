"""Broad specular subtraction and luminance-preserving chroma evenness on CPU."""
import cv2
import numpy as np

from .skin_masking import _image, _mask, _strength, _small_rgb_mask, _copy_result, _njit, _prange


_Y = np.array([[.2126729, .7151522, .0721750]], np.float32)

# Linear interpolation of these sRGB transfer tables is substantially more
# accurate than float Lab's lookup table. It avoids six full-frame power passes.
_GRID = np.linspace(0, 1, 65537, dtype=np.float64)
_DECODE = np.where(_GRID <= .04045, _GRID / 12.92, ((_GRID + .055) / 1.055) ** 2.4).astype(np.float32)
_ENCODE = np.where(_GRID <= .0031308, _GRID * 12.92, 1.055 * _GRID ** (1 / 2.4) - .055).astype(np.float32)
del _GRID


_T = np.linspace(0, 1, 65537, dtype=np.float64)
_LAB_F = np.where(_T > (6/29)**3, np.cbrt(_T), _T/(3*(6/29)**2)+4/29).astype(np.float32)
del _T
_XYZ = np.array([[.4124564, .3575761, .1804375],
                 [.2126729, .7151522, .0721750],
                 [.0193339, .1191920, .9503041]], np.float32)
_WHITE = np.array([.95047, 1., 1.08883], np.float32)


def _lookup(value, table):
    position = min(max(value, 0.), 1.) * 65536
    index = min(int(position), 65535)
    return table[index] + (table[index + 1] - table[index]) * (position - index)


def _inverse_f(value):
    return value**3 if value > 6/29 else 3*(6/29)**2*(value-4/29)


def _adjust_pixel(r, g, b, dl, da, db):
    """Apply a bounded Lab displacement with an exactly constrained CIE Y.

    Displacements, rather than a color-space roundtrip, keep zero fields exact.
    Full-resolution L detail survives subtraction of the smooth matte/AO base.
    """
    if dl == 0 and abs(da) < 1e-7 and abs(db) < 1e-7:
        return r, g, b
    lr, lg, lb = _lookup(r, _DECODE), _lookup(g, _DECODE), _lookup(b, _DECODE)
    fx = _lookup((.4124564*lr+.3575761*lg+.1804375*lb)/.95047, _LAB_F)
    fy = _lookup(.2126729*lr+.7151522*lg+.0721750*lb, _LAB_F)
    fz = _lookup((.0193339*lr+.1191920*lg+.9503041*lb)/1.08883, _LAB_F)
    df = min(dl*100/116, max(fy-4/29, 0.))
    dx = .95047*(_inverse_f(fx-df+da/500)-_inverse_f(fx))
    dy = _inverse_f(fy-df)-_inverse_f(fy)
    dz = 1.08883*(_inverse_f(fz-df-db/200)-_inverse_f(fz))
    dr = 3.2404542*dx-1.5371385*dy-.4985314*dz
    db_linear = .0556434*dx-.2040259*dy+1.0572252*dz
    dg = (dy-.2126729*dr-.0721750*db_linear)/.7151522
    # Scale the entire linear displacement to the gamut boundary. Independent
    # channel clipping would change hue/Y; rejecting it would leave hard holes.
    scale = 1.
    for channel, delta in ((lr, dr), (lg, dg), (lb, db_linear)):
        if delta > 0:
            scale = min(scale, (1-channel)/delta)
        elif delta < 0:
            scale = min(scale, -channel/delta)
    nr, ng, nb = lr+scale*dr, lg+scale*dg, lb+scale*db_linear
    return _lookup(nr, _ENCODE), _lookup(ng, _ENCODE), _lookup(nb, _ENCODE)


if _njit is not None:
    _lookup = _njit(inline='always')(_lookup)
    _inverse_f = _njit(inline='always')(_inverse_f)
    _adjust_pixel = _njit(inline='always')(_adjust_pixel)

    @_njit(nogil=True, cache=False, parallel=True)
    def _lab_pixels(rgb):
        output = np.empty(rgb.shape, np.float32)
        for y in _prange(rgb.shape[0]):
            for x in range(rgb.shape[1]):
                r = _lookup(rgb[y, x, 0], _DECODE)
                g = _lookup(rgb[y, x, 1], _DECODE)
                b = _lookup(rgb[y, x, 2], _DECODE)
                fx = _lookup((.4124564*r+.3575761*g+.1804375*b)/.95047, _LAB_F)
                fy = _lookup(.2126729*r+.7151522*g+.0721750*b, _LAB_F)
                fz = _lookup((.0193339*r+.1191920*g+.9503041*b)/1.08883, _LAB_F)
                output[y, x, 0] = 116*fy-16
                output[y, x, 1] = 500*(fx-fy)
                output[y, x, 2] = 200*(fy-fz)
        return output

    @_njit(nogil=True, cache=False, parallel=True)
    def _chroma_field(smooth, lab, strength, cap):
        output = np.empty(smooth.shape, np.float32)
        for y in _prange(smooth.shape[0]):
            for x in range(smooth.shape[1]):
                da = strength*(smooth[y, x, 0]-lab[y, x, 1])
                db = strength*(smooth[y, x, 1]-lab[y, x, 2])
                norm = (da*da+db*db)**.5
                scale = min(1., cap/max(norm, 1e-8))
                if max(abs(da), abs(db)) < 1e-4:
                    scale = 0.
                output[y, x, 0] = da*scale
                output[y, x, 1] = db*scale
        return output

    @_njit(nogil=True, cache=False, parallel=True)
    def _render_specular(rgb, mask, excess, chroma, output, matte, even):
        for y in _prange(mask.shape[0]):
            for x in range(mask.shape[1]):
                weight = mask[y, x]
                if weight == 0:
                    continue
                dl = excess[y, x]*weight if matte else 0.
                da = chroma[y, x, 0]*weight if even else 0.
                db = chroma[y, x, 1]*weight if even else 0.
                output[y, x, 0], output[y, x, 1], output[y, x, 2] = _adjust_pixel(
                    rgb[y, x, 0], rgb[y, x, 1], rgb[y, x, 2], dl, da, db)
else:
    _render_specular = None
    _lab_pixels = None
    _chroma_field = None


def _linear(rgb):
    if rgb.size == 3:
        return np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    shifted = cv2.addWeighted(rgb, 1 / 1.055, rgb, 0, .055 / 1.055)
    result = cv2.pow(cv2.max(shifted, 0), 2.4)
    low = ((rgb <= .04045).astype(np.uint8)*255)
    cv2.copyTo(cv2.addWeighted(rgb, 1 / 12.92, rgb, 0, 0), low, result)
    return result


def _srgb(linear):
    result = cv2.pow(cv2.max(linear, 0), 1 / 2.4)
    result = cv2.addWeighted(result, 1.055, result, 0, -.055)
    low = ((linear <= .0031308).astype(np.uint8)*255)
    cv2.copyTo(cv2.addWeighted(linear, 12.92, linear, 0, 0), low, result)
    return result


def _weighted_blur(values, weight, sigma):
    numerator = cv2.GaussianBlur(values * weight[..., None], (0, 0), sigma)
    numerator = numerator.reshape(values.shape)  # OpenCV squeezes one-channel images.
    denominator = cv2.GaussianBlur(weight, (0, 0), sigma)
    return numerator / np.maximum(denominator[..., None], 1e-6)


def _lab(rgb):
    """Analytic CIE Lab on small bases, avoiding OpenCV's quantized float LUT."""
    if _lab_pixels is not None:
        return _lab_pixels(rgb)
    xyz = cv2.transform(_linear(rgb), _XYZ) / _WHITE
    f = np.where(xyz > (6/29)**3, np.cbrt(xyz), xyz/(3*(6/29)**2)+4/29)
    return np.stack((116*f[..., 1]-16, 500*(f[..., 0]-f[..., 1]),
                     200*(f[..., 1]-f[..., 2])), axis=-1).astype(np.float32)


def _smoothstep(t):
    t = np.clip(t, 0, 1)
    return t*t*(3-2*t)


def _limit_chroma(delta, cap):
    return delta * np.minimum(1, cap/np.maximum(np.linalg.norm(delta, axis=-1, keepdims=True), 1e-8))


def _apply_lab_fields(rgb, effective, dl, ab, output):
    """OpenCV/NumPy fallback for the same Lab displacement as the fused kernel."""
    linear = _linear(rgb)
    xyz = cv2.transform(linear, _XYZ)/_WHITE
    f = np.where(xyz > (6/29)**3, np.cbrt(xyz), xyz/(3*(6/29)**2)+4/29)
    shift = np.minimum(dl*effective*100/116, np.maximum(f[..., 1]-4/29, 0))
    adjusted = f - shift[..., None]
    adjusted[..., 0] += ab[..., 0]*effective/500
    adjusted[..., 2] -= ab[..., 1]*effective/200
    def inverse(values):
        return np.where(values > 6/29, values**3, 3*(6/29)**2*(values-4/29))
    delta = (inverse(adjusted)-inverse(f))*_WHITE
    dr = 3.2404542*delta[..., 0]-1.5371385*delta[..., 1]-.4985314*delta[..., 2]
    db = .0556434*delta[..., 0]-.2040259*delta[..., 1]+1.0572252*delta[..., 2]
    dg = (delta[..., 1]-.2126729*dr-.0721750*db)/.7151522
    displacement = cv2.merge((dr, dg, db))
    room = np.where(displacement > 0, 1-linear, linear)
    ratios = np.where(displacement == 0, np.inf, room/np.maximum(np.abs(displacement), 1e-20))
    scale = np.clip(ratios.min(axis=2), 0, 1)
    candidate = linear+displacement*scale[..., None]
    changed = (effective > 0) & ((dl > 0) | np.any(np.abs(ab) > 1e-7, axis=-1))
    cv2.copyTo(_srgb(candidate), changed.astype(np.uint8)*255, output)
    return output


def apply_specular_evenness(image, skin_mask, *, matte_skin_control=0.35, skin_evenness=0.25):
    """Subtract a broad normalized-L base and apply bounded constant-L chroma.

    H and D1 remain at full resolution. All fields are calculated at quarter
    resolution and lifted smoothly; no full-resolution detail is blurred away.
    """
    rgb = _image(image)
    mask = _mask(skin_mask, rgb.shape[:2])
    matte = _strength(matte_skin_control, 'matte_skin_control')
    even = _strength(skin_evenness, 'skin_evenness')
    output = image.copy()
    if (matte == 0 and even == 0) or not np.any(mask):
        return output
    small, weight = _small_rgb_mask(rgb, mask)
    lab = _lab(np.clip(small, 0, 1))
    size = (rgb.shape[1], rgb.shape[0])
    correction = np.zeros((1, 1), np.float32)
    chroma = np.zeros((1, 1, 2), np.float32)
    if matte:
        # B8 and B96 are bases at 8px and 96px in source-image coordinates.
        b8 = _weighted_blur(lab[..., :1]/100, weight, 2)[..., 0]
        b96 = _weighted_blur(lab[..., :1]/100, weight, 24)[..., 0]
        broad = np.maximum(b8-b96, 0)
        skin_median_l = float(np.median(lab[..., 0][weight > 0]))
        threshold = max(35., skin_median_l+6.)/100
        q = _smoothstep((b8-threshold)/.12)*np.float32(matte)*_smoothstep(broad/.08)
        excess = np.minimum(broad, .08)*q
        correction = cv2.resize(excess, size, interpolation=cv2.INTER_LINEAR)
    if even:
        smooth = _weighted_blur(lab[..., 1:], weight, 10)
        # Leave numerical headroom for float-Lab measuring tools' quantization.
        if _chroma_field is not None:
            delta = _chroma_field(smooth, lab, even, 2.8)
        else:
            delta = _limit_chroma(np.float32(even)*(smooth-lab[..., 1:]), 2.8)
            delta[np.max(np.abs(delta), axis=-1) < 1e-4] = 0
        chroma = cv2.resize(delta, size, interpolation=cv2.INTER_LINEAR)
    if _render_specular is not None:
        _render_specular(rgb, mask, correction, chroma, output, bool(matte), bool(even))
        return output
    return _apply_lab_fields(rgb, mask, correction, chroma, output)
