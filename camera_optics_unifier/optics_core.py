"""Small, deterministic CPU camera effects on display-referred float32 RGB."""
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import os

import cv2
import numpy as np

try:
    from numba import njit, prange, get_num_threads, set_num_threads
except ImportError:  # Optional acceleration; NumPy/OpenCV remain supported.
    njit = None


def _run_kernel(function, *args):
    # Numba's thread mask is local to the calling thread. Bound these small
    # memory-bandwidth kernels, and restore the caller's configuration.
    previous = get_num_threads()
    set_num_threads(min(previous, 4))
    try:
        return function(*args)
    finally:
        set_num_threads(previous)


if njit is not None:
    @njit(cache=False, nogil=True, parallel=True)
    def _valid_pixels(frame):
        invalid = 0
        flat = frame.reshape((frame.shape[0], frame.shape[1]*3))
        for y in prange(flat.shape[0]):
            row_invalid = 0
            for x in range(flat.shape[1]):
                value = flat[y, x]
                row_invalid += not (value >= np.float32(0.) and value <= np.float32(1.))
            invalid += row_invalid
        return invalid == 0

    @njit(cache=False, nogil=True, fastmath=True)
    def _ca_weight(light, gx, gy, edge_floor):
        weight = np.empty_like(light)
        for y in range(light.shape[0]):
            for x in range(light.shape[1]):
                t = min(np.float32(1.), max(np.float32(0.), (np.sqrt(gx[y, x]**2+gy[y, x]**2)-edge_floor)/np.float32(.065)))
                edge = t*t*(np.float32(3.)-np.float32(2.)*t)
                highlight = min(np.float32(1.), max(np.float32(0.), (light[y, x]-np.float32(.65))/np.float32(.3)))
                weight[y, x] = edge*(np.float32(.6)+np.float32(.4)*highlight)
        return weight

    @njit(cache=False, nogil=True, parallel=True)
    def _blend_ca(rgb, red, blue, weight):
        out = np.empty_like(rgb)
        for y in prange(rgb.shape[0]):
            for x in range(rgb.shape[1]):
                w = weight[y, x]
                out[y, x, 0] = rgb[y, x, 0]+w*(red[y, x]-rgb[y, x, 0])
                out[y, x, 1] = rgb[y, x, 1]
                out[y, x, 2] = rgb[y, x, 2]+w*(blue[y, x]-rgb[y, x, 2])
        return out

    @njit(cache=False, nogil=True, parallel=True)
    def _blend_corners(rgb, blurred, mask, amount):
        for y in prange(rgb.shape[0]):
            for x in range(rgb.shape[1]):
                w = amount*mask[y, x]
                for c in range(3):
                    blurred[y, x, c] = rgb[y, x, c]+w*(blurred[y, x, c]-rgb[y, x, c])
        return blurred

    @njit(cache=False, nogil=True, parallel=True)
    def _blend_grain(rgb, luma, chroma, table, ratio):
        for y in prange(rgb.shape[0]):
            for x in range(rgb.shape[1]):
                light = np.float32(.2126)*rgb[y, x, 0]+np.float32(.7152)*rgb[y, x, 1]+np.float32(.0722)*rgb[y, x, 2]
                position = min(np.float32(4095.), max(np.float32(0.), light*np.float32(4095.)))
                index = int(position)
                fraction = position-np.float32(index)
                sigma = table[index]+fraction*(table[min(index+1, 4095)]-table[index])
                for c in range(3):
                    value = rgb[y, x, c]+sigma*(luma[y, x]+ratio*chroma[y, x, c])
                    chroma[y, x, c] = min(np.float32(1.), max(np.float32(0.), value))
        return chroma

    @njit(cache=False, nogil=True, parallel=True)
    def _highlight_mask(rgb):
        mask = np.empty(rgb.shape[:2], np.float32)
        for y in prange(rgb.shape[0]):
            for x in range(rgb.shape[1]):
                light = np.float32(.2126)*rgb[y, x, 0]+np.float32(.7152)*rgb[y, x, 1]+np.float32(.0722)*rgb[y, x, 2]
                e = max(np.float32(0.), (light-np.float32(.86))/np.float32(.14))
                mask[y, x] = e/(np.float32(1.)+e)
        return mask

    @njit(cache=False, nogil=True, parallel=True)
    def _blend_halation(rgb, spread, amount):
        out = np.empty_like(rgb)
        warm = (np.float32(1.), np.float32(.48), np.float32(.18))
        for y in prange(rgb.shape[0]):
            for x in range(rgb.shape[1]):
                light = np.float32(.2126)*rgb[y, x, 0]+np.float32(.7152)*rgb[y, x, 1]+np.float32(.0722)*rgb[y, x, 2]
                e = max(np.float32(0.), (light-np.float32(.86))/np.float32(.14))
                roll = np.float32(1.)-np.float32(.06)*amount*e*e/(np.float32(1.)+e)
                bloom = np.float32(.16)*amount*spread[y, x]
                for c in range(3):
                    value = rgb[y, x, c]*roll+bloom*warm[c]*(np.float32(1.)-rgb[y, x, c])
                    out[y, x, c] = min(np.float32(1.), max(np.float32(0.), value))
        return out


@lru_cache(maxsize=2)
def _noise_sigma_table(strength):
    light = np.linspace(0., 1., 4096, dtype=np.float32)
    sigma = np.float32(strength)*(np.float32(.004)+np.float32(.014)*np.power(np.float32(1.)-light, np.float32(1.6)))
    sigma.setflags(write=False)
    return sigma


@lru_cache(maxsize=1)
def _noise_worker():
    return ThreadPoolExecutor(max_workers=3, thread_name_prefix='optics-noise')


def _fill_noise_chunk(luma, chroma, seed, chunk):
    # Fixed independent streams write disjoint, contiguous row ranges. The
    # result is identical whether chunks run serially or concurrently.
    for field, array in enumerate((luma, chroma)):
        start, stop = chunk*array.shape[0]//4, (chunk+1)*array.shape[0]//4
        target = array[start:stop]
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(field, chunk)))
        rng.standard_normal(target.shape, dtype=np.float32, out=target)


_STAGES = ("fft", "harmony", "ca", "softness", "halation", "grain")
PRESET_MULTIPLIERS: dict[str, dict[str, float]] = {
    name: dict(zip(_STAGES, values))
    for name, values in (
        ("iphone_16_pro_indoor", (1., 1., .5, .6, .7, 1.)),
        ("iphone_16_pro_daylight", (1., 1., .4, .4, .4, .35)),
        ("sony_35mm_candid", (1., 1., .7, .7, .8, .65)),
        ("custom", (1., 1., 1., 1., 1., 1.)),
    )
}


def compute_luminance(rgb: np.ndarray) -> np.ndarray:
    """Rec.709 display-referred luminance, with no transfer-function conversion."""
    return cv2.transform(rgb, np.array([[.2126, .7152, .0722]], dtype=np.float32))


def _resolution_scale(height, width):
    return float(np.clip(max(height, width)/1920., .45, 2.2))


@lru_cache(maxsize=2)
def _portrait_optics_weight(height, width):
    """Protect the entire head rectangle, with a smooth transition outside it."""
    y, x = np.ogrid[:height, :width]
    nx, ny = x/max(width-1, 1), y/max(height-1, 1)
    distance = np.maximum(np.clip((np.abs(nx-.5)-.25)/.05, 0., 1.),
                          np.clip((np.abs(ny-.215)-.165)/.04, 0., 1.))
    weight = (distance*distance*(3.-2.*distance)).astype(np.float32)
    weight.setflags(write=False)
    return weight


@lru_cache(maxsize=2)
def _radial_geometry(height: int, width: int) -> tuple[np.ndarray, ...]:
    """Cache only two shapes; all cached arrays are immutable."""
    y, x = np.indices((height, width), dtype=np.float32)
    cx, cy = (width-1)*.5, (height-1)*.5
    diagonal = float(np.hypot(cx, cy)) or 1.
    dx, dy = (x-cx)/diagonal, (y-cy)/diagonal
    radius = np.hypot(dx, dy)
    mask = np.clip((radius-np.float32(.65))/np.float32(.35), 0., 1.)**2
    if height > width:
        mask *= _portrait_optics_weight(height, width)
    result = (x, y, dx, dy, mask)
    for array in result:
        array.setflags(write=False)
    return result


@lru_cache(maxsize=2)
def _ca_maps(height: int, width: int, amount: float) -> tuple[np.ndarray, ...]:
    x, y, dx, dy, _ = _radial_geometry(height, width)
    offset = np.float32(1.5*amount*_resolution_scale(height, width))
    maps = (x+offset*dx, y+offset*dy, x-offset*dx, y-offset*dy)
    for array in maps:
        array.setflags(write=False)
    return maps


def apply_lateral_ca(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Opposing red/blue radial shifts, restricted to visible edges."""
    if strength <= 0:
        return rgb.copy()
    amount = float(np.clip(strength, 0., 1.))
    height, width = rgb.shape[:2]
    small = cv2.resize(rgb, (max(1, (width+1)//2), max(1, (height+1)//2)), interpolation=cv2.INTER_AREA)
    luminance = compute_luminance(small)
    gx = cv2.Sobel(luminance, cv2.CV_32F, 1, 0, ksize=3, scale=1/8)
    gy = cv2.Sobel(luminance, cv2.CV_32F, 0, 1, ksize=3, scale=1/8)
    # At subtle settings, grain-level gradients cannot produce visible CA.
    # The full-strength control retains sensitivity to low-contrast edges.
    edge_floor = np.float32(.005+.025*(1.-amount))
    if njit is not None:
        weight = _ca_weight(luminance, gx, gy, edge_floor)
    else:
        edge = np.clip((np.hypot(gx, gy)-edge_floor)/.065, 0., 1.)
        edge = edge*edge*(3.-2.*edge)
        weight = edge*(.6 + .4*np.clip((luminance-.65)/.3, 0., 1.))
    if cv2.minMaxLoc(weight)[1] <= 0.:
        return rgb
    maps = _ca_maps(height, width, amount)
    weight = cv2.resize(weight, (width, height), interpolation=cv2.INTER_LINEAR)
    if height > width:
        weight *= _portrait_optics_weight(height, width)
    if njit is not None:
        red = cv2.remap(rgb[..., 0], maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        blue = cv2.remap(rgb[..., 2], maps[2], maps[3], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        return _run_kernel(_blend_ca, rgb, red, blue, weight)
    result = rgb.copy()
    for channel, mx, my in ((0, maps[0], maps[1]), (2, maps[2], maps[3])):
        source = cv2.extractChannel(rgb, channel)
        shifted = cv2.remap(source, mx, my, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT_101)
        cv2.subtract(shifted, source, dst=shifted)
        cv2.multiply(shifted, weight, dst=shifted)
        cv2.add(shifted, source, dst=shifted)
        cv2.insertChannel(shifted, result, channel)
    return result


def apply_corner_softness(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Leave the central disk exactly intact and soften only the corners."""
    if strength <= 0:
        return rgb.copy()
    amount = float(np.clip(strength, 0., 1.))
    mask = _radial_geometry(*rgb.shape[:2])[-1]
    height, width = rgb.shape[:2]
    # Blur at native resolution so resampling cannot impose a fixed pixel floor.
    sigma = (.6+.6*amount)*_resolution_scale(height, width)
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)
    if njit is not None:
        return _run_kernel(_blend_corners, rgb, blurred, mask, np.float32(amount))
    cv2.subtract(blurred, rgb, dst=blurred)
    weight = cv2.multiply(mask, amount)
    cv2.multiply(blurred, cv2.merge((weight, weight, weight)), dst=blurred)
    cv2.add(blurred, rgb, dst=blurred)
    return blurred


def apply_highlight_halation(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Highlight-only shoulder and warm headroom-bounded optical scatter."""
    if strength <= 0:
        return rgb.copy()
    amount = float(np.clip(strength, 0., 1.))
    if njit is not None:
        shoulder = _run_kernel(_highlight_mask, rgb)
        if cv2.minMaxLoc(shoulder)[1] <= 0.:
            return rgb
    else:
        luminance = compute_luminance(rgb)
        if cv2.minMaxLoc(luminance)[1] <= .86:
            return rgb
        excess = cv2.max(cv2.subtract(luminance, .86), 0.)
        excess *= np.float32(1/.14)
        shoulder = excess/(1.+excess)
    height, width = rgb.shape[:2]
    small = cv2.resize(shoulder, (max(1, (width+3)//4), max(1, (height+3)//4)), interpolation=cv2.INTER_AREA)
    spread = cv2.GaussianBlur(small, (0, 0), 3.5*_resolution_scale(height, width), borderType=cv2.BORDER_REFLECT_101)
    spread = cv2.resize(spread, (width, height), interpolation=cv2.INTER_LINEAR)
    if njit is not None:
        return _run_kernel(_blend_halation, rgb, spread, np.float32(amount))
    rolled = rgb*(1.-(.06*amount*excess*shoulder)[..., None])
    warm = np.array((1., .48, .18), dtype=np.float32)
    bloom = (.16*amount*spread)[..., None]*warm
    return np.clip(rolled + bloom*(1.-rgb), 0., 1.).astype(np.float32)


def apply_iso_sensor_noise(rgb: np.ndarray, strength: float, seed: int,
                           chroma_ratio: float = .22) -> np.ndarray:
    """Signal-dependent luminance noise and independent coarser chroma grain."""
    if strength <= 0:
        return rgb.copy()
    height, width = rgb.shape[:2]
    seed = int(seed) & ((1 << 64)-1)
    luma_noise = np.empty((height, width), np.float32)
    chroma = np.empty(((height+1)//2, (width+1)//2, 3), np.float32)
    if height*width >= 65536:
        futures = [_noise_worker().submit(_fill_noise_chunk, luma_noise, chroma, seed, chunk) for chunk in range(3)]
        _fill_noise_chunk(luma_noise, chroma, seed, 3)
        for future in futures:
            future.result()
    else:
        for chunk in range(4):
            _fill_noise_chunk(luma_noise, chroma, seed, chunk)
    # A subtle 3x3 sensor component introduces local correlation. Normalize
    # its analytic variance, retaining the existing signal-dependent noise std.
    correlated = cv2.GaussianBlur(luma_noise, (3, 3), 0., borderType=cv2.BORDER_REFLECT_101)
    luma_noise = cv2.addWeighted(luma_noise, .55, correlated, .45, 0.)
    luma_noise *= np.float32(1./np.sqrt(.55**2+2*.55*.45*.25+.45**2*9/64))
    chroma = cv2.transform(chroma, np.eye(3, dtype=np.float32)-np.full((3, 3), np.float32(1/3), np.float32))
    chroma = cv2.resize(chroma, (width, height), interpolation=cv2.INTER_LINEAR)
    if njit is not None:
        return _run_kernel(_blend_grain, rgb, luma_noise, chroma, _noise_sigma_table(float(strength)), np.float32(chroma_ratio))
    luminance = compute_luminance(rgb)
    sigma_y = cv2.pow(cv2.max(cv2.subtract(1., luminance), 0.), 1.6)
    sigma_y *= np.float32(strength*.014)
    sigma_y += np.float32(strength*.004)
    for channel in range(3):
        noise = cv2.extractChannel(chroma, channel)
        cv2.scaleAdd(noise, float(chroma_ratio), luma_noise, dst=noise)
        cv2.multiply(noise, sigma_y, dst=noise)
        cv2.add(noise, cv2.extractChannel(rgb, channel), dst=noise)
        cv2.max(noise, 0., dst=noise)
        cv2.min(noise, 1., dst=noise)
        cv2.insertChannel(noise, chroma, channel)
    return chroma
