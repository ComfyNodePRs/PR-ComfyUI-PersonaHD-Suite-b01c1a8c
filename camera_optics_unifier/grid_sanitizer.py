"""Conservative, skin-aware suppression of isolated periodic FFT artifacts."""
import math
from functools import lru_cache

import cv2
import numpy as np

from .optics_core import compute_luminance, njit, _run_kernel


if njit is not None:
    from numba import prange
    @njit(cache=False, nogil=True, inline='always')
    def _smooth_scalar(low, high, value):
        t = min(np.float32(1.), max(np.float32(0.), (value-low)/(high-low)))
        return t*t*(np.float32(3.)-np.float32(2.)*t)

    @njit(cache=False, nogil=True, parallel=True, fastmath=True)
    def _surface_kernel(rgb, luminance, gx, gy, laplacian, skin_only):
        skin = np.empty_like(luminance)
        detail = np.empty_like(luminance)
        for y in prange(luminance.shape[0]):
            for x in range(luminance.shape[1]):
                red, green, blue = rgb[y, x, 0], rgb[y, x, 1], rgb[y, x, 2]
                light = luminance[y, x]
                cr = np.float32(.5)+np.float32(.713)*(red-light)
                cb = np.float32(.5)+np.float32(.564)*(blue-light)
                skin[y, x] = (np.float32(1.) if not skin_only else
                    _smooth_scalar(np.float32(.515), np.float32(.555), cr)
                    *(np.float32(1.)-_smooth_scalar(np.float32(.69), np.float32(.75), cr))
                    *_smooth_scalar(np.float32(.28), np.float32(.34), cb)
                    *(np.float32(1.)-_smooth_scalar(np.float32(.49), np.float32(.53), cb))
                    *_smooth_scalar(np.float32(.005), np.float32(.05), red-green)
                    *_smooth_scalar(np.float32(.015), np.float32(.07), red-blue)
                    *_smooth_scalar(np.float32(.02), np.float32(.08), light))
                gradient = np.sqrt(gx[y, x]*gx[y, x]+gy[y, x]*gy[y, x])
                detail[y, x] = max(_smooth_scalar(np.float32(.045), np.float32(.10), gradient),
                                   _smooth_scalar(np.float32(.075), np.float32(.20), abs(laplacian[y, x])))
        return skin, detail

    @njit(cache=False, nogil=True, parallel=True, fastmath=True)
    def _project_carriers(residual, window, xc, xs, yc, ys, y0, x0):
        coefficients = np.zeros((xc.shape[0], 2), np.float32)
        normalization = max(window.sum(), np.float32(1e-8))
        for k in prange(xc.shape[0]):
            real, imag = np.float32(0.), np.float32(0.)
            for y in range(residual.shape[0]):
                for x in range(residual.shape[1]):
                    c = xc[k, x+x0]*yc[k, y+y0]-xs[k, x+x0]*ys[k, y+y0]
                    s = xs[k, x+x0]*yc[k, y+y0]+xc[k, x+x0]*ys[k, y+y0]
                    value = residual[y, x]*window[y, x]
                    real += value*c
                    imag += value*s
            coefficients[k, 0] = np.float32(2.)*real/normalization
            coefficients[k, 1] = np.float32(2.)*imag/normalization
        return coefficients

    @njit(cache=False, nogil=True, parallel=True, fastmath=True)
    def _subtract_carriers(rgb, skin, detail, xc, xs, yc, ys, coefficients, amount):
        out = np.empty_like(rgb)
        for y in prange(rgb.shape[0]):
            for x in range(rgb.shape[1]):
                carrier = np.float32(0.)
                for k in range(xc.shape[0]):
                    c = xc[k, x]*yc[k, y]-xs[k, x]*ys[k, y]
                    s = xs[k, x]*yc[k, y]+xc[k, x]*ys[k, y]
                    carrier += coefficients[k, 0]*c+coefficients[k, 1]*s
                delta = -amount*skin[y, x]*detail[y, x]*carrier
                for channel in range(3):
                    out[y, x, channel] = min(np.float32(1.), max(np.float32(0.), rgb[y, x, channel]+delta))
        return out


@lru_cache(maxsize=2)
def _carrier_axes(height, width, frequencies):
    x = np.arange(width, dtype=np.float32)*np.float32(2*np.pi)
    y = np.arange(height, dtype=np.float32)*np.float32(2*np.pi)
    xc = np.stack([np.cos(np.float32(fx)*x) for fy, fx in frequencies])
    xs = np.stack([np.sin(np.float32(fx)*x) for fy, fx in frequencies])
    yc = np.stack([np.cos(np.float32(fy)*y) for fy, fx in frequencies])
    ys = np.stack([np.sin(np.float32(fy)*y) for fy, fx in frequencies])
    for array in (xc, xs, yc, ys):
        array.setflags(write=False)
    return xc, xs, yc, ys


def _repair_sparse(rgb, analysis_rgb, skin_mask, surface, detail, magnitude, pairs, strength, y0, x0):
    """Project only isolated carriers: a narrow spectral notch without a large IDFT."""
    height, width = magnitude.shape
    frequencies = []
    for py, px in pairs:
        offsets = []
        for values in (magnitude[py-1:py+2, px], magnitude[py, px-1:px+2]):
            a, b, c = np.log(np.maximum(values, np.float32(1e-12)))
            denominator = float(a-2*b+c)
            offsets.append(float(np.clip(.5*(a-c)/denominator, -.5, .5)) if abs(denominator) > 1e-8 else 0.)
        frequencies.append(((py-height//2+offsets[0])/height,
                            (px-width//2+offsets[1])/width))
    axes = _carrier_axes(*rgb.shape[:2], tuple(frequencies))
    light = compute_luminance(analysis_rgb)
    residual = light-cv2.GaussianBlur(light, (0, 0), 3.)
    window = _spectral_geometry(*light.shape)[0]
    if skin_mask is not None:
        support = cv2.erode((skin_mask > .25).astype(np.float32), np.ones((9, 9), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        window = window*cv2.GaussianBlur(support, (9, 9), 1.5)
    if njit is not None:
        coefficients = _run_kernel(_project_carriers, residual, window, *axes, y0, x0)
    else:
        coefficients = np.empty((len(frequencies), 2), np.float32)
        xc, xs, yc, ys = axes
        for k in range(len(frequencies)):
            c = (yc[k, y0:y0+light.shape[0], None]*xc[k, None, x0:x0+light.shape[1]]
                 - ys[k, y0:y0+light.shape[0], None]*xs[k, None, x0:x0+light.shape[1]])
            s = (ys[k, y0:y0+light.shape[0], None]*xc[k, None, x0:x0+light.shape[1]]
                 + yc[k, y0:y0+light.shape[0], None]*xs[k, None, x0:x0+light.shape[1]])
            coefficients[k] = (2*np.sum(residual*window*c)/max(float(window.sum()), 1e-8),
                               2*np.sum(residual*window*s)/max(float(window.sum()), 1e-8))
    for k, (fy, fx) in enumerate(frequencies):
        coefficients[k] /= np.float32(max(1e-4, 1-math.exp(-2*math.pi**2*9*(fy*fy+fx*fx))))
    attenuation = np.float32(1-(1-float(np.clip(strength, 0., 1.)))**2)
    if njit is not None:
        return _run_kernel(_subtract_carriers, rgb, surface, detail, *axes, coefficients, attenuation)
    carrier = np.zeros(rgb.shape[:2], np.float32)
    xc, xs, yc, ys = axes
    for k in range(len(frequencies)):
        carrier += (coefficients[k, 0]*(yc[k, :, None]*xc[k]-ys[k, :, None]*xs[k])
                    + coefficients[k, 1]*(ys[k, :, None]*xc[k]+yc[k, :, None]*xs[k]))
    return np.clip(rgb-(attenuation*surface*detail*carrier)[..., None], 0., 1.).astype(np.float32)


def _repair_fft(rgb, surface, detail, magnitude, pairs, strength):
    # Small frames retain the wider notch, including modulation sidebands in
    # alternating herringbone. Their complete DFT is already inexpensive.
    height, width = rgb.shape[:2]
    dh, dw = cv2.getOptimalDFTSize(height), cv2.getOptimalDFTSize(width)
    notch = np.ones((dh, dw), np.float32)
    amount = float(np.clip(strength, 0., 1.))
    offsets = np.arange(-8, 9, dtype=np.int32)
    gaussian = np.exp(-(offsets[:, None]**2+offsets[None, :]**2)/np.float32(4.5))
    for py, px in pairs:
        py = int(round((py-magnitude.shape[0]//2)/magnitude.shape[0]*dh)) % dh
        px = int(round((px-magnitude.shape[1]//2)/magnitude.shape[1]*dw)) % dw
        for cy, cx in ((py, px), ((-py) % dh, (-px) % dw)):
            notch[np.ix_((cy+offsets) % dh, (cx+offsets) % dw)] *= (1.-amount*gaussian)**2
    light = compute_luminance(rgb)
    padded = cv2.copyMakeBorder(light, 0, dh-height, 0, dw-width, cv2.BORDER_REFLECT_101)
    spectrum = cv2.dft(padded, flags=cv2.DFT_COMPLEX_OUTPUT)
    cv2.multiply(spectrum, cv2.merge((notch, notch)), dst=spectrum)
    repaired = cv2.idft(spectrum, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)[:height, :width]
    return np.clip(rgb+(surface*detail*(repaired-light))[..., None], 0., 1.).astype(np.float32)


def _smoothstep(low: float, high: float, value: np.ndarray) -> np.ndarray:
    t = np.clip((value-low)/(high-low), 0., 1.)
    return t*t*(3.-2.*t)


def estimate_skin_and_smooth_weights(rgb: np.ndarray, skin_only: bool = True
                                     ) -> tuple[np.ndarray, np.ndarray]:
    """Soft skin likelihood and a separate edge/texture protection mask."""
    height, width = rgb.shape[:2]
    if max(height, width) > 640:
        small = cv2.resize(rgb, ((width+1)//2, (height+1)//2), interpolation=cv2.INTER_AREA)
        skin, smooth = _surface_weights(small, skin_only, derivative_scale=.5)
        return (cv2.resize(skin, (width, height), interpolation=cv2.INTER_LINEAR),
                cv2.resize(smooth, (width, height), interpolation=cv2.INTER_LINEAR))
    return _surface_weights(rgb, skin_only)


def _surface_weights(rgb, skin_only, derivative_scale=1.):
    luminance = compute_luminance(rgb)
    # Derivatives are measured per original pixel, including on the half-size
    # path. Otherwise a fine grid is mistaken for protected texture there.
    gx = cv2.Sobel(luminance, cv2.CV_32F, 1, 0, ksize=3, scale=derivative_scale/8)
    gy = cv2.Sobel(luminance, cv2.CV_32F, 0, 1, ksize=3, scale=derivative_scale/8)
    lap = cv2.Laplacian(luminance, cv2.CV_32F, scale=derivative_scale**2)
    if njit is not None:
        skin, detail = _run_kernel(_surface_kernel, rgb, luminance, gx, gy, lap, skin_only)
        if skin_only:
            skin = cv2.GaussianBlur(skin, (0, 0), 1.2)
        return skin, cv2.subtract(1., cv2.dilate(detail, np.ones((3, 3), np.uint8)))
    if skin_only:
        red, green, blue = (rgb[..., c] for c in range(3))
        cr, cb = .5+.713*(red-luminance), .5+.564*(blue-luminance)
        skin = (_smoothstep(.515, .555, cr)*(1.-_smoothstep(.69, .75, cr))
                * _smoothstep(.28, .34, cb)*(1.-_smoothstep(.49, .53, cb))
                * _smoothstep(.005, .05, red-green)
                * _smoothstep(.015, .07, red-blue)
                * _smoothstep(.02, .08, luminance))
        skin = cv2.GaussianBlur(skin, (0, 0), 1.2)
    else:
        skin = np.ones_like(luminance)
    gradient = cv2.magnitude(gx, gy)
    laplacian = np.abs(lap)
    # A .04 diagonal grid has slopes below .035; actual edges are protected
    # with a dilated footprint so a notch cannot soften their shoulders.
    detail = np.maximum(_smoothstep(.045, .10, gradient),
                        _smoothstep(.075, .20, laplacian))
    detail = cv2.dilate(detail, np.ones((3, 3), np.uint8))
    return skin.astype(np.float32), (1.-detail).astype(np.float32)


@lru_cache(maxsize=2)
def _spectral_geometry(height, width):
    # Native-pixel crops keep the sampling rate unchanged. Padding changes only
    # bin spacing, so ky / DFT_height is still cycles per original image pixel.
    dh, dw = cv2.getOptimalDFTSize(height), cv2.getOptimalDFTSize(width)
    ky = (np.arange(dh, dtype=np.float32)-dh//2)[:, None]
    kx = (np.arange(dw, dtype=np.float32)-dw//2)[None, :]
    fy, fx = ky/dh, kx/dw
    eligible = ((fy*fy+fx*fx >= (12./max(dh, dw))**2)
                & (np.abs(ky) > 2) & (np.abs(kx) > 2)
                & (np.abs(ky) < dh//2-1) & (np.abs(kx) < dw//2-1))
    window = cv2.createHanningWindow((width, height), cv2.CV_32F)**2 if min(height, width) > 1 else np.ones((height, width), np.float32)
    for array in (window, eligible, ky, kx):
        array.setflags(write=False)
    return window, eligible, ky, kx


def _analysis_crop(rgb, skin_mask):
    height, width = rgb.shape[:2]
    ch, cw = min(height, 512), min(width, 512)
    cy, cx = height//2, width//2
    if skin_mask is not None and (height > ch or width > cw):
        # Choose the most supported native-pixel window, rather than resizing
        # the image (which aliases fine grids and changes their frequencies).
        sample = cv2.resize(skin_mask, (max(1, width//16), max(1, height//16)), interpolation=cv2.INTER_AREA)
        scores = cv2.boxFilter(sample, -1, (max(1, cw//16), max(1, ch//16)), normalize=False, borderType=cv2.BORDER_CONSTANT)
        iy, ix = np.unravel_index(scores.argmax(), scores.shape)
        cy, cx = int((iy+.5)*height/sample.shape[0]), int((ix+.5)*width/sample.shape[1])
    y0, x0 = min(max(0, cy-ch//2), height-ch), min(max(0, cx-cw//2), width-cw)
    return (rgb[y0:y0+ch, x0:x0+cw],
            None if skin_mask is None else skin_mask[y0:y0+ch, x0:x0+cw])


def _spectrum(rgb: np.ndarray, skin_mask: np.ndarray | None = None
              ) -> tuple[np.ndarray, np.ndarray]:
    rgb, skin_mask = _analysis_crop(rgb, skin_mask)
    height, width = rgb.shape[:2]
    window, eligible, ky, kx = _spectral_geometry(height, width)
    luminance = compute_luminance(rgb)
    if skin_mask is not None:
        # Hard support is eroded BEFORE tapering. Blurring an unbounded skin
        # likelihood would leak adjacent fabric carriers into clean skin.
        support = (np.asarray(skin_mask) > .25).astype(np.float32)
        support = cv2.erode(support, np.ones((9, 9), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        support = cv2.GaussianBlur(support, (9, 9), 1.5)
        if not np.any(support):
            return np.zeros(eligible.shape, np.float32), eligible
        # Fill excluded pixels before detrending, preventing filter bleed from
        # non-skin into the otherwise clean supported region.
        mean = float(np.sum(luminance*support)/max(float(support.sum()), 1e-8))
        luminance = mean+(luminance-mean)*support
        window = window*support
    trend = cv2.GaussianBlur(luminance, (0, 0), 3., borderType=cv2.BORDER_REFLECT_101)
    residual = luminance-trend
    residual -= residual.mean(dtype=np.float32)
    residual *= window
    dh, dw = eligible.shape
    padded = cv2.copyMakeBorder(residual, 0, dh-height, 0, dw-width, cv2.BORDER_CONSTANT)
    spectrum = cv2.dft(padded, flags=cv2.DFT_COMPLEX_OUTPUT)
    magnitude = np.fft.fftshift(cv2.magnitude(spectrum[..., 0], spectrum[..., 1]))
    return magnitude, eligible


def _analysis_report(magnitude, eligible, include_preview):
    height, width = magnitude.shape
    report = dict(peak_ratio=0., max_hf=0., median_hf=0., dominant_freq=None,
                  grid_angle_deg=None, angle_convention='wave_vector_atan2_mod_180',
                  eligible=False, reason='no_eligible_bins', isolated_pairs=0,
                  heatmap_preview=None)
    if include_preview:
        preview = np.log1p(np.where(eligible, magnitude, 0.))
        preview /= max(float(preview.max()), 1e-12)
        report['heatmap_preview'] = np.repeat(preview[..., None], 3, axis=2)
    values = magnitude[eligible]
    if not values.size:
        return report
    max_hf, median_hf = float(values.max()), float(np.median(values))
    report.update(max_hf=max_hf, median_hf=median_hf)
    if max_hf < 1e-5*math.sqrt(height*width):
        report['reason'] = 'negligible_hf'
        return report
    peak = np.unravel_index(np.argmax(np.where(eligible, magnitude, -1.)), magnitude.shape)
    fy, fx = (peak[0]-height//2)/height, (peak[1]-width//2)/width
    rayleigh_scale = math.sqrt(math.log(max(values.size, 16)/math.log(2))/math.log(2))
    # A small absolute sensor floor also makes pure synthetic carriers stable
    # after repair, instead of dividing roundoff by roundoff.
    ratio = max_hf/max(median_hf, .001*math.sqrt(height*width))*1.6/rayleigh_scale
    pairs = _isolated_pairs(magnitude, eligible) if ratio >= 3.2 else []
    report.update(peak_ratio=ratio, dominant_freq=(float(fy), float(fx)),
                  grid_angle_deg=math.degrees(math.atan2(fy, fx)) % 180.,
                  eligible=True, reason='ok', isolated_pairs=len(pairs))
    return report


def analyze_periodic_grid(rgb: np.ndarray, skin_mask: np.ndarray | None = None,
                          include_preview: bool = True) -> dict:
    """Analyze at native pixel pitch; previews are optional and bounded to 512px."""
    magnitude, eligible = _spectrum(rgb, skin_mask)
    report = _analysis_report(magnitude, eligible, include_preview)
    if include_preview and report['heatmap_preview'].shape[:2] != rgb.shape[:2]:
        report['heatmap_preview'] = cv2.resize(report['heatmap_preview'], (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    return report


def _isolated_pairs(magnitude: np.ndarray, eligible: np.ndarray) -> list[tuple[int, int]]:
    """Select compact spikes, rejecting broad ridges caused by sharp edges."""
    height, width = magnitude.shape
    available = eligible.copy()
    pairs = []
    maximum = float(magnitude[eligible].max()) if np.any(eligible) else 0.
    for _ in range(32):
        scores = np.where(available, magnitude, 0.)
        peak = np.unravel_index(scores.argmax(), scores.shape)
        value = float(scores[peak])
        if value < max(.08*maximum, 1e-5*math.sqrt(height*width)):
            break
        py, px = peak
        qy, qx = (2*(height//2)-py) % height, (2*(width//2)-px) % width
        y0, y1, x0, x1 = max(0, py-6), min(height, py+7), max(0, px-6), min(width, px+7)
        yy = np.arange(y0, y1)[:, None]-py
        xx = np.arange(x0, x1)[None, :]-px
        radius2 = yy*yy+xx*xx
        ring = magnitude[y0:y1, x0:x1][(radius2 >= 9) & (radius2 <= 36)]
        # The 90th percentile detects a ridge even when its median is dark.
        background = float(np.percentile(ring, 90)) if ring.size else value
        compact = value > 5.*max(background, 1e-8)
        conjugate = eligible[qy, qx] and magnitude[qy, qx] >= .8*value
        if compact and conjugate and (py != qy or px != qx):
            pairs.append((int(py), int(px)))
            if len(pairs) == 4:
                break
        for cy, cx in ((py, px), (qy, qx)):
            available[max(0, cy-4):min(height, cy+5), max(0, cx-4):min(width, cx+5)] = False
    return pairs


def sanitize_periodic_grid(rgb: np.ndarray, strength: float = .75,
                           peak_threshold: float = 3.2, skin_only: bool = True,
                           include_preview: bool = True
                           ) -> tuple[np.ndarray, dict]:
    """Notch isolated conjugate spikes; blend only their delta on usable surfaces."""
    # Locate skin cheaply, then classify the selected native-pixel crop. Full
    # frame blend weights are needed only after an actual isolated detection.
    analysis_rgb = rgb
    y0 = x0 = 0
    if max(rgb.shape[:2]) > 512:
        height, width = rgb.shape[:2]
        scale = min(1., 256./max(height, width))
        small = cv2.resize(rgb, (max(1, int(width*scale)), max(1, int(height*scale))), interpolation=cv2.INTER_AREA)
        small_skin, _ = estimate_skin_and_smooth_weights(small, skin_only)
        # 384 is itself an optimal DFT length. This is a native-pixel crop,
        # so carrier bins remain exact cycles per source pixel (no resampling).
        ch, cw = min(height, 384), min(width, 384)
        scores = cv2.boxFilter(small_skin, -1, (max(1, int(cw*scale)), max(1, int(ch*scale))), normalize=False, borderType=cv2.BORDER_CONSTANT)
        iy, ix = np.unravel_index(scores.argmax(), scores.shape)
        cy, cx = int((iy+.5)*height/small.shape[0]), int((ix+.5)*width/small.shape[1])
        y0, x0 = min(max(0, cy-ch//2), height-ch), min(max(0, cx-cw//2), width-cw)
        analysis_rgb = rgb[y0:y0+ch, x0:x0+cw]
    surface, detail = estimate_skin_and_smooth_weights(analysis_rgb, skin_only)
    skin_mask = surface if skin_only else None
    magnitude, eligible = _spectrum(analysis_rgb, skin_mask)
    analysis = _analysis_report(magnitude, eligible, include_preview)
    if include_preview and analysis['heatmap_preview'].shape[:2] != rgb.shape[:2]:
        analysis['heatmap_preview'] = cv2.resize(analysis['heatmap_preview'], (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    report = dict(analysis, peak_ratio_before=analysis["peak_ratio"],
                  peak_ratio_after=analysis["peak_ratio"], pairs_notched=0,
                  mask_coverage=0., fft_applied=False)

    def bypass(reason):
        report["reason"] = reason
        return rgb, report

    if strength <= 0:
        return bypass("strength_zero")
    if not analysis["eligible"]:
        return bypass(analysis["reason"])
    if analysis["peak_ratio"] < peak_threshold:
        return bypass("below_threshold")
    pairs = _isolated_pairs(magnitude, eligible)
    if not pairs:
        return bypass("no_isolated_pairs")
    if analysis_rgb.shape[:2] != rgb.shape[:2]:
        surface, detail = estimate_skin_and_smooth_weights(rgb, skin_only)
    weight = cv2.multiply(surface, detail)
    report["mask_coverage"] = float(cv2.mean(weight)[0])
    if report["mask_coverage"] < .005:
        return bypass("insufficient_surface")
    if max(rgb.shape[:2]) <= 640:
        result = _repair_fft(rgb, surface, detail, magnitude, pairs, strength)
    else:
        result = _repair_sparse(rgb, analysis_rgb, skin_mask, surface, detail, magnitude, pairs, strength, y0, x0)
    after_rgb = result if analysis_rgb.shape[:2] == rgb.shape[:2] else result[y0:y0+ch, x0:x0+cw]
    after = analyze_periodic_grid(after_rgb, skin_mask=skin_mask, include_preview=False)
    report.update(peak_ratio_after=after["peak_ratio"], pairs_notched=len(pairs),
                  fft_applied=True, reason="ok")
    return result, report
