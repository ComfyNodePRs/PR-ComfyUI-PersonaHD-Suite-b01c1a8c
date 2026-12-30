"""Conservative colored bounce and supported silhouette contact shading on CPU."""
import cv2
import numpy as np

from .skin_masking import _image, _mask, _strength, _copy_result, _njit, _prange


from .specular_evenness import _adjust_pixel, _apply_lab_fields, _lab


if _njit is not None:
    @_njit(nogil=True, cache=False, parallel=True)
    def _render_ambient(rgb, mask, face, bounce, ao, output, use_bounce, use_ao):
        for y in _prange(mask.shape[0]):
            for x in range(mask.shape[1]):
                weight = mask[y, x]*(1-face[y, x])
                dl = ao[y, x]*(1-face[y, x]) if use_ao else 0.
                da = bounce[y, x, 0]*weight if use_bounce else 0.
                db = bounce[y, x, 1]*weight if use_bounce else 0.
                if dl == 0 and da == 0 and db == 0:
                    continue
                output[y, x, 0], output[y, x, 1], output[y, x, 2] = _adjust_pixel(
                    rgb[y, x, 0], rgb[y, x, 1], rgb[y, x, 2], dl, da, db)
else:
    _render_ambient = None


def apply_ambient_contact(image, skin_mask, face_mask, *, ambient_bounce_strength=0.15, contact_shadow_depth=0.10):
    """Return (new_rgb_image, warning_codes), preserving faces and distant material.

    Ambient is accepted only from a sufficiently populated, consistently colored
    exterior ring. Contact requires a locally darker exterior next to the body;
    an unsupported silhouette emits W_NO_CONTACT. Both effects decay inward;
    contact also reaches a narrow receiving rim below supported skin boundaries.
    contact is multiplicative attenuation only, so it cannot produce bright halos.
    Face protection is excluded from both sampling and all output support.
    """
    rgb = _image(image)
    mask = _mask(skin_mask, rgb.shape[:2])
    face = _mask(face_mask, rgb.shape[:2])
    ambient = _strength(ambient_bounce_strength, 'ambient_bounce_strength')
    contact = _strength(contact_shadow_depth, 'contact_shadow_depth')
    output = image.copy()
    if ambient == 0 and contact == 0:
        return output, ()
    h, w = mask.shape
    size = (max(1, (w + 3) // 4), max(1, (h + 3) // 4))
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    weight = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
    face_small = cv2.resize(face, size, interpolation=cv2.INTER_AREA)
    body = weight > .25
    # Face holes do not create a new silhouette or serve as background samples.
    silhouette = body | (face_small > .01)
    outside = (~silhouette).astype(np.uint8)
    ring = (cv2.dilate(silhouette.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (outside > 0)
    distance = cv2.distanceTransform(silhouette.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    edge = np.exp(-np.maximum(distance - 1, 0) / 3).astype(np.float32)
    warnings = []
    bounce_field = None
    ao_field = None
    luma = _lab(small)[..., 0]/100
    if ambient:
        samples = small[ring]
        accepted = len(samples) >= 16 and np.any(body)
        if accepted:
            # Normalize intensity so a shadowed backdrop is still one color.
            chroma = samples / np.maximum(samples.sum(axis=1, keepdims=True), .03)
            color = np.mean(chroma, axis=0)
            accepted = (np.max(color) - np.min(color) > .08
                        and np.max(np.std(chroma, axis=0)) < .055
                        and np.mean(np.max(samples, axis=1) - np.min(samples, axis=1) > .06) >= .8)
        if accepted:
            reference = float(np.percentile(luma[body], 80))
            shadow = np.clip((reference - luma) / max(.25*reference, .04), 0, 1)
            target_chroma = _lab(color.astype(np.float32)[None, None, :])[0, 0, 1:]
            direction = target_chroma/max(float(np.linalg.norm(target_chroma)), 1e-6)
            # Reach a visible ~1.5-2 Lab units at the default, while smoothly
            # saturating below the established two-unit maximum.
            bounce_gain = 1.75 * (-np.expm1(-ambient/.04))
            bounce_field = direction[None, None, :]*(bounce_gain*shadow*edge)[..., None]
        else:
            warnings.append('W_NO_AMBIENT')
    if contact:
        # Estimate exterior tone separately: no dark face or body pixels leak
        # into contact evidence. Normalized convolution extends that evidence
        # inwards without inventing an exterior for full-frame skin masks.
        exterior_weight = cv2.GaussianBlur(outside.astype(np.float32), (0, 0), 3)
        exterior_luma = cv2.GaussianBlur(luma * outside, (0, 0), 3) / np.maximum(exterior_weight, 1e-6)
        support = (exterior_weight > .015) & (exterior_luma < luma - .08)
        evidence = support & body & (distance <= 2)
        if np.count_nonzero(evidence) >= 3:
            # Extend the edge's evidence, rather than switching AO off abruptly
            # where the normalized exterior estimator runs out of support.
            seeds = (~evidence).astype(np.uint8)
            to_support = cv2.distanceTransform(seeds, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            support_weight = np.exp(-np.maximum(to_support - distance, 0) / 3)
            # ~1.5 L* at the default; preserve small-image boundary detail
            # while smoothly approaching the established 2.5 L* ceiling.
            contact_gain = np.float32(.025 * (-np.expm1(-contact/.11)))
            ao_field = contact_gain * edge * support_weight * silhouette
        else:
            warnings.append('W_NO_CONTACT')
    if bounce_field is None and ao_field is None:
        return output, tuple(warnings)
    bounce = (np.zeros((1, 1, 3), np.float32) if bounce_field is None else
              cv2.resize(bounce_field, (w, h), interpolation=cv2.INTER_LINEAR))
    ao = np.zeros((h, w), np.float32)
    if ao_field is not None:
        lifted = cv2.resize(ao_field, (w, h), interpolation=cv2.INTER_LINEAR)
        coverage = cv2.resize(silhouette.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        ao = np.minimum(.025, lifted/np.maximum(coverage, 1e-6))*mask
        # Only extend downwards from the actual full-resolution mask. This
        # prevents interpolation from shading arbitrary side/background pixels.
        occupied = ((mask > 0) | (face > 0)).astype(np.uint8)
        body_full = (mask > 0).astype(np.uint8)
        rim_width = max(4, round(.015*min(h, w)))
        vertical_kernel = np.ones((rim_width+1, 1), np.uint8)
        below = cv2.dilate(body_full, vertical_kernel,
                           anchor=(0, rim_width), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        rim = (below > 0) & (occupied == 0)
        full_luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        above_luma = cv2.dilate(full_luma*body_full, vertical_kernel, anchor=(0, rim_width),
                                borderType=cv2.BORDER_CONSTANT, borderValue=0)
        rim &= full_luma < above_luma-.08
        rim_distance = cv2.distanceTransform(1-body_full, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        rim_falloff = np.maximum(1-rim_distance/(rim_width+1), 0)**2
        evidence_weight = cv2.resize(np.exp(-to_support/2).astype(np.float32), (w, h),
                                     interpolation=cv2.INTER_LINEAR)
        ao += contact_gain * .65 * rim_falloff * evidence_weight * rim
    if _render_ambient is not None:
        _render_ambient(rgb, mask, face, bounce, ao, output,
                        bounce_field is not None, ao_field is not None)
        return output, tuple(warnings)
    effective = mask*(1-face)
    _apply_lab_fields(rgb, np.ones_like(mask), ao*(1-face), bounce*effective[..., None], output)
    return output, tuple(warnings)
