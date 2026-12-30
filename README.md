# PersonaHD Suite

Portrait and video realism nodes for ComfyUI. Version 1.0.0 brings Face Lock HD,
Body Skin HD, Camera Optics Unifier, video face continuity, and depth/exposure
anti-flicker into one pack with 13 registered nodes.

## Nodes

| Registered node | What it does |
| --- | --- |
| `PersonaFaceCropHD` | Creates a 1024 × 1024 face crop, an occlusion/protection mask, and `PFL_CROP_META` geometry for high-resolution editing. |
| `PersonaFaceCompositeVerifyHD` | Projects an edited face crop into the original image, matches LAB color and grain, preserves protected regions, and optionally checks identity similarity. |
| `PersonaVisionDirectorHD` | Produces lighting measurements, relight controls, and prompt guidance from a face crop. The default `pure_math` backend works locally. |
| `PersonaBodySkinHD` | Reduces excessive specular shine, evens skin tone, and adds conservative ambient/contact shading for a matte, natural finish. |
| `BodySkinAuditHD` | Returns skin eligibility masks and a JSON report to inspect body-skin processing and protection. |
| `CameraOpticsUnifierHD` | Combines FFT periodic mesh removal, exposure harmony, sensor grain, halation, corner softness, and lateral chromatic aberration. Includes the `sony_35mm_candid` preset. |
| `SkinGridAuditHD` | Measures periodic grid artifacts before or after FFT cleanup and returns an audit report. |
| `PersonaVideoFaceLockHD` | Applies an anchor identity to video frames with temporal blending, color matching, and detailed continuity controls. |
| `PersonaVideoColorLockHD` | Matches video color to reference frames with controlled detail restoration. |
| `PersonaVideoBridgeSelectHD` | Selects a bridge frame using identity and geometric continuity with an anchor. |
| `PersonaVideoVerifyAuditHD` | Samples a clip to report identity drift and face continuity. |
| `DepthTemporalSmoothHD` | Smooths temporal depth variation with optional global contrast/range locking. |
| `ClipExposureStabilizeHD` | Stabilizes LAB exposure and chroma around a median clip reference. |

Image nodes use ComfyUI float RGB `IMAGE` tensors in BHWC layout. Face crop and
composite nodes operate on one image at a time. The body mask uses color and
geometry heuristics, so inspect its output on each scene. Masks and crop metadata
help preserve facial regions and other protected pixels.

## Installation

Use ComfyUI 0.3.60 or newer with Python 3.10 or newer. ComfyUI supplies PyTorch.

### ComfyUI Manager

After the release is listed, search for **PersonaHD Suite** in ComfyUI Manager,
install it, and restart ComfyUI. Disable the four standalone predecessor packs
if they are installed, because they expose the same node keys.

### Comfy CLI

After Registry publication, run the following from your ComfyUI environment.

```sh
comfy node install comfyui-personahd-suite
```

### Git clone

Run these commands from ComfyUI's `custom_nodes` folder. Use the Python executable
belonging to the ComfyUI environment for dependency installation.

```sh
git clone https://github.com/hurleyvan24/ComfyUI-PersonaHD-Suite.git
python -m pip install -r ComfyUI-PersonaHD-Suite/requirements.txt
```

Restart ComfyUI. The required dependencies are NumPy, OpenCV, Pillow, and SciPy.
Numba can accelerate some CPU stages when already installed and is optional.

## Face editing and optional identity verification

Connect the original image to `PersonaFaceCropHD`, edit its face crop in your
preferred image pipeline, then connect the original image, edited crop, mask,
and crop metadata to `PersonaFaceCompositeVerifyHD`. Preserve the metadata
from the same original image. Invalid input returns the original image and a
failure report.

Leave `reference_embedding_path` blank to bypass identity verification. A valid
composite then reports `status = "skipped"`, `passed = true`, and
`identity_verified = false`. The boolean indicates that compositing succeeded
and no identity check was requested.

For verification, supply a local `.npy` file containing one finite, nonzero,
one-dimensional face embedding from the same recognition model. Arrays load with
pickle disabled. The largest detected face is compared by cosine similarity
against a fixed threshold of 0.35. A successful match reports `identity_verified`
as true. This is a similarity aid and does not establish a person's identity.
Missing assets return an unavailable verdict, while malformed embeddings return
an invalid-input verdict. A failed check keeps `passed` false.

Install `insightface`, `onnx`, and a compatible `onnxruntime` manually in the
ComfyUI environment when using face inference. These are optional dependencies.
The crop node requires existing `det_10g.onnx` and `2d106det.onnx` under
`ComfyUI/models/insightface/models/buffalo_l/`. Identity verification and video
face detection use `det_10g.onnx` and `w600k_r50.onnx` from that folder.
Video swapping also needs `reswapper_256.onnx` or `inswapper_128.onnx` in
`ComfyUI/models/insightface/`. Optional landmark assets in the face-model folder
include `2d106det.onnx` and `1k3d68.onnx`. Obtain models separately under their
applicable licenses. No weights or embeddings ship with this MIT source pack.

Importing the suite and enumerating node inputs never download or initialize
inference models. Model execution uses existing local files. Outside ComfyUI,
the video backend resolves models under the user's `.insightface` folder.

The optional `gemini_face_crop` director backend sends a cropped face image to
Google when explicitly selected and configured with `GEMINI_API_KEY` or
`GOOGLE_API_KEY` and `PFL_GEMINI_MODEL`. The default `pure_math` backend makes
no cloud request. Keep keys in the environment.

## Depth and exposure anti-flicker workflow

For DepthAnythingV2 conditioning of Wan 2.2 VACE, pass the depth image batch
through `DepthTemporalSmoothHD` before VACE conditioning. Start with
`kernel_radius = 2` and `global_range_lock = true`. This reduces frame-to-frame
depth contrast changes. Temporal smoothing can soften fast motion and scene
cuts, so process separate shots independently and reduce the radius when needed.

After decoding the Wan 2.2 VACE clip, use `ClipExposureStabilizeHD` to reduce
exposure and color pumping. Start with `l_strength = 0.85`, `ab_strength = 0.70`,
and `ref_start_frame = 5`. The reference is the median frame color from that
index onward. Apply it before SeedVR2, or after SeedVR2 if the upscale introduces
additional exposure variation. These nodes accept decoded image batches and
do not require DepthAnythingV2, Wan, VACE, or SeedVR2 imports.

## Public API changes

The public composite node replaces the private identity selector with
`reference_embedding_path`. The video detail input is named
`high_frequency_detail_graft`. Reconnect these inputs when migrating old
workflows. Existing node registration names are preserved.

## Offline tests

Use the ComfyUI Python environment. Tests require Python 3.11 or newer for
standard-library `tomllib`. Run from the repository root with bytecode disabled
so the privacy scan only encounters portable release files.

```sh
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
```

In PowerShell, set `$env:PYTHONDONTWRITEBYTECODE = "1"` before running
`python -m unittest discover -s tests -v`. Tests cover all registrations,
collisions, blocked network/model loading during import, every-file privacy
scanning, Registry metadata, CPU image processing, and optional cosine checks
with injected inference. They require no model weights or network access.

## Publishing

The workflow in `.github/workflows/publish.yml` uses the
[official Registry publish action](https://github.com/Comfy-Org/publish-node-action).
Add a Registry personal access token as the repository secret
`REGISTRY_ACCESS_TOKEN`. A push to `main` changing `pyproject.toml` publishes its
version. Manual dispatch also supports publishing the initial release.

```sh
gh workflow run publish.yml --ref main
```

Increment the project version for subsequent releases. Preparing this folder
does not create a remote repository or publish a Registry version.

## License

MIT. See [LICENSE](LICENSE). External inference models and services retain
their own licenses and terms.
