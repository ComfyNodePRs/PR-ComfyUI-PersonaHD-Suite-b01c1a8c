"""Offline release checks. Run with ComfyUI's Python and bytecode disabled."""
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    'PersonaFaceCropHD', 'PersonaFaceCompositeVerifyHD', 'PersonaVisionDirectorHD',
    'PersonaBodySkinHD', 'BodySkinAuditHD', 'CameraOpticsUnifierHD', 'SkinGridAuditHD',
    'PersonaVideoFaceLockHD', 'PersonaVideoColorLockHD', 'PersonaVideoBridgeSelectHD',
    'PersonaVideoVerifyAuditHD', 'DepthTemporalSmoothHD', 'ClipExposureStabilizeHD',
}


def load_suite():
    name = 'public_personahd_suite'
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / '__init__.py',
                                                submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


class PublicSuiteTests(unittest.TestCase):
    def suite(self):
        self.assertTrue((ROOT / '__init__.py').is_file(), 'Release package is missing')
        return load_suite()

    def test_01_registration_and_zero_collisions(self):
        suite = self.suite()
        self.assertEqual(set(suite.NODE_CLASS_MAPPINGS), EXPECTED)
        self.assertEqual(set(suite.NODE_DISPLAY_NAME_MAPPINGS), EXPECTED)
        self.assertEqual(suite.__all__, ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS'])
        from importlib import import_module
        keys = []
        for package in ('persona_face_lock', 'persona_body_skin', 'camera_optics_unifier',
                        'persona_video_facelock'):
            module = import_module(f'{suite.__name__}.{package}')
            keys.extend(module.NODE_CLASS_MAPPINGS)
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(len(keys), 13)
        for cls in suite.NODE_CLASS_MAPPINGS.values():
            self.assertIsInstance(cls.INPUT_TYPES(), dict)
            self.assertTrue(callable(getattr(cls, cls.FUNCTION)))

    def test_02_import_is_offline_and_does_not_load_models(self):
        self.suite()
        script = r'''
import importlib.abc, importlib.util, pathlib, socket, sys, urllib.request
from unittest.mock import patch
import torch, cv2
class RejectModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('insightface', 'onnx', 'onnxruntime', 'transformers', 'diffusers'):
            raise AssertionError('Model runtime imported during registration')
sys.meta_path.insert(0, RejectModels())
root = pathlib.Path(sys.argv[1])
spec = importlib.util.spec_from_file_location('release_probe', root / '__init__.py',
                                            submodule_search_locations=[str(root)])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
with patch.object(socket.socket, 'connect', side_effect=AssertionError('Network access')), \
     patch.object(urllib.request, 'urlopen', side_effect=AssertionError('Download attempted')), \
     patch.object(torch, 'load', side_effect=AssertionError('Model load attempted')), \
     patch.object(torch.jit, 'load', side_effect=AssertionError('Model load attempted')), \
     patch.object(cv2.dnn, 'readNetFromONNX', side_effect=AssertionError('Model load attempted')):
    spec.loader.exec_module(module)
    for cls in module.NODE_CLASS_MAPPINGS.values():
        cls.INPUT_TYPES()
assert len(module.NODE_CLASS_MAPPINGS) == 13
'''
        result = subprocess.run([sys.executable, '-B', '-c', script, str(ROOT)],
                                cwd=ROOT, text=True, capture_output=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_03_strict_privacy_and_secret_scan_every_file(self):
        # Assemble forbidden markers so this test scans its own source too.
        markers = ['d:' + chr(92) + 'persona', 'd:' + '/persona',
                   'f:' + chr(92) + 'comfyui', 'f:' + '/comfyui',
                   'c:' + chr(92) + 'users', 'c:' + '/users',
                   *('friend' + str(i) for i in (2, 3, 4)),
                   'oh' + 'wx', 'f3' + 'nx', 'f4' + 'nx',
                   'pat' + '-', 'gho' + '_', 'hf' + '_', 'bru' + 'nette']
        private_word = re.compile(rb'\b' + b're' + b'mi' + rb'\b', re.I)
        username = ('hur' + 'le').encode()
        for path in ROOT.rglob('*'):
            if not path.is_file():
                continue
            data = path.read_bytes().lower()
            with self.subTest(file=str(path.relative_to(ROOT))):
                for marker in markers:
                    self.assertNotIn(marker.encode(), data)
                self.assertIsNone(private_word.search(data))
                # The public account is confined to release metadata and README URLs.
                if path.relative_to(ROOT).as_posix() in ('pyproject.toml', 'LICENSE', 'README.md'):
                    public_account = username + b'yvan24'
                    if path.name == 'README.md':
                        data = re.sub(rb'https://[^\s)]+', b'', data)
                    else:
                        data = data.replace(public_account, b'')
                self.assertNotIn(username, data)

    def test_04_registry_metadata_and_workflow(self):
        import tomllib
        self.assertTrue((ROOT / 'pyproject.toml').is_file(), 'Registry metadata missing')
        config = tomllib.loads((ROOT / 'pyproject.toml').read_text('utf-8'))
        project = config['project']
        self.assertEqual(project['name'], 'comfyui-personahd-suite')
        self.assertEqual(project['version'], '1.0.0')
        self.assertEqual(project['requires-python'], '>=3.10')
        self.assertEqual(config['tool']['comfy']['PublisherId'], ('hur' + 'leyvan24'))
        deps = ['numpy>=1.24.0', 'opencv-python>=4.8.0', 'Pillow>=10.0.0', 'scipy>=1.10.0']
        self.assertEqual(project['dependencies'], deps)
        self.assertFalse(any('torch' in dep.lower() for dep in project['dependencies']))
        self.assertEqual((ROOT / 'requirements.txt').read_text().splitlines(), deps)
        workflow = (ROOT / '.github/workflows/publish.yml').read_text()
        for text in ('workflow_dispatch:', 'main', 'pyproject.toml', 'actions/checkout@v4',
                     'Comfy-Org/publish-node-action@main',
                     'personal_access_token: ${{ secrets.REGISTRY_ACCESS_TOKEN }}'):
            self.assertIn(text, workflow)

    def test_05_depth_temporal_smooth_cpu_reduces_flicker(self):
        import torch
        cls = self.suite().NODE_CLASS_MAPPINGS['DepthTemporalSmoothHD']
        frames = torch.tensor([.25, .75, .25, .75, .25]).view(5, 1, 1, 1).expand(5, 32, 32, 3).clone()
        before = frames.clone()
        output, = cls().execute(frames, kernel_radius=2, global_range_lock=False)
        self.assertEqual(output.shape, frames.shape)
        self.assertEqual(output.device.type, 'cpu')
        self.assertTrue(torch.isfinite(output).all())
        self.assertLess(float(output.mean((1, 2, 3)).std()), float(frames.mean((1, 2, 3)).std()))
        self.assertTrue(torch.equal(frames, before))

    def test_06_clip_exposure_stabilize_cpu_reduces_flicker(self):
        import torch
        cls = self.suite().NODE_CLASS_MAPPINGS['ClipExposureStabilizeHD']
        frames = torch.tensor([.3, .6, .4, .7, .5]).view(5, 1, 1, 1).expand(5, 32, 32, 3).clone()
        before = frames.clone()
        output, = cls().execute(frames, l_strength=1., ab_strength=1., ref_start_frame=0)
        self.assertEqual(output.shape, frames.shape)
        self.assertTrue(torch.isfinite(output).all())
        self.assertLess(float(output.mean((1, 2, 3)).std()), .02)
        self.assertTrue(torch.equal(frames, before))

    def test_07_body_skin_cpu(self):
        import torch
        cls = self.suite().NODE_CLASS_MAPPINGS['PersonaBodySkinHD']
        image = torch.tensor([.64, .44, .34]).view(1, 1, 1, 3).expand(1, 96, 96, 3).clone()
        before = image.clone()
        output, mask, report = cls().apply(image)
        self.assertEqual(output.shape, image.shape)
        self.assertEqual(tuple(mask.shape), (1, 96, 96))
        self.assertTrue(torch.isfinite(output).all())
        self.assertNotEqual(json.loads(report)['status'], 'error', report)
        self.assertTrue(torch.equal(image, before))

    def test_08_camera_optics_cpu(self):
        import torch
        cls = self.suite().NODE_CLASS_MAPPINGS['CameraOpticsUnifierHD']
        image = torch.rand((1, 96, 96, 3), generator=torch.Generator().manual_seed(7))
        before = image.clone()
        output, report = cls().execute(image, preset='sony_35mm_candid')
        self.assertEqual(output.shape, image.shape)
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(json.loads(report)['ok'], report)
        self.assertTrue(torch.equal(image, before))

    def test_09_face_composite_cpu_without_reference(self):
        import numpy as np
        import torch
        suite = self.suite()
        from importlib import import_module
        geometry = import_module(suite.__name__ + '.persona_face_lock.face_geometry')
        rgb = np.full((96, 96, 3), .5, dtype=np.float32)
        face = {'bbox_xyxy': (28, 28, 68, 68), 'landmarks_106': np.full((106, 2), 48.)}
        meta = geometry.compute_crop_meta(rgb, face)
        crop = geometry.warp_crop(rgb, meta)
        original = torch.from_numpy(rgb[None].copy())
        edited = torch.from_numpy(crop[None].copy())
        output, report, passed = suite.NODE_CLASS_MAPPINGS['PersonaFaceCompositeVerifyHD']().composite_verify(
            original, edited, torch.ones((1, 1024, 1024)), meta)
        verdict = json.loads(report)
        self.assertTrue(passed, report)
        self.assertEqual(verdict['status'], 'skipped')
        self.assertFalse(verdict['identity_verified'])
        self.assertEqual(output.shape, original.shape)
        self.assertTrue(torch.isfinite(output).all())

    def test_10_optional_cosine_verification(self):
        import numpy as np
        from importlib import import_module
        suite = self.suite()
        comp = import_module(suite.__name__ + '.persona_face_lock.compositing')
        core = import_module(suite.__name__ + '.persona_video_facelock.video_facelock_core')
        observation = core.FaceObservation(np.array([0, 0, 4, 4]), np.zeros((5, 2)),
                                           np.array([1., 0., 0.]), .99)
        # Inject only inference. Exercise real file loading, normalization and decisions.
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as folder:
            ref = Path(folder) / 'embedding.npy'
            np.save(ref, np.array([1., 0., 0.]))
            with patch.object(core.InsightFaceOnnxBackend, 'detect', return_value=[observation]):
                result = comp.verify_composite(np.full((8, 8, 3), .5, np.float32), str(ref))
                self.assertTrue(result['passed'], result)
                self.assertTrue(result['identity_verified'])
                self.assertAlmostEqual(result['metrics']['cosine'], 1.)
                np.save(ref, np.array([-1., 0., 0.]))
                self.assertFalse(comp.verify_composite(np.full((8, 8, 3), .5, np.float32), str(ref))['passed'])
                np.save(ref, np.zeros(3))
                self.assertEqual(comp.verify_composite(np.full((8, 8, 3), .5, np.float32), str(ref))['status'], 'invalid_input')
        self.assertEqual(comp.verify_composite(np.full((8, 8, 3), .5, np.float32), 'missing.npy')['status'], 'unavailable')

    def test_11_antiflicker_single_frame_and_invalid_input(self):
        import torch
        nodes = self.suite().NODE_CLASS_MAPPINGS
        image = torch.full((1, 16, 16, 3), .5)
        for key in ('DepthTemporalSmoothHD', 'ClipExposureStabilizeHD'):
            node = nodes[key]()
            output, = node.execute(image)
            self.assertTrue(torch.equal(output, image))
            with self.assertRaises((ValueError, TypeError)):
                node.execute(torch.full_like(image, float('nan')))


if __name__ == '__main__':
    unittest.main()
