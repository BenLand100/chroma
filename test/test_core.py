from .unittest_find import unittest
import os
import tempfile
import numpy as np

from chroma.detector import Detector
from chroma.event import Event, Photons
from chroma.geometry import Geometry, Material, Solid, Surface
from chroma.generator.photon import HAS_GEANT4
from chroma.loader import create_geometry_from_obj
from chroma.make import box
from chroma.sample import flashlight
from chroma.sim import Simulation
from chroma.stl import mesh_from_stl
from chroma import gpu


def _lossless_material(name, n=1.0):
    m = Material(name)
    m.set('refractive_index', n)
    m.set('absorption_length', 1e12)
    m.set('scattering_length', 1e12)
    return m


class TestCorePython(unittest.TestCase):
    def test_photons_invariants_and_join(self):
        """Photons must preserve 2D/1D shapes on scalar indexing and avoid shared mutable defaults."""
        p_empty1 = Photons()
        p_empty2 = Photons()
        self.assertIsNot(p_empty1.pos, p_empty2.pos)
        self.assertEqual(len(Photons.join([])), 0)

        pos = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float32)
        d = np.tile([0.0, 0.0, 1.0], (3, 1)).astype(np.float32)
        pol = np.tile([1.0, 0.0, 0.0], (3, 1)).astype(np.float32)
        ph = Photons(pos=pos, dir=d, pol=pol, wavelengths=np.array([400, 450, 500], np.float32))

        single = ph[1]
        self.assertEqual(len(single), 1)
        self.assertEqual(single.pos.shape, (1, 3))
        self.assertEqual(single.wavelengths.shape, (1,))
        self.assertTrue(np.allclose(single.pos[0], [4, 5, 6]))

        last = ph[-1]
        self.assertEqual(len(last), 1)
        self.assertTrue(np.allclose(last.pos[0], [7, 8, 9]))

        joined = Photons.join([ph[0], ph[2]])
        self.assertEqual(len(joined), 2)
        self.assertTrue(np.allclose(joined.wavelengths, [400, 500]))

    def test_photons_index_join_add_and_slice(self):
        """Photons.index must default to -1 and be preserved across join, +, and slicing."""
        n = 5
        pos = np.zeros((n, 3), dtype=np.float32)
        d = np.tile([0.0, 0.0, 1.0], (n, 1)).astype(np.float32)
        pol = np.tile([1.0, 0.0, 0.0], (n, 1)).astype(np.float32)
        wl = np.full(n, 450.0, dtype=np.float32)

        p_default = Photons(pos, d, pol, wl)
        np.testing.assert_array_equal(p_default.index, np.full(n, -1, dtype=np.int32))

        p_a = Photons(pos[:2], d[:2], pol[:2], wl[:2], index=[10, 20])
        p_b = Photons(pos[2:], d[2:], pol[2:], wl[2:], index=[30, 40, 50])
        p_sum = p_a + p_b
        np.testing.assert_array_equal(p_sum.index, [10, 20, 30, 40, 50])

        p_join = Photons.join([p_a, p_b])
        np.testing.assert_array_equal(p_join.index, [10, 20, 30, 40, 50])

        p_slice = p_sum[1:4]
        np.testing.assert_array_equal(p_slice.index, [20, 30, 40])
        self.assertEqual(int(p_sum[2].index[0]), 30)

    def test_sample_flashlight_directions(self):
        """sample.flashlight must handle +z, -z, and oblique directions without NaNs."""
        for direction in [(0, 0, 1), (0, 0, -1), (0, 0, 5), (1, 2, -3)]:
            pts = flashlight(phi=np.pi / 6, direction=direction, size=500)
            self.assertFalse(np.isnan(pts).any())
            norms = np.linalg.norm(pts, axis=1)
            self.assertTrue(np.allclose(norms, 1.0, atol=1e-6))
            d_unit = np.asarray(direction, dtype=float)
            d_unit /= np.linalg.norm(d_unit)
            cos_angles = pts @ d_unit
            self.assertTrue(np.all(cos_angles >= np.cos(np.pi / 6) - 1e-6))

    def test_stl_loading_ascii_binary_bz2(self):
        """mesh_from_stl must load ASCII STL, binary STL, and bz2-compressed STL files."""
        models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'chroma', 'models')
        m_bin = mesh_from_stl(os.path.join(models_dir, 'companioncube.stl'))
        self.assertGreater(len(m_bin.triangles), 1000)

        m_bz2 = mesh_from_stl(os.path.join(models_dir, 'lionsolid.stl.bz2'))
        self.assertGreater(len(m_bz2.triangles), 1000)

        ascii_stl = (
            "solid tri\n"
            "  facet normal 0 0 1\n"
            "    outer loop\n"
            "      vertex 0 0 0\n"
            "      vertex 1 0 0\n"
            "      vertex 0 1 0\n"
            "    endloop\n"
            "  endfacet\n"
            "endsolid tri\n"
        )
        with tempfile.NamedTemporaryFile('w', suffix='.stl', delete=False) as tf:
            tf.write(ascii_stl)
            tmp_path = tf.name
        try:
            m_ascii = mesh_from_stl(tmp_path)
            self.assertEqual(len(m_ascii.vertices), 3)
            self.assertEqual(len(m_ascii.triangles), 1)
        finally:
            os.unlink(tmp_path)

    def test_simulation_batching_tracking_and_edge_cases(self):
        """Verify empty iterables, 0-photon events, non-mutation of evidx, hit dict consistency, and photon_tracking."""
        vac = _lossless_material('vac', 1.0)
        det_surf = Surface('det')
        det_surf.set('detect', 1.0)

        det = Detector(vac)
        det.add_pmt(Solid(box(100, 100, 10), vac, vac, surface=det_surf), displacement=(-100, 0, 105))
        det.add_pmt(Solid(box(100, 100, 10), vac, vac, surface=det_surf), displacement=(100, 0, 105))
        geo = create_geometry_from_obj(det, update_bvh_cache=False)

        if not HAS_GEANT4:
            with self.assertRaises(RuntimeError):
                Simulation(geo, geant4_processes=1)

        with Simulation(geo, seed=59, photon_tracking=True) as sim:
            # Empty iterable should yield nothing cleanly (no PEP 479 RuntimeError)
            self.assertEqual(list(sim.simulate([])), [])

            # 0-photon event should not crash
            ev0 = next(sim.simulate([Photons()], keep_photons_end=True, keep_hits=True, keep_flat_hits=True))
            self.assertEqual(len(ev0.photons_end), 0)
            self.assertEqual(ev0.hits, {})
            self.assertEqual(len(ev0.flat_hits), 0)

            # Multi-event batch with pre-populated Event objects and distinct evidx preservation
            ph_a = Photons(
                pos=np.array([[-100, 0, 0], [100, 0, 0]], dtype=np.float32),
                dir=np.tile([0.0, 0.0, 1.0], (2, 1)).astype(np.float32),
                pol=np.tile([1.0, 0.0, 0.0], (2, 1)).astype(np.float32),
                wavelengths=np.full(2, 450.0, np.float32),
                evidx=np.array([99, 99], dtype=np.uint32),
            )
            ph_b = Photons(
                pos=np.array([[100, 0, 0]], dtype=np.float32),
                dir=np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
                pol=np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
                wavelengths=np.array([450.0], np.float32),
                evidx=np.array([77], dtype=np.uint32),
            )
            events_in = [Event(id=0, photons_beg=ph_a), Event(id=1, photons_beg=ph_b)]
            events_out = list(sim.simulate(events_in, keep_photons_beg=True, keep_hits=True, keep_flat_hits=True, max_steps=5))

            # Caller's evidx must not have been mutated
            self.assertTrue(np.array_equal(ph_a.evidx, [99, 99]))
            self.assertTrue(np.array_equal(ph_b.evidx, [77]))

            # Hit dict and flat_hits consistency
            self.assertEqual(len(events_out), 2)
            self.assertEqual(set(events_out[0].hits.keys()), {0, 1})
            self.assertEqual(len(events_out[0].flat_hits), 2)
            self.assertEqual(set(events_out[1].hits.keys()), {1})
            self.assertEqual(len(events_out[1].flat_hits), 1)

            # Photon tracks recorded for each photon
            self.assertEqual(len(events_out[0].photon_tracks), 2)
            self.assertGreaterEqual(len(events_out[0].photon_tracks[0]), 2)
            self.assertEqual(len(events_out[1].photon_tracks), 1)

    def test_gpu_geometry_linspace_and_kernel_pdf(self):
        """GPUGeometry must accept np.linspace wavelength grids and GPUKernelPDF must produce finite PDFs."""
        vac = _lossless_material('vac', 1.0)
        det_surf = Surface('det')
        det_surf.set('detect', 1.0)

        det = Detector(vac)
        det.add_pmt(Solid(box(200, 200, 10), vac, vac, surface=det_surf), displacement=(0, 0, 105))
        det.set_time_dist_gaussian(1.0, -5.0, 5.0)
        det.set_charge_dist_gaussian(1.0, 0.1, 0.5, 1.5)
        geo = create_geometry_from_obj(det, update_bvh_cache=False)

        ctx = gpu.create_cuda_context()
        try:
            # Non-integer float linspace grid must be accepted by GPUGeometry
            wvl_grid = np.linspace(200.0, 800.0, 100, dtype=np.float32)
            gpu_geo = gpu.GPUGeometry(geo, wavelengths=wvl_grid)
            self.assertIsNotNone(gpu_geo.gpudata)
        finally:
            ctx.pop()

        # Verify GPUKernelPDF end-to-end via Simulation.setup_kernel / eval_kernel
        with Simulation(geo, seed=61) as sim:
            ph = Photons(
                pos=np.tile([0.0, 0.0, 0.0], (5, 1)).astype(np.float32),
                dir=np.tile([0.0, 0.0, 1.0], (5, 1)).astype(np.float32),
                pol=np.tile([1.0, 0.0, 0.0], (5, 1)).astype(np.float32),
                t=np.full(5, 50.0, np.float32),
                wavelengths=np.full(5, 450.0, np.float32),
            )
            data_ev = next(sim.simulate([ph], run_daq=True, max_steps=5))
            sim.setup_kernel(data_ev.channels, [Event(photons_beg=ph)], trange=(0.0, 100.0), qrange=(0.0, 20.0), nreps=20, ndaq=5)
            hitcount, pdf_val, pdf_unc = sim.eval_kernel(data_ev.channels, [Event(photons_beg=ph)], trange=(0.0, 100.0), qrange=(0.0, 20.0), nreps=20, ndaq=5)
            self.assertGreater(int(hitcount[0]), 0)
            self.assertTrue(np.isfinite(pdf_val[0]))
            self.assertGreater(float(pdf_val[0]), 0.0)
