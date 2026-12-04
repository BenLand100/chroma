from types import SimpleNamespace
from .unittest_find import unittest
import numpy as np
import pycuda.driver as cuda
from pycuda import gpuarray as ga

from chroma import event, gpu
from chroma.detector import Detector
from chroma.geometry import Solid, Material, Surface
from chroma.loader import create_geometry_from_obj
from chroma.make import box
from chroma.sim import Simulation
from chroma.gpu import sources


def _make_material(name, n=1.0, abs_len=1e30, scat_len=1e30):
    m = Material(name)
    m.set('refractive_index', n)
    m.set('absorption_length', abs_len)
    m.set('scattering_length', scat_len)
    return m


def _make_surface(name, **props):
    s = Surface(name)
    for k, v in props.items():
        s.set(k, v)
    return s


def _make_detector_box():
    """Simple box detector with two opposing detecting faces and reflective walls."""
    vac = _make_material('vac', n=1.0)
    det_surf = _make_surface('det', detect=0.7, reflect_specular=0.3)
    wall_surf = _make_surface('wall', reflect_specular=0.9, absorb=0.1)

    det = Detector(vac)
    det.add_pmt(Solid(box(200.0, 200.0, 10.0), vac, vac, surface=det_surf),
                displacement=(0.0, 0.0, 100.0))
    det.add_pmt(Solid(box(200.0, 200.0, 10.0), vac, vac, surface=det_surf),
                displacement=(0.0, 0.0, -100.0))
    det.add_solid(Solid(box(10.0, 200.0, 200.0), vac, vac, surface=wall_surf),
                  displacement=(100.0, 0.0, 0.0))
    det.add_solid(Solid(box(10.0, 200.0, 200.0), vac, vac, surface=wall_surf),
                  displacement=(-100.0, 0.0, 0.0))
    return create_geometry_from_obj(det, update_bvh_cache=False)


class _ExternalCUDAArray(object):
    """Minimal object exposing ONLY ``__cuda_array_interface__`` (like CuPy/PyTorch)."""
    def __init__(self, host_array, strides=None, read_only=False):
        arr = np.ascontiguousarray(host_array)
        self._alloc = cuda.mem_alloc(arr.nbytes) if arr.nbytes > 0 else None
        if arr.nbytes > 0:
            cuda.memcpy_htod(self._alloc, arr)
        self.shape = arr.shape
        self.dtype = arr.dtype
        self._ptr = int(self._alloc) if self._alloc is not None else 0
        self.__cuda_array_interface__ = {
            'shape': arr.shape,
            'typestr': arr.dtype.str,
            'data': (self._ptr, read_only),
            'strides': strides,
            'version': 3,
        }


def _assert_photons_equal(tc, a, b, sort_by_index=False):
    tc.assertEqual(len(a), len(b))
    if len(a) == 0:
        return
    if sort_by_index:
        a = a[np.argsort(a.index, kind='mergesort')]
        b = b[np.argsort(b.index, kind='mergesort')]
    np.testing.assert_array_equal(a.pos, b.pos)
    np.testing.assert_array_equal(a.dir, b.dir)
    np.testing.assert_array_equal(a.pol, b.pol)
    np.testing.assert_array_equal(a.wavelengths, b.wavelengths)
    np.testing.assert_array_equal(a.t, b.t)
    np.testing.assert_array_equal(a.last_hit_triangles, b.last_hit_triangles)
    np.testing.assert_array_equal(a.flags, b.flags)
    np.testing.assert_array_equal(a.weights, b.weights)
    np.testing.assert_array_equal(a.evidx, b.evidx)
    if a.channel is not None or b.channel is not None:
        np.testing.assert_array_equal(a.channel, b.channel)
    if a.index is not None or b.index is not None:
        np.testing.assert_array_equal(a.index, b.index)


class TestGPUSourcesAndPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = _make_detector_box()

    def test_isotropic_bomb_and_multi_centre_bombs(self):
        with Simulation(self.detector, seed=101) as sim:
            n = 50000
            center = np.array([10.0, -20.0, 5.0], dtype=np.float32)
            voxel = 12.0
            gp = sources.isotropic_bomb(
                n, pos=center, voxel_size=voxel,
                wavelength=(350.0, 550.0), t0=2.5, seed=42, offset=100)
            self.assertEqual(len(gp), n)
            ph = gp.get()

            # Positions inside voxel cube
            delta = ph.pos - center
            self.assertLessEqual(np.abs(delta).max(), 0.5 * voxel + 1e-4)
            self.assertAlmostEqual(float(np.mean(delta[:, 0])), 0.0, delta=0.2)
            self.assertAlmostEqual(float(np.std(delta[:, 0])), voxel / np.sqrt(12.0), delta=0.15)

            # Unit directions and isotropic distribution
            dir_norm = np.linalg.norm(ph.dir, axis=1)
            np.testing.assert_allclose(dir_norm, 1.0, atol=1e-5)
            self.assertAlmostEqual(float(np.mean(ph.dir[:, 2])), 0.0, delta=0.02)
            self.assertAlmostEqual(float(np.var(ph.dir[:, 2])), 1.0 / 3.0, delta=0.02)

            # Unit polarizations strictly perpendicular to direction
            pol_norm = np.linalg.norm(ph.pol, axis=1)
            np.testing.assert_allclose(pol_norm, 1.0, atol=1e-5)
            dots = np.sum(ph.dir * ph.pol, axis=1)
            self.assertLess(float(np.abs(dots).max()), 1e-5)

            # Wavelengths, times, metadata
            self.assertGreaterEqual(float(ph.wavelengths.min()), 350.0)
            self.assertLessEqual(float(ph.wavelengths.max()), 550.0)
            self.assertAlmostEqual(float(ph.wavelengths.mean()), 450.0, delta=2.0)
            np.testing.assert_array_equal(ph.t, np.full(n, 2.5, dtype=np.float32))
            np.testing.assert_array_equal(ph.last_hit_triangles, np.full(n, -1, dtype=np.int32))
            np.testing.assert_array_equal(ph.flags, np.zeros(n, dtype=np.uint32))
            np.testing.assert_array_equal(ph.weights, np.ones(n, dtype=np.float32))

            # Bit-exact determinism for same seed+offset, different for different offset
            gp_same = sources.isotropic_bomb(
                n, pos=center, voxel_size=voxel,
                wavelength=(350.0, 550.0), t0=2.5, seed=42, offset=100)
            _assert_photons_equal(self, ph, gp_same.get())

            gp_diff = sources.isotropic_bomb(
                n, pos=center, voxel_size=voxel,
                wavelength=(350.0, 550.0), t0=2.5, seed=42, offset=101)
            self.assertFalse(np.array_equal(ph.dir, gp_diff.get().dir))

            # Multi-centre photon_bombs + zero-copy slicing
            centres = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [-5.0, 7.0, 2.0]], dtype=np.float32)
            multi = sources.photon_bombs(1000, centres, voxel_size=0.0, wavelength=400.0, seed=7)
            self.assertEqual(len(multi), 3000)
            for k in range(3):
                sl = multi[k * 1000:(k + 1) * 1000]
                self.assertEqual(len(sl), 1000)
                np.testing.assert_allclose(sl.get().pos, np.tile(centres[k], (1000, 1)), atol=1e-6)

            # Zero photons edge case
            empty = sources.isotropic_bomb(0, pos=(0, 0, 0), seed=1)
            self.assertEqual(len(empty), 0)

    def test_collimated_beam_and_point_cone(self):
        with Simulation(self.detector, seed=102) as sim:
            n = 40000
            # Annular collimated beam along an oblique direction with fixed polarization
            origin = np.array([1.0, 2.0, -3.0], dtype=np.float32)
            direction = np.array([1.0, 2.0, 2.0], dtype=np.float32)
            dir_unit = direction / np.linalg.norm(direction)
            r_in, r_out = 5.0, 15.0

            beam = sources.collimated_beam(
                n, origin=origin, direction=direction,
                radius=r_out, inner_radius=r_in,
                wavelength=450.0, polarization=(1.0, 0.0, 0.0),
                t0=1.25, seed=11)
            ph = beam.get()

            rel = ph.pos - origin
            # Positions lie strictly in plane perpendicular to direction
            self.assertLess(float(np.abs(rel @ dir_unit).max()), 1e-4)
            r = np.linalg.norm(rel, axis=1)
            self.assertGreaterEqual(float(r.min()), r_in - 1e-4)
            self.assertLessEqual(float(r.max()), r_out + 1e-4)
            # Uniform area distribution: E[r^2] = (r_in^2 + r_out^2) / 2
            self.assertAlmostEqual(float(np.mean(r**2)), 0.5 * (r_in**2 + r_out**2), delta=2.0)

            np.testing.assert_allclose(ph.dir, np.tile(dir_unit, (n, 1)), atol=1e-6)
            dots = np.sum(ph.dir * ph.pol, axis=1)
            self.assertLess(float(np.abs(dots).max()), 1e-5)
            np.testing.assert_allclose(np.linalg.norm(ph.pol, axis=1), 1.0, atol=1e-5)
            np.testing.assert_array_equal(ph.wavelengths, np.full(n, 450.0, dtype=np.float32))
            np.testing.assert_array_equal(ph.t, np.full(n, 1.25, dtype=np.float32))

            # Point cone along oblique axis
            axis = np.array([0.0, 3.0, 4.0], dtype=np.float32)
            axis_unit = axis / np.linalg.norm(axis)
            half_angle = np.deg2rad(30.0)
            cone = sources.point_cone(
                n, origin=origin, axis=axis, half_angle=half_angle,
                wavelength=(400.0, 500.0), polarization=None, seed=19)
            ph_cone = cone.get()

            np.testing.assert_allclose(ph_cone.pos, np.tile(origin, (n, 1)), atol=1e-6)
            cos_th = ph_cone.dir @ axis_unit
            self.assertGreaterEqual(float(cos_th.min()), np.cos(half_angle) - 1e-5)
            self.assertLessEqual(float(cos_th.max()), 1.0 + 1e-5)
            self.assertAlmostEqual(float(np.mean(cos_th)), 0.5 * (1.0 + np.cos(half_angle)), delta=0.005)
            self.assertLess(float(np.abs(np.sum(ph_cone.dir * ph_cone.pol, axis=1)).max()), 1e-5)
            np.testing.assert_allclose(np.linalg.norm(ph_cone.pol, axis=1), 1.0, atol=1e-5)

    def test_cuda_array_interface_zero_copy_and_simulation(self):
        with Simulation(self.detector, seed=202) as sim:
            n = 2000
            rng = np.random.default_rng(77)
            pos_np = rng.uniform(-20.0, 20.0, size=(n, 3)).astype(np.float32)
            dir_np = np.tile([0.0, 0.0, 1.0], (n, 1)).astype(np.float32)
            dir_np[1::2] = [0.0, 0.0, -1.0]
            pol_np = np.tile([1.0, 0.0, 0.0], (n, 1)).astype(np.float32)
            wl_np = np.full(n, 420.0, dtype=np.float32)
            flags_i32 = np.zeros(n, dtype=np.int32)

            ext_pos = _ExternalCUDAArray(pos_np)
            ext_dir = _ExternalCUDAArray(dir_np)
            ext_pol = _ExternalCUDAArray(pol_np)
            ext_wl = _ExternalCUDAArray(wl_np)
            ext_flags = _ExternalCUDAArray(flags_i32)

            # Verify zero-copy pointer preservation in as_gpuarray & from_device
            gp_pos = gpu.as_gpuarray(ext_pos, dtype=ga.vec.float3)
            self.assertEqual(int(gp_pos.gpudata), ext_pos._ptr)
            gp_flags = gpu.as_gpuarray(ext_flags, dtype=np.uint32)
            self.assertEqual(int(gp_flags.gpudata), ext_flags._ptr)

            # Non-contiguous CUDA array must be rejected
            bad = _ExternalCUDAArray(pos_np, strides=(24, 4))
            with self.assertRaises(ValueError):
                gpu.as_gpuarray(bad, dtype=ga.vec.float3)

            # Duck-typed external CUDA container (minimal fields + int32 flags)
            ext_container = SimpleNamespace(
                pos=ext_pos, dir=ext_dir, pol=ext_pol,
                wavelengths=ext_wl, flags=ext_flags)

            # Float64 CUDA input should cast on GPU without host round-trip
            ext_pos_f64 = _ExternalCUDAArray(pos_np.astype(np.float64))
            ext_container_f64 = SimpleNamespace(
                pos=ext_pos_f64, dir=ext_dir, pol=ext_pol, wavelengths=ext_wl)

            host_photons = event.Photons(pos=pos_np, dir=dir_np, pol=pol_np, wavelengths=wl_np)

            # Compare Simulation.simulate() on host vs external CAI vs float64 CAI
            sim_host = Simulation(self.detector, seed=555)
            try:
                ev_host = next(sim_host.simulate(host_photons, keep_photons_end=True, max_steps=20))
            finally:
                sim_host.close()

            sim_ext = Simulation(self.detector, seed=555)
            try:
                ev_ext = next(sim_ext.simulate(ext_container, keep_photons_end=True, max_steps=20))
                # Running again on the same external container must not have been mutated!
                sim_ext._photon_id_offset = 0
                ev_ext_repeat = next(sim_ext.simulate(ext_container, keep_photons_end=True, max_steps=20))
            finally:
                sim_ext.close()

            sim_f64 = Simulation(self.detector, seed=555)
            try:
                ev_f64 = next(sim_f64.simulate(ext_container_f64, keep_photons_end=True, max_steps=20))
            finally:
                sim_f64.close()

            _assert_photons_equal(self, ev_host.photons_end, ev_ext.photons_end)
            _assert_photons_equal(self, ev_host.flat_hits, ev_ext.flat_hits, sort_by_index=True)
            _assert_photons_equal(self, ev_ext.photons_end, ev_ext_repeat.photons_end)
            _assert_photons_equal(self, ev_host.photons_end, ev_f64.photons_end)

            # Direct zero-copy GPUPhotons.from_device(copy=False) in-place propagate
            gp_direct = gpu.GPUPhotons.from_device(ext_pos, ext_dir, ext_pol, ext_wl, copy=False)
            self.assertEqual(int(gp_direct.pos.gpudata), ext_pos._ptr)
            gp_direct.propagate(sim.gpu_geometry, seed=555, max_steps=20)
            _assert_photons_equal(self, ev_host.photons_end, gp_direct.get())

    def test_async_pipeline_bit_exact_parity_host_and_gpu(self):
        # Multiple events across multiple batches, including an empty event
        rng = np.random.default_rng(1234)
        event_sizes = [300, 500, 0, 700, 400, 600, 250]
        host_events_a = []
        host_events_b = []
        for n in event_sizes:
            pos = rng.uniform(-30.0, 30.0, size=(n, 3)).astype(np.float32)
            raw_dir = rng.normal(size=(n, 3)).astype(np.float32)
            if n > 0:
                raw_dir /= np.linalg.norm(raw_dir, axis=1, keepdims=True)
            pol = np.zeros_like(raw_dir)
            if n > 0:
                ref = np.where(np.abs(raw_dir[:, 2:3]) < 0.9, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]).astype(np.float32)
                pol = np.cross(ref, raw_dir)
                pol /= np.linalg.norm(pol, axis=1, keepdims=True)
            wl = np.full(n, 450.0, dtype=np.float32)
            host_events_a.append(event.Event(photons_beg=event.Photons(pos=pos.copy(), dir=raw_dir.copy(), pol=pol.copy(), wavelengths=wl.copy())))
            host_events_b.append(event.Event(photons_beg=event.Photons(pos=pos.copy(), dir=raw_dir.copy(), pol=pol.copy(), wavelengths=wl.copy())))

        with Simulation(self.detector, seed=999) as sim_sync:
            out_sync = list(sim_sync.simulate(
                host_events_a, keep_photons_end=True, keep_hits=True,
                keep_flat_hits=True, max_steps=30, photons_per_batch=600,
                use_weights=True, roulette_threshold=0.1, pipeline=False))

        with Simulation(self.detector, seed=999) as sim_pipe:
            out_pipe = list(sim_pipe.simulate(
                host_events_b, keep_photons_end=True, keep_hits=True,
                keep_flat_hits=True, max_steps=30, photons_per_batch=600,
                use_weights=True, roulette_threshold=0.1, pipeline=True))

        self.assertEqual(len(out_sync), len(out_pipe))
        for ev_s, ev_p in zip(out_sync, out_pipe):
            self.assertEqual(ev_s.nphotons, ev_p.nphotons)
            _assert_photons_equal(self, ev_s.photons_end, ev_p.photons_end)
            _assert_photons_equal(self, ev_s.flat_hits, ev_p.flat_hits, sort_by_index=True)
            self.assertEqual(set(ev_s.hits.keys()), set(ev_p.hits.keys()))
            for ch in ev_s.hits:
                _assert_photons_equal(self, ev_s.hits[ch], ev_p.hits[ch], sort_by_index=True)

        # Also verify pipelined vs non-pipelined with GPU-generated sources across multiple batches
        centres = np.array([
            [0.0, 0.0, 0.0],
            [15.0, -10.0, 20.0],
            [-20.0, 15.0, -15.0],
            [5.0, 5.0, 30.0],
            [-10.0, -25.0, -30.0],
        ], dtype=np.float32)
        per_centre = 800

        with Simulation(self.detector, seed=777) as sim_gpu:
            gpu_src = sources.photon_bombs(per_centre, centres, voxel_size=5.0, wavelength=430.0, seed=321)
            gpu_slices = [gpu_src[k * per_centre:(k + 1) * per_centre] for k in range(len(centres))]

            out_gpu_sync = list(sim_gpu.simulate(
                gpu_slices, keep_photons_end=True, keep_hits=True,
                keep_flat_hits=True, max_steps=30, photons_per_batch=1200,
                pipeline=False))

            sim_gpu._photon_id_offset = 0
            out_gpu_pipe = list(sim_gpu.simulate(
                gpu_slices, keep_photons_end=True, keep_hits=True,
                keep_flat_hits=True, max_steps=30, photons_per_batch=1200,
                pipeline=True))

        self.assertEqual(len(out_gpu_sync), len(out_gpu_pipe))
        for ev_s, ev_p in zip(out_gpu_sync, out_gpu_pipe):
            self.assertEqual(ev_s.nphotons, ev_p.nphotons)
            _assert_photons_equal(self, ev_s.photons_end, ev_p.photons_end)
            _assert_photons_equal(self, ev_s.flat_hits, ev_p.flat_hits, sort_by_index=True)
            self.assertEqual(set(ev_s.hits.keys()), set(ev_p.hits.keys()))
            for ch in ev_s.hits:
                _assert_photons_equal(self, ev_s.hits[ch], ev_p.hits[ch], sort_by_index=True)

    def test_star_field_and_flat_field_sources(self):
        with Simulation(self.detector, seed=101):
            # 1) Multi-star collimated field with unequal fluxes and per-star wavelengths
            angles = np.deg2rad([[0.0, 0.0], [1.0, 0.0], [-0.5, 0.8]])
            fluxes = [0.5, 0.3, 0.2]
            star_wls = [450.0, 550.0, 656.3]
            sf = sources.collimated_star_field(
                60000,
                origin=[0.0, 0.0, 800.0],
                axis=[0.0, 0.0, -1.0],
                radius=100.0,
                inner_radius=35.0,
                field_angles=angles,
                fluxes=fluxes,
                star_wavelengths=star_wls,
                seed=42,
            ).get()

            # Check aperture bounds
            r = np.hypot(sf.pos[:, 0], sf.pos[:, 1])
            self.assertTrue(np.all(np.abs(sf.pos[:, 2] - 800.0) < 1e-4))
            self.assertTrue(np.all((r >= 35.0 - 1e-3) & (r <= 100.0 + 1e-3)))
            # Check flux ratios via per-star wavelengths
            for wl, frac in zip(star_wls, fluxes):
                obs = np.mean(np.isclose(sf.wavelengths, wl, atol=1e-2))
                self.assertAlmostEqual(obs, frac, delta=0.015)
            # Check unit direction & perpendicular polarization
            np.testing.assert_allclose(np.linalg.norm(sf.dir, axis=1), 1.0, atol=1e-5)
            np.testing.assert_allclose(np.sum(sf.dir * sf.pol, axis=1), 0.0, atol=1e-5)

            # 2) Flat-field Lambertian annular cone + tabulated spectrum
            spec_wls = np.array([400.0, 500.0, 600.0, 700.0], dtype=np.float32)
            # Strongly weighted toward 600-700 nm
            spec_wts = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
            min_ang = np.deg2rad(5.0)
            max_ang = np.deg2rad(20.0)
            ff = sources.flat_field_aperture(
                50000,
                origin=[0.0, 0.0, 800.0],
                axis=[0.0, 0.0, -1.0],
                radius=100.0,
                min_half_angle=min_ang,
                half_angle=max_ang,
                lambertian=True,
                spectrum=(spec_wls, spec_wts),
                seed=43,
            ).get()

            cos_th = -ff.dir[:, 2]
            th = np.arccos(np.clip(cos_th, -1.0, 1.0))
            self.assertTrue(np.all((th >= min_ang - 1e-3) & (th <= max_ang + 1e-3)))
            # Lambertian mean of sin^2(theta) is midpoint of [sin^2(min), sin^2(max)]
            expected_mean_sin2 = 0.5 * (np.sin(min_ang) ** 2 + np.sin(max_ang) ** 2)
            self.assertAlmostEqual(float(np.mean(np.sin(th) ** 2)), expected_mean_sin2, delta=0.002)
            # Spectrum check: all wavelengths must fall in [500, 700], mean > 615 nm
            self.assertTrue(np.all((ff.wavelengths >= 500.0 - 1e-3) & (ff.wavelengths <= 700.0 + 1e-3)))
            self.assertGreater(float(np.mean(ff.wavelengths)), 615.0)
