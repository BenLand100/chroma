from .unittest_find import unittest
import numpy as np

from chroma import event, gpu
from chroma.detector import Detector
from chroma.geometry import Solid, Geometry, Material, Surface, vacuum
from chroma.loader import create_geometry_from_obj
from chroma.make import box
from chroma.sim import Simulation
from chroma.event import Photons
from chroma.tools import count_nonzero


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


class TestPropagation(unittest.TestCase):
    def test_normal_incidence_no_nan_abort(self):
        '''Photons that hit a triangle at normal incidence should not abort.

        Photons that hit a triangle at exactly normal incidence can sometimes
        produce a dot product that is outside the range allowed by acos().
        Trigger these with axis aligned photons in a box.
        '''

        # Setup geometry
        cube = Geometry(vacuum)
        cube.add_solid(Solid(box(100,100,100), vacuum, vacuum))
        geo = create_geometry_from_obj(cube, update_bvh_cache=False)

        # Create initial photons
        nphotons = 10000
        pos = np.tile([0,0,0], (nphotons,1)).astype(np.float32)
        dir = np.tile([0,0,1], (nphotons,1)).astype(np.float32)
        pol = np.zeros_like(pos)
        phi = np.random.uniform(0, 2*np.pi, nphotons).astype(np.float32)
        pol[:,0] = np.cos(phi)
        pol[:,1] = np.sin(phi)
        t = np.zeros(nphotons, dtype=np.float32)
        wavelengths = np.empty(nphotons, np.float32)
        wavelengths.fill(400.0)

        photons = Photons(pos=pos, dir=dir, pol=pol, t=t,
                          wavelengths=wavelengths)

        with Simulation(geo, geant4_processes=0) as sim:
            # First make one step to check for strangeness
            photons_end = next(sim.simulate([photons], keep_photons_end=True,
                                       max_steps=1)).photons_end

            self.assertFalse(np.isnan(photons_end.pos).any())
            self.assertFalse(np.isnan(photons_end.dir).any())
            self.assertFalse(np.isnan(photons_end.pol).any())
            self.assertFalse(np.isnan(photons_end.t).any())
            self.assertFalse(np.isnan(photons_end.wavelengths).any())

            # Now let it run the usual ten steps
            photons_end = next(sim.simulate([photons], keep_photons_end=True,
                                       max_steps=10)).photons_end
            aborted = (photons_end.flags & event.NAN_ABORT) > 0
            print('aborted photons: %1.1f' % \
                (float(count_nonzero(aborted)) / nphotons))
            self.assertFalse(aborted.any())

    def test_hit_index_maps_to_input_photons(self):
        '''Detected hits must report their 0-based index in each event's photons_beg.'''
        vac = _make_material('vac', n=1.0)
        det_surf = _make_surface('det', detect=1.0)

        det = Detector(vac)
        det.add_pmt(Solid(box(200.0, 200.0, 10.0), vac, vac, surface=det_surf),
                    displacement=(0.0, 0.0, 100.0))
        det.add_pmt(Solid(box(200.0, 200.0, 10.0), vac, vac, surface=det_surf),
                    displacement=(0.0, 0.0, -100.0))
        det = create_geometry_from_obj(det, update_bvh_cache=False)

        events_in = []
        for ev_i, count in enumerate([12, 7, 15]):
            pos = np.zeros((count, 3), dtype=np.float32)
            dirs = np.zeros((count, 3), dtype=np.float32)
            for j in range(count):
                if j % 3 == 0:
                    dirs[j] = [0.0, 0.0, 1.0]
                elif j % 3 == 1:
                    dirs[j] = [0.0, 0.0, -1.0]
                else:
                    dirs[j] = [1.0, 0.0, 0.0]
            pol = np.tile([0.0, 1.0, 0.0], (count, 1)).astype(np.float32)
            wl = (300.0 + ev_i * 50.0 + np.arange(count, dtype=np.float32))
            events_in.append(Photons(pos, dirs, pol, wl))

        with Simulation(det, seed=123) as sim:
            results = list(sim.simulate(events_in, keep_photons_beg=True,
                                        keep_hits=True, keep_flat_hits=True,
                                        photons_per_batch=100, max_steps=10))

        self.assertEqual(len(results), 3)
        for ev_in, ev_out in zip(events_in, results):
            expected_ch0 = np.where(ev_in.dir[:, 2] > 0.5)[0]
            expected_ch1 = np.where(ev_in.dir[:, 2] < -0.5)[0]
            expected_all = np.sort(np.concatenate([expected_ch0, expected_ch1]))

            fh = ev_out.flat_hits
            np.testing.assert_array_equal(np.sort(fh.index), expected_all)
            np.testing.assert_array_equal(fh.wavelengths, ev_in.wavelengths[fh.index])

            np.testing.assert_array_equal(np.sort(ev_out.hits[0].index), expected_ch0)
            np.testing.assert_array_equal(np.sort(ev_out.hits[1].index), expected_ch1)
            np.testing.assert_array_equal(ev_out.hits[0].wavelengths,
                                          ev_in.wavelengths[ev_out.hits[0].index])
            np.testing.assert_array_equal(ev_out.hits[1].wavelengths,
                                          ev_in.wavelengths[ev_out.hits[1].index])

    def test_philox_rng_determinism_across_batches_and_config(self):
        '''Philox RNG must produce bit-exact outputs regardless of batching, threads, or tracking.'''
        scat = _make_material('scat', n=1.33, abs_len=500.0, scat_len=150.0)
        vac = _make_material('vac', n=1.0)
        det_surf = _make_surface('det', detect=0.5, reflect_diffuse=0.5)

        det = Detector(vac)
        det.add_pmt(Solid(box(400.0, 400.0, 400.0), scat, vac, surface=det_surf))
        det = create_geometry_from_obj(det, update_bvh_cache=False)

        rng = np.random.default_rng(99)
        events_in = []
        for _ in range(4):
            m = 400
            pos = rng.uniform(-50.0, 50.0, size=(m, 3)).astype(np.float32)
            d = rng.normal(size=(m, 3))
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            pol = np.cross(d, rng.normal(size=(m, 3)))
            pol /= np.linalg.norm(pol, axis=1, keepdims=True)
            wl = rng.uniform(350.0, 550.0, size=m).astype(np.float32)
            events_in.append(Photons(pos, d, pol, wl))

        def run_sim(photons_per_batch, nthreads, max_blocks, tracking):
            with Simulation(det, seed=4242, nthreads_per_block=nthreads,
                            max_blocks=max_blocks, photon_tracking=tracking) as sim:
                return list(sim.simulate(events_in, keep_photons_end=True,
                                         photons_per_batch=photons_per_batch, max_steps=20))

        ref = run_sim(photons_per_batch=100000, nthreads=64, max_blocks=1024, tracking=False)
        batched = run_sim(photons_per_batch=500, nthreads=128, max_blocks=4, tracking=False)
        tracked = run_sim(photons_per_batch=100000, nthreads=32, max_blocks=8, tracking=True)

        for label, other in [('batched+config', batched), ('tracked', tracked)]:
            self.assertEqual(len(ref), len(other))
            for a, b in zip(ref, other):
                np.testing.assert_array_equal(a.photons_end.flags, b.photons_end.flags, err_msg=label)
                np.testing.assert_array_equal(a.photons_end.pos, b.photons_end.pos, err_msg=label)
                np.testing.assert_array_equal(a.photons_end.dir, b.photons_end.dir, err_msg=label)
                np.testing.assert_array_equal(a.photons_end.t, b.photons_end.t, err_msg=label)
                np.testing.assert_array_equal(a.photons_end.last_hit_triangles,
                                              b.photons_end.last_hit_triangles, err_msg=label)

        with Simulation(det, seed=777) as sim:
            g1 = gpu.GPUPhotons(events_in[0])
            g1.propagate(sim.gpu_geometry, seed=777, max_steps=5)
            end1 = g1.get()

            g2 = gpu.GPUPhotons(events_in[0])
            for _ in range(5):
                g2.propagate(sim.gpu_geometry, seed=777, max_steps=1)
            end2 = g2.get()

        np.testing.assert_array_equal(end1.flags, end2.flags)
        np.testing.assert_array_equal(end1.pos, end2.pos)
        np.testing.assert_array_equal(end1.t, end2.t)

    def test_32bit_flags_preserved_across_gpu_roundtrip(self):
        '''Full 32-bit photon flags (including upper bits and NAN_ABORT bit 31) must survive GPU round-trip.'''
        vac = _make_material('vac', n=1.0)
        det_surf = _make_surface('det', detect=1.0)
        det = Detector(vac)
        det.add_pmt(Solid(box(200.0, 200.0, 200.0), vac, vac, surface=det_surf))
        det = create_geometry_from_obj(det, update_bvh_cache=False)

        custom_bit = np.uint32(1 << 20)
        pos = np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0]], dtype=np.float32)
        d = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        pol = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
        wl = np.array([450.0, 450.0], dtype=np.float32)
        flags = np.array([custom_bit, 0], dtype=np.uint32)

        ph = Photons(pos, d, pol, wl, flags=flags)
        with Simulation(det, seed=1) as sim:
            ev = next(sim.simulate([ph], keep_photons_end=True, max_steps=5))

        self.assertTrue(bool(ev.photons_end.flags[0] & custom_bit))
        self.assertTrue(bool(ev.photons_end.flags[0] & event.SURFACE_DETECT))
        self.assertTrue(bool(ev.photons_end.flags[1] & event.NAN_ABORT))

    def test_russian_roulette_unbiased_in_weighted_mode(self):
        '''Russian roulette in weighted mode must terminate low-weight photons without bias.'''
        vac = _make_material('vac', n=1.0)
        wall_surf = _make_surface('wall', reflect_diffuse=0.75, absorb=0.25)
        det_surf = _make_surface('det', detect=1.0)

        det = Detector(vac)
        det.add_solid(Solid(box(200.0, 200.0, 200.0), vac, vac, surface=wall_surf))
        det.add_pmt(Solid(box(60.0, 60.0, 5.0), vac, vac, surface=det_surf),
                    displacement=(0.0, 0.0, 95.0))
        det = create_geometry_from_obj(det, update_bvh_cache=False)

        n = 50000
        rng = np.random.default_rng(1234)
        pos = np.zeros((n, 3), dtype=np.float32)
        d = rng.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        pol = np.cross(d, rng.normal(size=(n, 3)))
        pol /= np.linalg.norm(pol, axis=1, keepdims=True)
        wl = np.full(n, 450.0, dtype=np.float32)
        ph = Photons(pos, d, pol, wl)

        with Simulation(det, seed=101) as sim:
            ev_no_rr = next(sim.simulate([ph], keep_photons_end=True, keep_flat_hits=True,
                                         max_steps=100, use_weights=True, roulette_threshold=0.0))
        with Simulation(det, seed=101) as sim:
            ev_rr = next(sim.simulate([ph], keep_photons_end=True, keep_flat_hits=True,
                                      max_steps=100, use_weights=True, roulette_threshold=0.05))

        with Simulation(det, seed=101) as sim:
            with self.assertRaises(ValueError):
                next(sim.simulate([ph], use_weights=True, roulette_threshold=-0.1))

        rr_killed = int(np.sum((ev_rr.photons_end.flags & event.ROULETTE_KILL) != 0))
        self.assertGreater(rr_killed, n // 4, 'Expected Russian roulette to terminate low-weight photons')
        self.assertTrue(np.all(ev_rr.photons_end.weights[(ev_rr.photons_end.flags & event.ROULETTE_KILL) != 0] == 0.0))

        w_no_rr = float(np.sum(ev_no_rr.flat_hits.weights))
        w_rr = float(np.sum(ev_rr.flat_hits.weights))
        rel_diff = abs(w_rr - w_no_rr) / w_no_rr
        self.assertLess(rel_diff, 0.02,
                        f'Russian roulette biased detected weight: {w_rr:.1f} vs {w_no_rr:.1f} ({rel_diff:.4%})')

    def test_persistent_kernel_bit_exact_parity(self):
        '''Persistent-thread propagation must match legacy propagation bit-for-bit across modes.'''
        scat = _make_material('scat', n=1.33, abs_len=400.0, scat_len=120.0)
        vac = _make_material('vac', n=1.0)
        wall_surf = _make_surface('wall', reflect_diffuse=0.5, reflect_specular=0.2, detect=0.2, absorb=0.1)

        det = Detector(vac)
        det.add_pmt(Solid(box(300.0, 300.0, 300.0), scat, vac, surface=wall_surf))
        det = create_geometry_from_obj(det, update_bvh_cache=False)

        rng = np.random.default_rng(2026)
        n = 4096
        pos = rng.uniform(-60.0, 60.0, size=(n, 3)).astype(np.float32)
        d = rng.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        pol = np.cross(d, rng.normal(size=(n, 3)))
        pol /= np.linalg.norm(pol, axis=1, keepdims=True)
        wl = rng.uniform(350.0, 550.0, size=n).astype(np.float32)
        flags = np.zeros(n, dtype=np.uint32)
        # Include pre-terminated photons and a NaN photon to exercise skip & abort paths.
        flags[0] = event.BULK_ABSORB
        pos[1, 0] = np.nan
        ph = Photons(pos, d, pol, wl, flags=flags)

        def assert_photons_equal(a, b, label):
            np.testing.assert_array_equal(a.flags, b.flags, err_msg=label)
            np.testing.assert_array_equal(a.last_hit_triangles, b.last_hit_triangles, err_msg=label)
            np.testing.assert_array_equal(a.pos, b.pos, err_msg=label)
            np.testing.assert_array_equal(a.dir, b.dir, err_msg=label)
            np.testing.assert_array_equal(a.pol, b.pol, err_msg=label)
            np.testing.assert_array_equal(a.wavelengths, b.wavelengths, err_msg=label)
            np.testing.assert_array_equal(a.t, b.t, err_msg=label)
            np.testing.assert_array_equal(a.weights, b.weights, err_msg=label)
            np.testing.assert_array_equal(a.evidx, b.evidx, err_msg=label)

        with Simulation(det, seed=555) as sim:
            cases = [
                ('standard', dict(ncopies=1, max_steps=25, use_weights=False, roulette_threshold=0.0, scatter_first=0)),
                ('weighted_rr', dict(ncopies=1, max_steps=40, use_weights=True, roulette_threshold=0.05, scatter_first=0)),
                ('ncopies_3', dict(ncopies=3, max_steps=15, use_weights=False, roulette_threshold=0.0, scatter_first=0)),
                ('scatter_first', dict(ncopies=1, max_steps=10, use_weights=False, roulette_threshold=0.0, scatter_first=1)),
            ]
            for label, cfg in cases:
                ncopies = cfg.pop('ncopies')
                g_pers = gpu.GPUPhotons(ph, ncopies=ncopies)
                g_pers.propagate(sim.gpu_geometry, seed=555, persistent=True, **cfg)
                g_leg = gpu.GPUPhotons(ph, ncopies=ncopies)
                g_leg.propagate(sim.gpu_geometry, seed=555, persistent=False, **cfg)
                assert_photons_equal(g_pers.get(), g_leg.get(), label)

            # Multi-call resumption (partially terminated batch)
            g_pers = gpu.GPUPhotons(ph)
            g_pers.propagate(sim.gpu_geometry, seed=555, max_steps=4, persistent=True)
            g_pers.propagate(sim.gpu_geometry, seed=555, max_steps=12, persistent=True)
            g_leg = gpu.GPUPhotons(ph)
            g_leg.propagate(sim.gpu_geometry, seed=555, max_steps=4, persistent=False)
            g_leg.propagate(sim.gpu_geometry, seed=555, max_steps=12, persistent=False)
            assert_photons_equal(g_pers.get(), g_leg.get(), 'multi_call_resume')
