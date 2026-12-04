from .unittest_find import unittest
import math
import numpy as np

from chroma.geometry import Solid, Geometry, Surface, Material, standard_wavelengths
from chroma.loader import create_geometry_from_obj
from chroma.make import box, sphere
from chroma.sim import Simulation
from chroma.event import Photons, SURFACE_DETECT, BULK_REEMIT, SURFACE_REEMIT, NAN_ABORT
from chroma import gpu


def _normal_cdf(x, loc, scale):
    return np.array([0.5 * (1.0 + math.erf((float(v) - loc) / (scale * math.sqrt(2.0)))) for v in x], dtype=np.float64)


class TestReemission(unittest.TestCase):
    def testBulkReemission(self):
        """Photons absorbed in a bulk-reemitting scintillator must follow the reemission wavelength CDF."""
        nphotons = 20000

        vac = Material('vac')
        vac.set('refractive_index', 1.0)
        vac.set('absorption_length', 1e12)
        vac.set('scattering_length', 1e12)

        scint = Material('scint')
        scint.set('refractive_index', 1.0)
        scint.set('scattering_length', 1e12)

        # Strongly absorb UV (< 400 nm) and transmit reemitted optical (> 400 nm)
        wvl = standard_wavelengths
        abs_len = np.where(wvl < 400.0, 1.0, 1e12).astype(np.float32)
        scint.set('absorption_length', abs_len, wavelengths=wvl)

        loc, scale = 600.0, 50.0
        wvl_cdf = _normal_cdf(wvl, loc, scale)
        wvl_cdf = (wvl_cdf - wvl_cdf[0]) / (wvl_cdf[-1] - wvl_cdf[0])

        t_grid = np.array([0.0, 5.0, 10.0], dtype=np.float32)
        t_cdf = np.array([0.0, 0.5, 1.0], dtype=np.float32)

        scint.comp_absorption_length = [np.column_stack([wvl, abs_len])]
        scint.comp_reemission_prob = [np.column_stack([wvl, np.ones_like(wvl)])]
        scint.comp_reemission_wvl_cdf = [np.column_stack([wvl, wvl_cdf.astype(np.float32)])]
        scint.comp_reemission_time_cdf = [np.column_stack([t_grid, t_cdf])]

        detector = Surface('detector')
        detector.set('detect', 1.0)

        world = Geometry(vac)
        world.add_solid(Solid(sphere(1000), vac, vac, surface=detector))
        world.add_solid(Solid(sphere(500), scint, vac))
        geo = create_geometry_from_obj(world, update_bvh_cache=False)

        pos = np.zeros((nphotons, 3), dtype=np.float32)
        direction = np.random.normal(size=(nphotons, 3)).astype(np.float32)
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        pol = np.cross(direction, np.array([0.0, 0.0, 1.0], dtype=np.float32))
        deg = np.linalg.norm(pol, axis=1) < 1e-6
        pol[deg] = [1.0, 0.0, 0.0]
        pol /= np.linalg.norm(pol, axis=1, keepdims=True)
        photons = Photons(pos=pos, dir=direction, pol=pol, wavelengths=np.full(nphotons, 250.0, np.float32))

        with Simulation(geo, seed=31) as sim:
            end = next(sim.simulate([photons], keep_photons_end=True, max_steps=20)).photons_end

        self.assertEqual(np.count_nonzero((end.flags & NAN_ABORT) != 0), 0)
        reemitted = ((end.flags & SURFACE_DETECT) != 0) & ((end.flags & BULK_REEMIT) != 0)
        self.assertGreater(np.count_nonzero(reemitted), nphotons * 0.99)

        samples = np.sort(end.wavelengths[reemitted])
        n = len(samples)
        expected_cdf = np.interp(samples, wvl, wvl_cdf)
        ecdf_hi = np.arange(1, n + 1, dtype=np.float64) / n
        ecdf_lo = np.arange(0, n, dtype=np.float64) / n
        ks_stat = max(np.max(np.abs(ecdf_hi - expected_cdf)), np.max(np.abs(expected_cdf - ecdf_lo)))
        self.assertLess(ks_stat * np.sqrt(n), 1.95)
        self.assertTrue(np.all(end.t[reemitted] > 0.0))

    def testSurfaceWLSAndWeightedReemission(self):
        """SURFACE_WLS must reemit according to reemission_cdf both with and without use_weights."""
        vac = Material('vac')
        vac.set('refractive_index', 1.0)
        vac.set('absorption_length', 1e12)
        vac.set('scattering_length', 1e12)

        wvl = standard_wavelengths
        wvl_cdf = _normal_cdf(wvl, 520.0, 30.0)
        wvl_cdf = (wvl_cdf - wvl_cdf[0]) / (wvl_cdf[-1] - wvl_cdf[0])

        wls = Surface('wls', model=2)  # SURFACE_WLS
        wls.set('absorb', 0.8)
        wls.set('reemit', 0.5)
        wls.set('reflect_specular', 0.0)
        wls.set('reflect_diffuse', 0.0)
        wls.reemission_cdf = np.column_stack([wvl, wvl_cdf.astype(np.float32)])

        world = Geometry(vac)
        world.add_solid(Solid(box(200, 200, 10), vac, vac, surface=wls), displacement=(0, 0, 105))
        geo = create_geometry_from_obj(world, update_bvh_cache=False)

        n = 10000
        photons = Photons(
            pos=np.tile([0.0, 0.0, 0.0], (n, 1)).astype(np.float32),
            dir=np.tile([0.0, 0.0, 1.0], (n, 1)).astype(np.float32),
            pol=np.tile([1.0, 0.0, 0.0], (n, 1)).astype(np.float32),
            wavelengths=np.full(n, 300.0, dtype=np.float32),
        )

        with Simulation(geo, seed=37) as sim:
            # Unweighted: P(reemit) = absorb * reemit = 0.4
            end = next(sim.simulate([photons], keep_photons_end=True, max_steps=1)).photons_end
            self.assertEqual(np.count_nonzero((end.flags & NAN_ABORT) != 0), 0)
            reemit_mask = (end.flags & SURFACE_REEMIT) != 0
            self.assertAlmostEqual(np.count_nonzero(reemit_mask) / n, 0.4, delta=0.025)
            self.assertAlmostEqual(float(np.mean(end.wavelengths[reemit_mask])), 520.0, delta=3.0)

            # Weighted: true_absorb = absorb * (1 - reemit) = 0.4, survive = 0.6
            # Reemission must still occur with effective weighted rate absorb * reemit = 0.4!
            gpu_ph = gpu.GPUPhotons(photons)
            gpu_ph.propagate(sim.gpu_geometry, sim.rng_states, max_steps=1, use_weights=True)
            end_w = gpu_ph.get()
            self.assertEqual(np.count_nonzero((end_w.flags & NAN_ABORT) != 0), 0)
            reemit_w = (end_w.flags & SURFACE_REEMIT) != 0
            weighted_reemit_rate = float(np.sum(end_w.weights[reemit_w])) / n
            self.assertAlmostEqual(weighted_reemit_rate, 0.4, delta=0.025)
