from .unittest_find import unittest
import numpy as np

from chroma.geometry import Solid, Geometry
from chroma.loader import create_geometry_from_obj
from chroma.make import box
from chroma.sim import Simulation
from chroma.demo.optics import water
from chroma.event import Photons

class TestRayleigh(unittest.TestCase):
    def setUp(self):
        self.cube = Geometry(water)
        self.cube.add_solid(Solid(box(1000,1000,1000), water, water))
        self.geo = create_geometry_from_obj(self.cube, update_bvh_cache=False)
        self.sim = Simulation(self.geo, geant4_processes=0)

        nphotons = 100000
        pos = np.tile([0,0,0], (nphotons,1)).astype(np.float32)
        dir = np.tile([0,0,1], (nphotons,1)).astype(np.float32)
        pol = np.zeros_like(pos)
        phi = np.random.uniform(0, 2*np.pi, nphotons).astype(np.float32)
        pol[:,0] = np.cos(phi)
        pol[:,1] = np.sin(phi)
        t = np.zeros(nphotons, dtype=np.float32)
        wavelengths = np.empty(nphotons, np.float32)
        wavelengths.fill(400.0)

        self.photons = Photons(pos=pos, dir=dir, pol=pol, t=t, wavelengths=wavelengths)

    def testAngularDistributionPolarized(self):
        # Fully polarized photons
        self.photons.pol[:] = [1.0, 0.0, 0.0]

        photons_end = next(self.sim.simulate([self.photons], keep_photons_end=True, max_steps=1)).photons_end
        aborted = (photons_end.flags & (1 << 31)) > 0
        self.assertFalse(aborted.any())

        # Compute the dot product between initial and final dir
        rayleigh_scatters = (photons_end.flags & (1 << 4)) > 0
        self.assertGreater(np.count_nonzero(rayleigh_scatters), 100)
        cos_scatter = (self.photons.dir[rayleigh_scatters] * photons_end.dir[rayleigh_scatters]).sum(axis=1)
        theta_scatter = np.arccos(np.clip(cos_scatter, -1.0, 1.0))

        # The angular PDF for polarized Rayleigh scattering integrated over azimuth is
        # f(theta) = (3/8) * (1 + cos^2(theta)) * sin(theta) on [0, pi],
        # whose exact CDF is F(theta) = 0.5 - (3/8)*cos(theta) - (1/8)*cos^3(theta).
        sorted_theta = np.sort(theta_scatter)
        n = len(sorted_theta)
        cos_t = np.cos(sorted_theta)
        cdf = 0.5 - 0.375 * cos_t - 0.125 * (cos_t ** 3)
        ecdf_hi = np.arange(1, n + 1, dtype=np.float64) / n
        ecdf_lo = np.arange(0, n, dtype=np.float64) / n
        ks_stat = max(np.max(np.abs(ecdf_hi - cdf)), np.max(np.abs(cdf - ecdf_lo)))
        # Critical value for p = 1e-3 in 1-sample KS test is ~1.95 / sqrt(n)
        self.assertLess(ks_stat * np.sqrt(n), 1.95)

