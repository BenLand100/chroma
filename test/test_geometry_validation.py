from .unittest_find import unittest
import numpy as np

from chroma.geometry import Geometry, Material, Solid, Surface
from chroma.loader import create_geometry_from_obj
from chroma.make import box
from chroma.sim import Simulation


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


class TestGeometryValidation(unittest.TestCase):
    def _upload(self, geo):
        geo = create_geometry_from_obj(geo, update_bvh_cache=False)
        with Simulation(geo, seed=1):
            pass

    def test_rejects_invalid_material_tables(self):
        """GPUGeometry must reject non-positive refractive index and negative attenuation lengths."""
        vac = _make_material('vac', n=1.0)

        bad_n = _make_material('bad_n', n=0.0)
        g = Geometry(vac)
        g.add_solid(Solid(box(10.0, 10.0, 10.0), bad_n, vac))
        with self.assertRaises(ValueError):
            self._upload(g)

        bad_abs = _make_material('bad_abs', n=1.0, abs_len=-5.0)
        g = Geometry(vac)
        g.add_solid(Solid(box(10.0, 10.0, 10.0), bad_abs, vac))
        with self.assertRaises(ValueError):
            self._upload(g)

    def test_rejects_invalid_surface_tables(self):
        """GPUGeometry must reject invalid surface probability sums, unnormalized CDFs, and bad complex eta."""
        vac = _make_material('vac', n=1.0)

        bad_sum = _make_surface('bad_sum', detect=0.6, absorb=0.6)
        g = Geometry(vac)
        g.add_solid(Solid(box(10.0, 10.0, 10.0), vac, vac, surface=bad_sum))
        with self.assertRaises(ValueError):
            self._upload(g)

        bad_cdf = _make_surface('bad_cdf', reemit=0.5, absorb=0.5)
        bad_cdf.reemission_cdf = np.array([[200.0, 0.0], [800.0, 0.5]])
        g = Geometry(vac)
        g.add_solid(Solid(box(10.0, 10.0, 10.0), vac, vac, surface=bad_cdf))
        with self.assertRaises(ValueError):
            self._upload(g)

        bad_cx = Surface('bad_cx', model=1)
        bad_cx.set('eta', 0.0)
        bad_cx.set('k', 1.0)
        bad_cx.set('detect', 0.0)
        bad_cx.thickness = 10.0
        g = Geometry(vac)
        g.add_solid(Solid(box(10.0, 10.0, 10.0), vac, vac, surface=bad_cx))
        with self.assertRaises(ValueError):
            self._upload(g)
