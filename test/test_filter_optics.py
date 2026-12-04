import unittest
import numpy as np

from chroma.detector import Detector
from chroma.event import Photons, REFLECT_SPECULAR, SURFACE_DETECT
from chroma.geometry import DichroicProps, Material, Mesh, Solid, Surface
from chroma.loader import create_geometry_from_obj
from chroma.make import box
from chroma.sim import Simulation


def _lossless_mat(name, n=1.0, wavelengths=None):
    m = Material(name)
    kw = {'wavelengths': wavelengths} if wavelengths is not None else {}
    m.set('refractive_index', n, **kw)
    m.set('absorption_length', 1e9, **kw)
    m.set('scattering_length', 1e9, **kw)
    return m


def _plane_mesh(half_size, z):
    verts = np.array([
        [-half_size, -half_size, z],
        [ half_size, -half_size, z],
        [ half_size,  half_size, z],
        [-half_size,  half_size, z],
    ], dtype=np.float32)
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return Mesh(verts, tris)


class TestFineWavelengthAndFilterOptics(unittest.TestCase):
    def test_narrowband_ha_filter_with_refraction_and_aoi_shift(self):
        # 0.2 nm fine wavelength grid resolving a 3 nm FWHM H-alpha filter
        wls = np.arange(640.0, 670.2, 0.2, dtype=np.float32)
        vac = _lossless_mat('vac', 1.0, wavelengths=wls)
        silica = _lossless_mat('silica', 1.46, wavelengths=wls)

        # Interference filter: 3 nm FWHM centered at 656.3 nm at normal incidence,
        # blue-shifting with incidence angle (n_eff = 2.0):
        #   lambda_c(theta) = lambda_0 * sqrt(1 - sin^2(theta) / n_eff^2)
        angles = np.deg2rad(np.array([0.0, 10.0, 20.0, 30.0], dtype=np.float32))
        lam0 = 656.3
        sigma = 3.0 / 2.3548
        n_eff = 2.0

        reflect_tables = []
        transmit_tables = []
        for ang in angles:
            lam_c = lam0 * np.sqrt(1.0 - (np.sin(ang) / n_eff) ** 2)
            T = 0.95 * np.exp(-0.5 * ((wls - lam_c) / sigma) ** 2)
            R = np.clip(1.0 - T, 0.0, 1.0)
            transmit_tables.append(np.column_stack([wls, T]).astype(np.float32))
            reflect_tables.append(np.column_stack([wls, R]).astype(np.float32))

        ha_surf = Surface('ha_3nm', model=3)
        ha_surf.transmissive = 1
        ha_surf.dichroic_props = DichroicProps(angles, reflect_tables, transmit_tables)

        # Ideal AR-coated back face (T=1.0, R=0.0) so we isolate the front interference coating
        ar_surf = Surface('ideal_ar', model=3)
        ar_surf.transmissive = 1
        ar_t = [np.column_stack([wls, np.ones_like(wls)]).astype(np.float32)]
        ar_r = [np.column_stack([wls, np.zeros_like(wls)]).astype(np.float32)]
        ar_surf.dichroic_props = DichroicProps([0.0], ar_r, ar_t)

        det_surf = Surface('det')
        det_surf.set('detect', 1.0, wavelengths=wls)

        # 2 mm glass filter slab at z in [0, 2]; apply ha_surf to bottom (z=0) and ar_surf to top (z=2)
        slab_mesh = box(40.0, 40.0, 2.0)
        slab_mesh.vertices[:, 2] += 1.0
        centers = slab_mesh.get_triangle_centers()
        surf_per_tri = np.empty(len(slab_mesh.triangles), dtype=object)
        for i, c in enumerate(centers):
            if c[2] < 0.01:
                surf_per_tri[i] = ha_surf
            else:
                surf_per_tri[i] = ar_surf

        det = Detector(vac)
        det.add_solid(Solid(slab_mesh, silica, vac, surface=surf_per_tri))
        det.add_pmt(Solid(_plane_mesh(50.0, 10.0), vac, vac, surface=det_surf))

        geo = create_geometry_from_obj(det, update_bvh_cache=False)

        with Simulation(geo, seed=2026, wavelengths=wls) as sim:
            def shoot(wavelength_nm, tilt_deg=0.0, n=20000):
                th = np.deg2rad(tilt_deg)
                d = np.array([np.sin(th), 0.0, np.cos(th)], dtype=np.float32)
                pol = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                pos = np.tile(np.array([0.0, 0.0, -5.0], dtype=np.float32), (n, 1))
                dirs = np.tile(d, (n, 1))
                pols = np.tile(pol, (n, 1))
                w = np.full(n, wavelength_nm, dtype=np.float32)
                ev = next(sim.simulate([Photons(pos, dirs, pols, w)],
                                       keep_photons_end=True, keep_flat_hits=True))
                return ev

            # 1) Normal incidence on-band (656.3 nm): should transmit at ~95% (no double Fresnel!)
            ev_on = shoot(656.3, tilt_deg=0.0)
            t_on = len(ev_on.flat_hits) / 20000.0
            self.assertAlmostEqual(t_on, 0.95, delta=0.01)

            # 2) Normal incidence off-band (650.0 nm): should reflect ~100%
            ev_off = shoot(650.0, tilt_deg=0.0)
            t_off = len(ev_off.flat_hits) / 20000.0
            self.assertLess(t_off, 0.005)
            refl_frac = np.mean((ev_off.photons_end.flags & REFLECT_SPECULAR) != 0)
            self.assertGreater(refl_frac, 0.99)

            # 3) Tilted incidence (20 deg) at blue-shifted peak lambda_c(20 deg) ~ 646.6 nm:
            #    transmits strongly at 20 deg, blocked at 0 deg, AND refracts laterally!
            lam_20 = float(lam0 * np.sqrt(1.0 - (np.sin(np.deg2rad(20.0)) / n_eff) ** 2))
            ev_0_at_shift = shoot(lam_20, tilt_deg=0.0)
            ev_20_at_shift = shoot(lam_20, tilt_deg=20.0)
            self.assertLess(len(ev_0_at_shift.flat_hits) / 20000.0, 0.01)
            self.assertAlmostEqual(len(ev_20_at_shift.flat_hits) / 20000.0, 0.95, delta=0.02)

            # Verify Snell refraction lateral shift through the 2 mm silica slab (z=0..2)
            # Total path from z=-5 to z=10: 13 mm in air at 20 deg + 2 mm in silica at asin(sin(20)/1.46)
            th_air = np.deg2rad(20.0)
            th_glass = np.arcsin(np.sin(th_air) / 1.46)
            expected_x = 13.0 * np.tan(th_air) + 2.0 * np.tan(th_glass)
            self.assertAlmostEqual(float(np.mean(ev_20_at_shift.flat_hits.pos[:, 0])), expected_x, delta=1e-3)


if __name__ == '__main__':
    unittest.main()
