from .unittest_find import unittest
import numpy as np

from chroma.detector import Detector
from chroma.event import (
    Photons, NAN_ABORT, REFLECT_SPECULAR, REFLECT_DIFFUSE,
    SURFACE_DETECT, SURFACE_ABSORB, BULK_ABSORB, RAYLEIGH_SCATTER, NO_HIT,
)
from chroma.geometry import (
    Geometry, Material, Solid, Surface, DichroicProps, standard_wavelengths,
)
from chroma.loader import create_geometry_from_obj
from chroma.make import box
from chroma.sim import Simulation
from chroma import gpu

SPEED_OF_LIGHT = 299.792458  # mm/ns


def _lossless_material(name, n):
    m = Material(name)
    m.set('refractive_index', n)
    m.set('absorption_length', 1e12)
    m.set('scattering_length', 1e12)
    return m


class TestOpticsPhysics(unittest.TestCase):
    def test_specular_normal_incidence_and_polarization(self):
        """Normal-incidence specular reflection must not NaN and must keep pol orthogonal to dir."""
        vac = _lossless_material('vac', 1.0)
        mirror = Surface('mirror')
        mirror.set('reflect_specular', 1.0)
        mirror.set('reflect_diffuse', 0.0)
        mirror.set('absorb', 0.0)
        mirror.set('detect', 0.0)

        geo_obj = Geometry(vac)
        geo_obj.add_solid(Solid(box(200, 200, 10), vac, vac, surface=mirror), displacement=(0, 0, 105))
        geo = create_geometry_from_obj(geo_obj, update_bvh_cache=False)

        with Simulation(geo, seed=7) as sim:
            n = 1000
            pos = np.tile([0.0, 0.0, 0.0], (n, 1)).astype(np.float32)
            direction = np.tile([0.0, 0.0, 1.0], (n, 1)).astype(np.float32)
            phi = np.linspace(0, 2 * np.pi, n, endpoint=False).astype(np.float32)
            pol = np.column_stack([np.cos(phi), np.sin(phi), np.zeros(n, dtype=np.float32)])
            ph = Photons(pos=pos, dir=direction, pol=pol, wavelengths=np.full(n, 450.0, np.float32))

            end = next(sim.simulate([ph], keep_photons_end=True, max_steps=1)).photons_end
            self.assertEqual(np.count_nonzero((end.flags & NAN_ABORT) != 0), 0)
            self.assertTrue(np.all((end.flags & REFLECT_SPECULAR) != 0))
            self.assertTrue(np.allclose(end.dir, [0.0, 0.0, -1.0], atol=1e-5))
            # Transversality and unit length
            dots = np.sum(end.dir * end.pol, axis=1)
            self.assertTrue(np.allclose(dots, 0.0, atol=1e-5))
            self.assertTrue(np.allclose(np.linalg.norm(end.pol, axis=1), 1.0, atol=1e-5))

    def test_virtual_boundary_preserves_coherent_polarization(self):
        """A virtual boundary (n1 == n2) at oblique incidence must not collapse 45-deg polarization."""
        vac1 = _lossless_material('vac1', 1.0)
        vac2 = _lossless_material('vac2', 1.0)
        geo_obj = Geometry(vac1)
        geo_obj.add_solid(Solid(box(400, 400, 50), vac2, vac1), displacement=(0, 0, 125))
        geo = create_geometry_from_obj(geo_obj, update_bvh_cache=False)

        with Simulation(geo, seed=11) as sim:
            n = 500
            theta = np.deg2rad(35.0)
            d = np.array([np.sin(theta), 0.0, np.cos(theta)], dtype=np.float32)
            s_vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            p_vec = np.cross(s_vec, d)
            pol_45 = (s_vec + p_vec) / np.sqrt(2.0)

            ph = Photons(
                pos=np.tile([0.0, 0.0, 0.0], (n, 1)).astype(np.float32),
                dir=np.tile(d, (n, 1)).astype(np.float32),
                pol=np.tile(pol_45, (n, 1)).astype(np.float32),
                wavelengths=np.full(n, 450.0, np.float32),
            )
            end = next(sim.simulate([ph], keep_photons_end=True, max_steps=1)).photons_end
            self.assertEqual(np.count_nonzero((end.flags & NAN_ABORT) != 0), 0)
            self.assertEqual(np.count_nonzero((end.flags & REFLECT_SPECULAR) != 0), 0)
            self.assertTrue(np.allclose(end.pol, pol_45, atol=1e-5))

    def test_brewster_angle_and_tir(self):
        """At Brewster's angle, p-pol reflects 0% and 45-deg reflected light is pure s-pol; above critical angle TIR is 100%."""
        n_glass = 1.5
        vac = _lossless_material('vac', 1.0)
        glass = _lossless_material('glass', n_glass)

        geo_obj = Geometry(vac)
        geo_obj.add_solid(Solid(box(1000, 1000, 100), glass, vac), displacement=(0, 0, 150))
        geo = create_geometry_from_obj(geo_obj, update_bvh_cache=False)

        theta_b = np.arctan(n_glass)  # ~56.31 deg
        d_b = np.array([np.sin(theta_b), 0.0, np.cos(theta_b)], dtype=np.float32)
        s_vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        p_vec = np.cross(s_vec, d_b).astype(np.float32)
        pol_45 = ((s_vec + p_vec) / np.sqrt(2.0)).astype(np.float32)

        with Simulation(geo, seed=13) as sim:
            n = 20000
            # Pure p-pol at Brewster's angle -> 0% reflection
            ph_p = Photons(
                pos=np.tile([0.0, 0.0, 0.0], (n, 1)).astype(np.float32),
                dir=np.tile(d_b, (n, 1)).astype(np.float32),
                pol=np.tile(p_vec, (n, 1)).astype(np.float32),
                wavelengths=np.full(n, 450.0, np.float32),
            )
            end_p = next(sim.simulate([ph_p], keep_photons_end=True, max_steps=1)).photons_end
            self.assertEqual(np.count_nonzero((end_p.flags & REFLECT_SPECULAR) != 0), 0)

            # 45-deg pol at Brewster's angle -> reflected photons must be purely s-polarized
            ph_45 = Photons(
                pos=np.tile([0.0, 0.0, 0.0], (n, 1)).astype(np.float32),
                dir=np.tile(d_b, (n, 1)).astype(np.float32),
                pol=np.tile(pol_45, (n, 1)).astype(np.float32),
                wavelengths=np.full(n, 450.0, np.float32),
            )
            end_45 = next(sim.simulate([ph_45], keep_photons_end=True, max_steps=1)).photons_end
            refl = (end_45.flags & REFLECT_SPECULAR) != 0
            self.assertGreater(np.count_nonzero(refl), 1000)
            self.assertTrue(np.allclose(np.abs(np.sum(end_45.pol[refl] * s_vec, axis=1)), 1.0, atol=1e-5))

            # TIR: photon inside glass (z=150) hitting boundary at z=200 at 50 deg (> 41.8 deg critical angle)
            theta_tir = np.deg2rad(50.0)
            d_tir = np.array([np.sin(theta_tir), 0.0, np.cos(theta_tir)], dtype=np.float32)
            ph_tir = Photons(
                pos=np.tile([0.0, 0.0, 150.0], (5000, 1)).astype(np.float32),
                dir=np.tile(d_tir, (5000, 1)).astype(np.float32),
                pol=np.tile(s_vec, (5000, 1)).astype(np.float32),
                wavelengths=np.full(5000, 450.0, np.float32),
            )
            end_tir = next(sim.simulate([ph_tir], keep_photons_end=True, max_steps=1)).photons_end
            self.assertEqual(np.count_nonzero((end_tir.flags & NAN_ABORT) != 0), 0)
            self.assertTrue(np.all((end_tir.flags & REFLECT_SPECULAR) != 0))
            self.assertTrue(np.allclose(end_tir.dir[:, 2], -np.cos(theta_tir), atol=1e-5))

    def test_group_velocity_in_dispersive_medium(self):
        """Transit time in a dispersive slab must follow group velocity v_g = c / (n - lambda * dn/dlambda)."""
        vac = _lossless_material('vac', 1.0)
        disp = Material('disp_glass')
        wl = np.array([300.0, 600.0], dtype=np.float32)
        dn_dl = -5e-4  # nm^-1
        n_vals = 1.5 + dn_dl * (wl - 450.0)
        disp.refractive_index = np.column_stack([wl, n_vals])
        disp.set('absorption_length', 1e12)
        disp.set('scattering_length', 1e12)

        det_surf = Surface('det')
        det_surf.set('detect', 1.0)

        det = Detector(vac)
        det.add_solid(Solid(box(200, 200, 100), disp, vac), displacement=(0, 0, 200))
        det.add_pmt(Solid(box(200, 200, 10), vac, vac, surface=det_surf), displacement=(0, 0, 405))
        geo = create_geometry_from_obj(det, update_bvh_cache=False)

        with Simulation(geo, seed=19) as sim:
            n = 1000
            ph = Photons(
                pos=np.tile([0.0, 0.0, 0.0], (n, 1)).astype(np.float32),
                dir=np.tile([0.0, 0.0, 1.0], (n, 1)).astype(np.float32),
                pol=np.tile([1.0, 0.0, 0.0], (n, 1)).astype(np.float32),
                wavelengths=np.full(n, 450.0, np.float32),
            )
            ev = next(sim.simulate([ph], keep_flat_hits=True, max_steps=10))
            n_group = 1.5 - 450.0 * dn_dl  # 1.725
            expected_t = (300.0 + 100.0 * n_group) / SPEED_OF_LIGHT
            measured_t = float(np.min(ev.flat_hits.t))
            self.assertAlmostEqual(measured_t, expected_t, delta=1e-3)

    def test_negative_daq_time_and_ncopies(self):
        """GPUDaq must order negative hit times correctly and GPUPhotons must support ncopies > 1."""
        vac = _lossless_material('vac', 1.0)
        det_surf = Surface('det')
        det_surf.set('detect', 1.0)

        det = Detector(vac)
        det.add_pmt(Solid(box(200, 200, 10), vac, vac, surface=det_surf), displacement=(0, 0, 105))
        geo = create_geometry_from_obj(det, update_bvh_cache=False)

        with Simulation(geo, seed=23) as sim:
            # Two photons hitting channel 0 at negative times: -50 + dt and -20 + dt
            ph = Photons(
                pos=np.array([[0, 0, 0], [0, 0, 0]], dtype=np.float32),
                dir=np.array([[0, 0, 1], [0, 0, 1]], dtype=np.float32),
                pol=np.array([[1, 0, 0], [1, 0, 0]], dtype=np.float32),
                t=np.array([-20.0, -50.0], dtype=np.float32),
                wavelengths=np.array([450.0, 450.0], dtype=np.float32),
            )
            ev = next(sim.simulate([ph], run_daq=True, max_steps=5))
            expected_t = -50.0 + 100.0 / SPEED_OF_LIGHT
            self.assertTrue(ev.channels.hit[0])
            self.assertAlmostEqual(float(ev.channels.t[0]), expected_t, delta=1e-3)

            # Verify GPUPhotons with ncopies > 1 allocates evidx properly
            gpu_ph = gpu.GPUPhotons(ph, ncopies=4)
            gpu_ph.propagate(sim.gpu_geometry, sim.rng_states, max_steps=5)
            out = gpu_ph.get()
            self.assertEqual(len(out), 8)
            self.assertTrue(np.all((out.flags & SURFACE_DETECT) != 0))

    def test_diffuse_lambertian_reflection(self):
        """Diffuse reflector must produce cosine-weighted hemisphere directions and orthogonal polarization."""
        vac = _lossless_material('vac', 1.0)
        diff = Surface('lambertian')
        diff.set('reflect_diffuse', 1.0)

        geo_obj = Geometry(vac)
        geo_obj.add_solid(Solid(box(200, 200, 10), vac, vac, surface=diff), displacement=(0, 0, 105))
        geo = create_geometry_from_obj(geo_obj, update_bvh_cache=False)

        with Simulation(geo, seed=29) as sim:
            n = 20000
            ph = Photons(
                pos=np.tile([0.0, 0.0, 0.0], (n, 1)).astype(np.float32),
                dir=np.tile([0.0, 0.0, 1.0], (n, 1)).astype(np.float32),
                pol=np.tile([1.0, 0.0, 0.0], (n, 1)).astype(np.float32),
                wavelengths=np.full(n, 450.0, np.float32),
            )
            end = next(sim.simulate([ph], keep_photons_end=True, max_steps=1)).photons_end
            self.assertEqual(np.count_nonzero((end.flags & NAN_ABORT) != 0), 0)
            self.assertTrue(np.all((end.flags & REFLECT_DIFFUSE) != 0))

            # Surface normal at z=100 facing source is (0, 0, -1), so cos(theta) = -dir.z in [0, 1]
            cos_theta = -end.dir[:, 2]
            self.assertTrue(np.all(cos_theta >= -1e-6))
            # Lambertian CDF: F(c) = c^2, mean = 2/3
            sorted_c = np.sort(np.clip(cos_theta, 0.0, 1.0))
            cdf = sorted_c ** 2
            ecdf_hi = np.arange(1, n + 1, dtype=np.float64) / n
            ecdf_lo = np.arange(0, n, dtype=np.float64) / n
            ks = max(np.max(np.abs(ecdf_hi - cdf)), np.max(np.abs(cdf - ecdf_lo)))
            self.assertLess(ks * np.sqrt(n), 1.95)

            # Polarization must remain unit-length and orthogonal to direction
            self.assertTrue(np.allclose(np.sum(end.dir * end.pol, axis=1), 0.0, atol=1e-5))
            self.assertTrue(np.allclose(np.linalg.norm(end.pol, axis=1), 1.0, atol=1e-5))

    def test_dichroic_surface_and_angle_boundary(self):
        """SURFACE_DICHROIC must interpolate angle/wavelength and handle incident_angle >= max(angles) without OOB."""
        vac = _lossless_material('vac', 1.0)
        wvl = np.array([300.0, 600.0], dtype=np.float32)
        angles = np.array([0.0, np.deg2rad(45.0)], dtype=np.float32)
        # At 0 deg: 100% transmit; at >=45 deg: 100% reflect
        reflect = np.array([
            np.column_stack([wvl, [0.0, 0.0]]),
            np.column_stack([wvl, [1.0, 1.0]]),
        ], dtype=np.float32)
        transmit = np.array([
            np.column_stack([wvl, [1.0, 1.0]]),
            np.column_stack([wvl, [0.0, 0.0]]),
        ], dtype=np.float32)

        dichroic = Surface('dichroic', model=3)  # SURFACE_DICHROIC
        dichroic.dichroic_props = DichroicProps(angles, reflect, transmit)

        geo_obj = Geometry(vac)
        geo_obj.add_solid(Solid(box(1000, 1000, 10), vac, vac, surface=dichroic), displacement=(0, 0, 105))
        geo = create_geometry_from_obj(geo_obj, update_bvh_cache=False)

        with Simulation(geo, seed=41) as sim:
            n = 2000
            # 1) Normal incidence (0 deg) -> 100% transmit
            ph0 = Photons(
                pos=np.tile([0.0, 0.0, 0.0], (n, 1)).astype(np.float32),
                dir=np.tile([0.0, 0.0, 1.0], (n, 1)).astype(np.float32),
                pol=np.tile([1.0, 0.0, 0.0], (n, 1)).astype(np.float32),
                wavelengths=np.full(n, 450.0, np.float32),
            )
            end0 = next(sim.simulate([ph0], keep_photons_end=True, max_steps=1)).photons_end
            self.assertEqual(np.count_nonzero((end0.flags & NAN_ABORT) != 0), 0)
            self.assertEqual(np.count_nonzero((end0.flags & REFLECT_SPECULAR) != 0), 0)

            # 2) Above max angle (60 deg > 45 deg) -> clamped to upper angle (100% reflect, no OOB crash)
            th = np.deg2rad(60.0)
            ph60 = Photons(
                pos=np.tile([0.0, 0.0, 0.0], (n, 1)).astype(np.float32),
                dir=np.tile([np.sin(th), 0.0, np.cos(th)], (n, 1)).astype(np.float32),
                pol=np.tile([0.0, 1.0, 0.0], (n, 1)).astype(np.float32),
                wavelengths=np.full(n, 450.0, np.float32),
            )
            end60 = next(sim.simulate([ph60], keep_photons_end=True, max_steps=1)).photons_end
            self.assertEqual(np.count_nonzero((end60.flags & NAN_ABORT) != 0), 0)
            self.assertTrue(np.all((end60.flags & REFLECT_SPECULAR) != 0))

            # 3) Midpoint angle (22.5 deg) -> ~50% reflect, ~50% transmit
            th_mid = np.deg2rad(22.5)
            ph_mid = Photons(
                pos=np.tile([0.0, 0.0, 0.0], (n, 1)).astype(np.float32),
                dir=np.tile([np.sin(th_mid), 0.0, np.cos(th_mid)], (n, 1)).astype(np.float32),
                pol=np.tile([0.0, 1.0, 0.0], (n, 1)).astype(np.float32),
                wavelengths=np.full(n, 450.0, np.float32),
            )
            end_mid = next(sim.simulate([ph_mid], keep_photons_end=True, max_steps=1)).photons_end
            refl_frac = np.count_nonzero((end_mid.flags & REFLECT_SPECULAR) != 0) / n
            self.assertAlmostEqual(refl_frac, 0.5, delta=0.04)

    def test_complex_thin_film_surface(self):
        """SURFACE_COMPLEX must handle thick absorbing films without expf overflow and weight detection by absorb*detect."""
        vac = _lossless_material('vac', 1.0)

        # Very thick absorbing metallic film (2*v*e >> 80) -> must not NaN, R = |(1-n2)/(1+n2)|^2
        thick_metal = Surface('thick_metal', model=1)  # SURFACE_COMPLEX
        thick_metal.set('eta', 2.0)
        thick_metal.set('k', 3.0)
        thick_metal.set('detect', 0.5)
        thick_metal.thickness = 10000.0  # 10 um >> skin depth
        thick_metal.transmissive = 1

        geo_obj = Geometry(vac)
        geo_obj.add_solid(Solid(box(200, 200, 10), vac, vac, surface=thick_metal), displacement=(0, 0, 105))
        geo = create_geometry_from_obj(geo_obj, update_bvh_cache=False)

        n = 10000
        ph = Photons(
            pos=np.tile([0.0, 0.0, 0.0], (n, 1)).astype(np.float32),
            dir=np.tile([0.0, 0.0, 1.0], (n, 1)).astype(np.float32),
            pol=np.tile([1.0, 0.0, 0.0], (n, 1)).astype(np.float32),
            wavelengths=np.full(n, 450.0, np.float32),
        )
        # Expected normal-incidence reflectance from semi-infinite medium n2 = 2 + 3i:
        # R = |(1 - (2+3i)) / (1 + (2+3i))|^2 = (1 + 9) / (9 + 9) = 10/18 = 5/9
        expected_r = 10.0 / 18.0
        expected_det = (1.0 - expected_r) * 0.5

        with Simulation(geo, seed=43) as sim:
            end = next(sim.simulate([ph], keep_photons_end=True, max_steps=1)).photons_end
            self.assertEqual(np.count_nonzero((end.flags & NAN_ABORT) != 0), 0)
            refl_frac = np.count_nonzero((end.flags & REFLECT_SPECULAR) != 0) / n
            det_frac = np.count_nonzero((end.flags & SURFACE_DETECT) != 0) / n
            self.assertAlmostEqual(refl_frac, expected_r, delta=0.025)
            self.assertAlmostEqual(det_frac, expected_det, delta=0.025)

            # Weighted mode: weight should equal absorb * detect = (1 - R) * 0.5
            gpu_ph = gpu.GPUPhotons(ph[:100])
            gpu_ph.propagate(sim.gpu_geometry, sim.rng_states, max_steps=1, use_weights=True)
            end_w = gpu_ph.get()
            self.assertTrue(np.all((end_w.flags & SURFACE_DETECT) != 0))
            self.assertTrue(np.allclose(end_w.weights, expected_det, atol=1e-4))

    def test_bulk_absorption_and_weighted_scattering(self):
        """Verify Beer-Lambert bulk absorption and unbiased scatter_first = +1 / -1 weights."""
        vac = _lossless_material('vac', 1.0)
        med = Material('absorber_scatterer')
        med.set('refractive_index', 1.0)
        med.set('absorption_length', 200.0)   # mm
        med.set('scattering_length', 1000.0)  # mm

        det_surf = Surface('det')
        det_surf.set('detect', 1.0)

        geo_obj = Geometry(med)
        geo_obj.add_solid(Solid(box(2000, 2000, 10), vac, med, surface=det_surf), displacement=(0, 0, 105))
        geo = create_geometry_from_obj(geo_obj, update_bvh_cache=False)

        n = 20000
        ph = Photons(
            pos=np.tile([0.0, 0.0, 0.0], (n, 1)).astype(np.float32),
            dir=np.tile([0.0, 0.0, 1.0], (n, 1)).astype(np.float32),
            pol=np.tile([1.0, 0.0, 0.0], (n, 1)).astype(np.float32),
            wavelengths=np.full(n, 450.0, np.float32),
        )
        # Path to detector is L = 100 mm
        expected_no_abs = np.exp(-100.0 / 200.0)
        expected_no_scat = np.exp(-100.0 / 1000.0)

        with Simulation(geo, seed=47) as sim:
            # 1) Unweighted: fraction reaching detector directly without absorption or scatter
            end = next(sim.simulate([ph], keep_photons_end=True, max_steps=1)).photons_end
            det_frac = np.count_nonzero((end.flags & SURFACE_DETECT) != 0) / n
            self.assertAlmostEqual(det_frac, expected_no_abs * expected_no_scat, delta=0.02)

            # 2) scatter_first = -1 with use_weights=True: 0 scatters, weight = exp(-L/L_abs) * exp(-L/L_scat)
            gpu_ns = gpu.GPUPhotons(ph[:1000])
            gpu_ns.propagate(sim.gpu_geometry, sim.rng_states, max_steps=1, use_weights=True, scatter_first=-1)
            end_ns = gpu_ns.get()
            self.assertEqual(np.count_nonzero((end_ns.flags & RAYLEIGH_SCATTER) != 0), 0)
            self.assertTrue(np.allclose(end_ns.weights, expected_no_abs * expected_no_scat, atol=1e-4))

            # 3) scatter_first = +1 with use_weights=True: 100% scatter within [0, L] with exact weight
            gpu_fs = gpu.GPUPhotons(ph[:5000])
            gpu_fs.propagate(sim.gpu_geometry, sim.rng_states, max_steps=1, use_weights=True, scatter_first=1)
            end_fs = gpu_fs.get()
            self.assertEqual(np.count_nonzero((end_fs.flags & NAN_ABORT) != 0), 0)
            self.assertTrue(np.all((end_fs.flags & RAYLEIGH_SCATTER) != 0))
            self.assertTrue(np.all((end_fs.pos[:, 2] >= 0.0) & (end_fs.pos[:, 2] <= 100.0 + 1e-4)))

    def test_axis_aligned_culling_and_bounds(self):
        """Axis-aligned rays must correctly hit/miss offset boxes, and boundary wavelengths must not OOB."""
        vac = _lossless_material('vac', 1.0)
        det_surf = Surface('det')
        det_surf.set('detect', 1.0)

        geo_obj = Geometry(vac)
        # Offset box spanning x=[100, 200], y=[100, 200], z=[100, 200]
        geo_obj.add_solid(Solid(box(100, 100, 100), vac, vac, surface=det_surf), displacement=(150, 150, 150))
        geo = create_geometry_from_obj(geo_obj, update_bvh_cache=False)

        with Simulation(geo, seed=53) as sim:
            # Rays along +z: first two hit the box (at exact min/max standard wavelengths), third misses in X/Y
            pos = np.array([
                [150.0, 150.0, 0.0],
                [199.9, 199.9, 0.0],  # near upper world boundary
                [0.0, 0.0, 0.0],      # misses box in X and Y
            ], dtype=np.float32)
            direction = np.tile([0.0, 0.0, 1.0], (3, 1)).astype(np.float32)
            pol = np.tile([1.0, 0.0, 0.0], (3, 1)).astype(np.float32)
            wavelengths = np.array([standard_wavelengths[0], standard_wavelengths[-1], 450.0], dtype=np.float32)

            end = next(sim.simulate([Photons(pos=pos, dir=direction, pol=pol, wavelengths=wavelengths)],
                                    keep_photons_end=True, max_steps=5)).photons_end
            self.assertEqual(np.count_nonzero((end.flags & NAN_ABORT) != 0), 0)
            self.assertTrue((end.flags[0] & SURFACE_DETECT) != 0)
            self.assertTrue((end.flags[1] & SURFACE_DETECT) != 0)
            self.assertTrue((end.flags[2] & NO_HIT) != 0)
