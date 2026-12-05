import unittest
import numpy as np

from chroma.detector import Detector
from chroma.event import REFLECT_SPECULAR, SURFACE_DETECT
from chroma.geometry import Material, Mesh, Solid, Surface
from chroma.gpu.sources import collimated_beam
from chroma.loader import create_geometry_from_obj
from chroma.sim import Simulation


def _make_lossless_material(name, n=1.0):
    m = Material(name)
    m.set('refractive_index', n)
    m.set('absorption_length', 1e9)
    m.set('scattering_length', 1e9)
    return m


def _make_paraboloid_mesh(radius, focal_length, n_rad=20, n_phi=64, smooth=True):
    """Build a parabolic dish z = r^2 / (4 f) with optional analytic vertex normals."""
    verts = [[0.0, 0.0, 0.0]]
    norms = [[0.0, 0.0, 1.0]]
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    radii = np.linspace(radius / n_rad, radius, n_rad)

    for r in radii:
        z = (r * r) / (4.0 * focal_length)
        for phi in phis:
            x = r * np.cos(phi)
            y = r * np.sin(phi)
            verts.append([x, y, z])
            # Surface f(x, y, z) = z - (x^2 + y^2)/(4f) = 0 -> grad = (-x/2f, -y/2f, 1)
            nx = -x / (2.0 * focal_length)
            ny = -y / (2.0 * focal_length)
            nz = 1.0
            inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
            norms.append([nx * inv, ny * inv, nz * inv])

    tris = []
    # Center fan
    for j in range(n_phi):
        j_next = (j + 1) % n_phi
        tris.append([0, 1 + j, 1 + j_next])

    # Concentric rings
    for i in range(n_rad - 1):
        base0 = 1 + i * n_phi
        base1 = 1 + (i + 1) * n_phi
        for j in range(n_phi):
            j_next = (j + 1) % n_phi
            v00 = base0 + j
            v01 = base0 + j_next
            v10 = base1 + j
            v11 = base1 + j_next
            tris.append([v00, v10, v11])
            tris.append([v00, v11, v01])

    verts = np.asarray(verts, dtype=np.float32)
    tris = np.asarray(tris, dtype=np.int32)
    norms = np.asarray(norms, dtype=np.float32)
    return Mesh(verts, tris, normals=norms if smooth else None)


def _make_detector_plane(half_size, z_pos):
    verts = np.array([
        [-half_size, -half_size, z_pos],
        [ half_size, -half_size, z_pos],
        [ half_size,  half_size, z_pos],
        [-half_size,  half_size, z_pos],
    ], dtype=np.float32)
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return Mesh(verts, tris)


def _make_plano_convex_lens(radius, R_curv, center_thickness, n_rad=18, n_phi=64, smooth=True):
    """Closed plano-convex lens: flat back at z=0, spherical front centered at (0,0,z_c).

    Outward normals point away from the lens interior:
    - flat face at z=0: (0, 0, -1)
    - spherical face at z > 0: (x, y, z - z_c) / R_curv
    - rim: flat geometric normals (stored as 0,0,0 in per-corner normals)
    """
    sag_edge = R_curv - np.sqrt(R_curv * R_curv - radius * radius)
    edge_thickness = center_thickness - sag_edge
    assert edge_thickness > 0.0
    z_c = center_thickness - R_curv

    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    radii = np.linspace(radius / n_rad, radius, n_rad)

    verts = []
    tris = []
    tri_norms = []

    # --- Spherical front cap (outward normal +z) ---
    front_center = 0
    verts.append([0.0, 0.0, center_thickness])
    front_vnorms = [[0.0, 0.0, 1.0]]
    for r in radii:
        z = z_c + np.sqrt(R_curv * R_curv - r * r)
        for phi in phis:
            x = r * np.cos(phi)
            y = r * np.sin(phi)
            verts.append([x, y, z])
            front_vnorms.append([x / R_curv, y / R_curv, (z - z_c) / R_curv])

    for j in range(n_phi):
        j_next = (j + 1) % n_phi
        t = [front_center, 1 + j, 1 + j_next]
        tris.append(t)
        tri_norms.append([front_vnorms[t[0]], front_vnorms[t[1]], front_vnorms[t[2]]])

    for i in range(n_rad - 1):
        b0 = 1 + i * n_phi
        b1 = 1 + (i + 1) * n_phi
        for j in range(n_phi):
            j_next = (j + 1) % n_phi
            for t in ([b0 + j, b1 + j, b1 + j_next], [b0 + j, b1 + j_next, b0 + j_next]):
                tris.append(t)
                tri_norms.append([front_vnorms[t[0]], front_vnorms[t[1]], front_vnorms[t[2]]])

    front_rim_start = 1 + (n_rad - 1) * n_phi

    # --- Flat back cap at z=0 (outward normal -z, use flat geometric fallback) ---
    back_center = len(verts)
    verts.append([0.0, 0.0, 0.0])
    back_rim_start = len(verts)
    for phi in phis:
        verts.append([radius * np.cos(phi), radius * np.sin(phi), 0.0])

    zero_tri = [[0.0, 0.0, 0.0]] * 3
    for j in range(n_phi):
        j_next = (j + 1) % n_phi
        tris.append([back_center, back_rim_start + j_next, back_rim_start + j])
        tri_norms.append(zero_tri)

    # --- Cylindrical rim (flat geometric fallback) ---
    for j in range(n_phi):
        j_next = (j + 1) % n_phi
        f0 = front_rim_start + j
        f1 = front_rim_start + j_next
        b0 = back_rim_start + j
        b1 = back_rim_start + j_next
        tris.append([b0, b1, f1])
        tri_norms.append(zero_tri)
        tris.append([b0, f1, f0])
        tri_norms.append(zero_tri)

    verts = np.asarray(verts, dtype=np.float32)
    tris = np.asarray(tris, dtype=np.int32)
    tri_norms = np.asarray(tri_norms, dtype=np.float32)
    return Mesh(verts, tris, normals=tri_norms if smooth else None)


class TestSmoothNormals(unittest.TestCase):
    def _run_paraboloid(self, smooth, rotation=None, displacement=None):
        vac = _make_lossless_material('vac', 1.0)
        mirror_surf = Surface('mirror')
        mirror_surf.set('reflect_specular', 1.0)
        det_surf = Surface('det')
        det_surf.set('detect', 1.0)

        f = 800.0
        radius = 100.0  # 200 mm f/4

        det = Detector(vac)
        mirror_mesh = _make_paraboloid_mesh(radius, f, n_rad=20, n_phi=64, smooth=smooth)
        det.add_solid(Solid(mirror_mesh, vac, vac, surface=mirror_surf),
                      rotation=rotation, displacement=displacement)

        # Place detector plane at z = f in local frame, transformed identically
        plane_mesh = _make_detector_plane(50.0, f)
        det.add_pmt(Solid(plane_mesh, vac, vac, surface=det_surf),
                    rotation=rotation, displacement=displacement)

        geo = create_geometry_from_obj(det, update_bvh_cache=False)

        # Collimated beam entering along -z in local frame
        local_origin = np.array([0.0, 0.0, f - 10.0], dtype=np.float64)
        local_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        if rotation is not None:
            R = np.asarray(rotation, dtype=np.float64)
            origin = R @ local_origin
            direction = R @ local_dir
        else:
            origin = local_origin
            direction = local_dir
        if displacement is not None:
            origin = origin + np.asarray(displacement, dtype=np.float64)

        with Simulation(geo, seed=12345) as sim:
            beam = collimated_beam(
                20000,
                origin=origin,
                direction=direction,
                radius=95.0,
                wavelength=550.0,
                seed=12345,
            )
            ev = next(sim.simulate([beam], keep_flat_hits=True))
            hits = ev.flat_hits
            self.assertGreater(len(hits.pos), 19000)

            # Transform hits back into local frame
            pos = hits.pos.astype(np.float64)
            if displacement is not None:
                pos = pos - np.asarray(displacement, dtype=np.float64)
            if rotation is not None:
                pos = pos @ np.asarray(rotation, dtype=np.float64)
            r_spot = np.sqrt(pos[:, 0] ** 2 + pos[:, 1] ** 2)
            return float(np.sqrt(np.mean(r_spot ** 2))), float(np.max(r_spot))

    def test_paraboloid_focus_smooth_vs_flat(self):
        rms_flat, max_flat = self._run_paraboloid(smooth=False)
        rms_smooth, max_smooth = self._run_paraboloid(smooth=True)

        # Flat facets on this coarse 20x64 f/4 dish blur to > 1 mm RMS
        self.assertGreater(rms_flat, 1.0)
        # Smooth vertex normals collapse the focus to < 0.01 mm (10 microns) RMS
        self.assertLess(rms_smooth, 0.01)
        self.assertLess(max_smooth, 0.03)

    def test_paraboloid_rotated_and_displaced(self):
        # 90 deg rotation around y-axis (local +z -> world +x) + translation
        R = np.array([[0.0, 0.0, 1.0],
                      [0.0, 1.0, 0.0],
                      [-1.0, 0.0, 0.0]], dtype=np.float32)
        disp = np.array([15.0, -25.0, 40.0], dtype=np.float32)
        rms_smooth, max_smooth = self._run_paraboloid(smooth=True, rotation=R, displacement=disp)
        self.assertLess(rms_smooth, 0.01)
        self.assertLess(max_smooth, 0.03)

    def test_plano_convex_lens_refraction(self):
        vac = _make_lossless_material('vac', 1.0)
        glass = _make_lossless_material('glass', 1.5)
        det_surf = Surface('det')
        det_surf.set('detect', 1.0)

        R_curv = 200.0
        t_c = 6.0
        # Paraxial back focal length from flat rear face (z=0):
        # Rays enter curved front from +z toward -z; thin-lens focus is at
        # z_focus = -(R / (n - 1) - t_c / n) = -(400 - 4) = -396 mm
        z_focus = -(R_curv / (1.5 - 1.0) - t_c / 1.5)

        def run_lens(smooth):
            det = Detector(vac)
            lens_mesh = _make_plano_convex_lens(
                radius=25.0, R_curv=R_curv, center_thickness=t_c,
                n_rad=16, n_phi=64, smooth=smooth,
            )
            det.add_solid(Solid(lens_mesh, glass, vac))
            det.add_pmt(Solid(_make_detector_plane(40.0, z_focus), vac, vac, surface=det_surf))
            geo = create_geometry_from_obj(det, update_bvh_cache=False)

            with Simulation(geo, seed=42) as sim:
                # Paraxial beam (radius 10 mm -> negligible spherical aberration)
                beam = collimated_beam(
                    10000,
                    origin=[0.0, 0.0, 30.0],
                    direction=[0.0, 0.0, -1.0],
                    radius=10.0,
                    wavelength=550.0,
                    seed=42,
                )
                ev = next(sim.simulate([beam], keep_flat_hits=True))
                hits = ev.flat_hits
                # Exclude internal Fresnel ghost reflections (double-bounced inside uncoated glass)
                direct = (hits.flags & REFLECT_SPECULAR) == 0
                self.assertGreater(np.count_nonzero(direct), 8000)
                pos = hits.pos[direct]
                r_spot = np.sqrt(pos[:, 0] ** 2 + pos[:, 1] ** 2)
                return float(np.sqrt(np.mean(r_spot ** 2)))

        rms_flat = run_lens(smooth=False)
        rms_smooth = run_lens(smooth=True)

        # Flat facets blur the lens focus to > 0.3 mm; smooth normals achieve < 0.02 mm
        self.assertGreater(rms_flat, 0.3)
        self.assertLess(rms_smooth, 0.02)
        self.assertLess(rms_smooth, rms_flat / 20.0)

    def test_curved_lens_no_seam_double_hits(self):
        """High-statistics transmission through a steep curved lens has zero seam double-hits."""
        vac = _make_lossless_material('vac', 1.0)
        glass = _make_lossless_material('glass', 1.62)
        det_surf = Surface('det')
        det_surf.set('detect', 1.0)

        det = Detector(vac)
        lens_mesh = _make_plano_convex_lens(
            radius=22.0, R_curv=45.0, center_thickness=9.0,
            n_rad=24, n_phi=96, smooth=True,
        )
        det.add_solid(Solid(lens_mesh, glass, vac))
        det.add_pmt(Solid(_make_detector_plane(60.0, -30.0), vac, vac, surface=det_surf))
        geo = create_geometry_from_obj(det, update_bvh_cache=False)

        with Simulation(geo, seed=777) as sim:
            beam = collimated_beam(
                100000,
                origin=[0.0, 0.0, 25.0],
                direction=[0.0, 0.0, -1.0],
                radius=20.0,
                wavelength=550.0,
                seed=777,
            )
            ev = next(sim.simulate([beam], keep_photons_end=True, record_attribution=True))
            end = ev.photons_end
            attr = ev.photons_attribution
            det_mask = (end.flags & SURFACE_DETECT) != 0
            direct_no_reflect = det_mask & ((end.flags & REFLECT_SPECULAR) == 0)
            self.assertGreater(np.count_nonzero(direct_no_reflect), 80000)
            # Every direct transmitted photon must have exactly 3 boundary interactions
            # (front entry + back exit + detector hit) with zero curved-seam double-hits.
            bounces = attr.bounce_count[direct_no_reflect]
            self.assertEqual(int(np.count_nonzero(bounces != 3)), 0)


if __name__ == '__main__':
    unittest.main()
