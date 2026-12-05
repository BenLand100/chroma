import unittest
import numpy as np

from chroma.detector import Detector
from chroma.event import (
    Photons,
    REFLECT_DIFFUSE,
    REFLECT_SPECULAR,
    SURFACE_DETECT,
    SURFACE_TRANSMIT,
)
from chroma.geometry import Material, Mesh, Solid, Surface
from chroma.loader import create_geometry_from_obj
from chroma.make import box
from chroma.sim import Simulation


def _lossless_mat(name, n=1.0):
    m = Material(name)
    m.set('refractive_index', n)
    m.set('absorption_length', 1e9)
    m.set('scattering_length', 1e9)
    return m


def _plane_mesh(half_x, half_y, z):
    verts = np.array([
        [-half_x, -half_y, z],
        [ half_x, -half_y, z],
        [ half_x,  half_y, z],
        [-half_x,  half_y, z],
    ], dtype=np.float32)
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return Mesh(verts, tris)


class TestAttributionAndReplay(unittest.TestCase):
    def _build_scene(self):
        vac = _lossless_mat('vac', 1.0)
        glass = _lossless_mat('glass', 1.7)  # ~6.7% Fresnel per face for clear ghosts

        mirror_surf = Surface('mirror')
        mirror_surf.set('reflect_specular', 1.0)

        baffle_surf = Surface('baffle')
        baffle_surf.set('reflect_diffuse', 1.0)

        det_surf = Surface('det')
        det_surf.set('detect', 1.0)

        det = Detector(vac)
        # Solid 0: mirror at z = 0 (for x in [-10, 10])
        mirror_id = det.add_solid(Solid(_plane_mesh(10.0, 10.0, 0.0), vac, vac, surface=mirror_surf))
        # Solid 1: glass slab at z in [20, 30]
        glass_id = det.add_solid(
            Solid(box(40.0, 40.0, 10.0), glass, vac),
            displacement=[0.0, 0.0, 25.0],
        )
        # Solid 2: diffuse baffle at x in [12, 32], z = 0
        baffle_id = det.add_solid(
            Solid(_plane_mesh(10.0, 10.0, 0.0), vac, vac, surface=baffle_surf),
            displacement=[22.0, 0.0, 0.0],
        )
        # Solid 3: detector plane at z = 50
        det.add_pmt(Solid(_plane_mesh(60.0, 60.0, 50.0), vac, vac, surface=det_surf))
        det_id = len(det.solids) - 1

        geo = create_geometry_from_obj(det, update_bvh_cache=False)

        nominal_masks = np.zeros(len(det.solids), dtype=np.uint32)
        nominal_masks[mirror_id] = REFLECT_SPECULAR
        nominal_masks[glass_id] = SURFACE_TRANSMIT
        nominal_masks[baffle_id] = 0  # mechanical baffle: never nominal
        nominal_masks[det_id] = SURFACE_DETECT

        return geo, nominal_masks, (mirror_id, glass_id, baffle_id, det_id)

    def test_direct_ghost_and_baffle_attribution_and_replay(self):
        geo, nominal_masks, (mirror_id, glass_id, baffle_id, det_id) = self._build_scene()

        rng = np.random.default_rng(7)
        n_mirror = 5000
        n_baffle = 2000
        n_total = n_mirror + n_baffle

        pos = np.zeros((n_total, 3), dtype=np.float32)
        # First n_mirror photons aimed at the mirror at z=0 (from z=10 going -z)
        pos[:n_mirror, 0] = rng.uniform(-5.0, 5.0, size=n_mirror)
        pos[:n_mirror, 1] = rng.uniform(-5.0, 5.0, size=n_mirror)
        pos[:n_mirror, 2] = 10.0
        # Next n_baffle photons aimed at the diffuse baffle at x=22, z=0
        pos[n_mirror:, 0] = rng.uniform(17.0, 27.0, size=n_baffle)
        pos[n_mirror:, 1] = rng.uniform(-5.0, 5.0, size=n_baffle)
        pos[n_mirror:, 2] = 10.0

        direction = np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float32), (n_total, 1))
        pol = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (n_total, 1))
        wavelengths = np.full(n_total, 550.0, dtype=np.float32)
        photons_beg = Photons(pos=pos, dir=direction, pol=pol, wavelengths=wavelengths)

        # Prefix with a small dummy event to also test non-zero photon_id_offset!
        dummy = Photons(
            pos=np.array([[0.0, 0.0, 10.0]], dtype=np.float32),
            dir=np.array([[0.0, 0.0, -1.0]], dtype=np.float32),
            pol=np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
            wavelengths=np.array([550.0], dtype=np.float32),
        )

        with Simulation(geo, seed=999) as sim:
            events = list(sim.simulate(
                [dummy, photons_beg],
                keep_photons_beg=True,
                keep_flat_hits=True,
                solid_nominal_masks=nominal_masks,
            ))
            ev = events[1]
            self.assertEqual(ev.photon_id_offset, 1)

            hits = ev.flat_hits
            attr = ev.flat_hits_attribution
            self.assertEqual(len(hits), len(attr))

            # 1) Direct photons: mirror -> glass_front -> glass_back -> detector
            direct_mask = attr.is_direct
            self.assertGreater(np.count_nonzero(direct_mask), 4000)
            self.assertTrue(np.all(attr.bounce_count[direct_mask] == 4))
            self.assertTrue(np.all(attr.stray_solid[direct_mask] == -1))
            # All direct photons follow the identical solid+event sequence -> single path_hash
            self.assertEqual(len(np.unique(attr.path_hash[direct_mask])), 1)

            # 2) Glass optical ghosts: originated on mirror beam, reflected inside/off glass slab
            ghost_mask = attr.is_indirect & (attr.stray_solid == glass_id) & (hits.index < n_mirror)
            self.assertGreater(np.count_nonzero(ghost_mask), 10)
            self.assertTrue(np.all(attr.stray_flags[ghost_mask] == REFLECT_SPECULAR))
            self.assertTrue(np.all(attr.bounce_count[ghost_mask] >= 6))
            # Ghost reflection positions must lie on the glass slab faces (z=20 or z=30)
            ghost_z = attr.stray_pos[ghost_mask, 2]
            self.assertTrue(np.all((np.abs(ghost_z - 20.0) < 1e-3) | (np.abs(ghost_z - 30.0) < 1e-3)))

            # 3) Mechanical diffuse baffle stray light
            baffle_mask = attr.is_indirect & (attr.stray_solid == baffle_id)
            self.assertGreater(np.count_nonzero(baffle_mask), 500)
            self.assertTrue(np.all(attr.stray_flags[baffle_mask] == REFLECT_DIFFUSE))
            # Baffle hit positions must lie on the baffle plane at z = 0, x in [12, 32]
            baffle_pos = attr.stray_pos[baffle_mask]
            self.assertTrue(np.all(np.abs(baffle_pos[:, 2]) < 1e-4))
            self.assertTrue(np.all((baffle_pos[:, 0] >= 12.0) & (baffle_pos[:, 0] <= 32.0)))

            # 4) Deterministic sparse track replay of diffuse baffle hits!
            sel = np.nonzero(baffle_mask)[0][:25]
            tracks = sim.replay_tracks(
                ev.photons_beg,
                hits.index[sel],
                photon_id_offset=ev.photon_id_offset,
            )
            self.assertEqual(len(tracks), len(sel))
            for k, trk in enumerate(tracks):
                idx = sel[k]
                # Track starts at photons_beg (step 0) + one point per boundary hit,
                # and ends bit-for-bit identical to the detected hit.
                self.assertEqual(len(trk), int(attr.bounce_count[idx]) + 1)
                np.testing.assert_array_equal(trk.pos[-1], hits.pos[idx])
                np.testing.assert_array_equal(trk.dir[-1], hits.dir[idx])
                self.assertEqual(trk.t[-1], hits.t[idx])
                self.assertEqual(int(trk.flags[-1]), int(hits.flags[idx]))

    def test_first_and_last_stray_solid_ghost_pair(self):
        """Verify first_stray_solid and stray_solid distinguish sensor->glass vs glass->glass ghosts."""
        vac = _lossless_mat('vac', 1.0)
        glass = _lossless_mat('glass', 1.7)

        det_surf = Surface('det_refl')
        det_surf.set('detect', 0.5)
        det_surf.set('reflect_specular', 0.5)

        det = Detector(vac)
        glass_id = det.add_solid(Solid(box(40.0, 40.0, 6.0), glass, vac), displacement=[0.0, 0.0, 10.0])
        det.add_pmt(Solid(_plane_mesh(20.0, 20.0, 25.0), vac, vac, surface=det_surf))
        det_id = len(det.solids) - 1
        geo = create_geometry_from_obj(det, update_bvh_cache=False)

        n_solids = max(glass_id, det_id) + 1
        nominal_masks = np.zeros(n_solids, dtype=np.uint32)
        nominal_masks[glass_id] = SURFACE_TRANSMIT
        nominal_masks[det_id] = SURFACE_DETECT

        n = 20000
        pos = np.tile(np.array([0.0, 0.0, 0.0], dtype=np.float32), (n, 1))
        dirs = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1))
        pols = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (n, 1))
        wls = np.full(n, 550.0, dtype=np.float32)

        with Simulation(geo, seed=999) as sim:
            ev = next(sim.simulate(
                [Photons(pos, dirs, pols, wls)],
                keep_flat_hits=True,
                record_attribution=True,
                solid_nominal_masks=nominal_masks,
            ))
            attr = ev.flat_hits_attribution
            # Direct hits have -1 for both first and last stray solid
            direct = attr.stray_count == 0
            self.assertGreater(np.count_nonzero(direct), 5000)
            self.assertTrue(np.all(attr.first_stray_solid[direct] == -1))
            self.assertTrue(np.all(attr.stray_solid[direct] == -1))

            # Sensor-to-glass ghosts: first_stray_solid == det_id, stray_solid == glass_id
            sensor_glass = (attr.first_stray_solid == det_id) & (attr.stray_solid == glass_id)
            self.assertGreater(np.count_nonzero(sensor_glass), 100)

            # Intra-glass ghosts: first_stray_solid == glass_id, stray_solid == glass_id
            glass_glass = (attr.first_stray_solid == glass_id) & (attr.stray_solid == glass_id)
            self.assertGreater(np.count_nonzero(glass_glass), 20)


if __name__ == '__main__':
    unittest.main()
