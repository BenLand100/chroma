from .unittest_find import unittest
import numpy as np

import chroma
import chroma.gpu
from chroma.bvh import BVH, SAHBVH, make_sah_bvh
from chroma.geometry import Mesh, Solid, Material, Surface
from chroma.detector import Detector
from chroma.event import Photons
from chroma.loader import create_geometry_from_obj
from chroma.sim import Simulation
from chroma.make import box, sphere, cylinder


def _validate_sah_bvh(bvh, mesh):
    tris = mesh.vertices[mesh.triangles]
    box_lo = np.min(tris, axis=1)
    box_hi = np.max(tris, axis=1)
    n_tri = len(mesh.triangles)

    assert isinstance(bvh, SAHBVH)
    assert len(bvh.tri_order) == n_tri
    assert np.array_equal(np.sort(bvh.tri_order), np.arange(n_tri, dtype=np.uint32))

    lower, upper, first, count = bvh.unpack()
    n = bvh.n_nodes
    assert lower.shape == (n, 3)
    assert upper.shape == (n, 3)

    # Traverse full tree from root 0 and verify coverage, bounds, and sibling adjacency
    visited = np.zeros(n, dtype=np.int32)
    covered = np.zeros(n_tri, dtype=np.int32)
    stack = [0]
    while stack:
        idx = stack.pop()
        assert 0 <= idx < n
        visited[idx] += 1
        c = int(count[idx])
        f = int(first[idx])
        if c > 0:
            assert 1 <= c <= bvh.leaf_size
            prims = bvh.tri_order[f:f + c]
            covered[f:f + c] += 1
            assert np.all(box_lo[prims] >= lower[idx] - 1e-6 * (1.0 + np.abs(lower[idx])))
            assert np.all(box_hi[prims] <= upper[idx] + 1e-6 * (1.0 + np.abs(upper[idx])))
        else:
            # Siblings (f, f + 1) must be valid and enclosed by parent bounds
            assert 0 < f and f + 1 < n
            for child in (f, f + 1):
                assert np.all(lower[child] >= lower[idx] - 1e-6 * (1.0 + np.abs(lower[idx])))
                assert np.all(upper[child] <= upper[idx] + 1e-6 * (1.0 + np.abs(upper[idx])))
            stack.append(f + 1)
            stack.append(f)

    assert np.all(visited == 1), 'every node must be reachable exactly once'
    assert np.all(covered == 1), 'every triangle must appear in exactly one leaf'


class TestSAHBVH(unittest.TestCase):
    def test_structural_invariants_and_leaf_sizes(self):
        mesh = sphere(radius=100.0, nsteps=16)
        for leaf_size in (1, 4, 8):
            bvh = make_sah_bvh(mesh, leaf_size=leaf_size)
            _validate_sah_bvh(bvh, mesh)

    def test_single_triangle_and_coincident_centroids(self):
        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        tris = np.array([[0, 1, 2]], dtype=np.uint32)
        m1 = Mesh(verts, tris, remove_duplicate_vertices=False)
        bvh1 = make_sah_bvh(m1, leaf_size=4)
        self.assertEqual(bvh1.n_nodes, 1)
        _validate_sah_bvh(bvh1, m1)

        # 12 coincident triangles sharing the same centroid (forces median fallback)
        tris_dup = np.tile(tris, (12, 1))
        m_dup = Mesh(verts, tris_dup, remove_duplicate_vertices=False)
        bvh_dup = make_sah_bvh(m_dup, leaf_size=2)
        _validate_sah_bvh(bvh_dup, m_dup)

    def test_loader_defaults_and_optional_methods(self):
        mesh = box(10.0, 10.0, 10.0)
        g_default = create_geometry_from_obj(mesh, update_bvh_cache=False, read_bvh_cache=False)
        self.assertIsInstance(g_default.bvh, SAHBVH)

        g_grid = create_geometry_from_obj(mesh, bvh_method='grid',
                                          update_bvh_cache=False, read_bvh_cache=False)
        self.assertIsInstance(g_grid.bvh, BVH)

        g_simple = create_geometry_from_obj(mesh, bvh_method='simple',
                                            update_bvh_cache=False, read_bvh_cache=False)
        self.assertIsInstance(g_simple.bvh, BVH)

        with self.assertRaises(ValueError):
            create_geometry_from_obj(mesh, bvh_method='nonexistent',
                                     update_bvh_cache=False, read_bvh_cache=False)

    @staticmethod
    def _build_mixed_scale_detector(bvh_method='sah', leaf_size=4):
        vac = Material('vac')
        vac.set('refractive_index', 1.0)
        vac.set('absorption_length', 1e30)
        vac.set('scattering_length', 1e30)

        glass = Material('glass')
        glass.set('refractive_index', 1.5)
        glass.set('absorption_length', 1e30)
        glass.set('scattering_length', 1e30)

        mirror = Surface('mirror')
        mirror.set('reflect_specular', 0.9)
        mirror.set('absorb', 0.1)

        det_surf = Surface('det')
        det_surf.set('detect', 1.0)

        det = Detector(vac)
        det.add_solid(Solid(box(500.0, 500.0, 600.0),
                            vac, vac, surface=mirror, color=0x334488ff))
        det.add_solid(Solid(sphere(radius=40.0, nsteps=16),
                            glass, vac, color=0x3388ff44),
                      displacement=(0.0, 0.0, 0.0))
        det.add_pmt(Solid(box(120.0, 120.0, 10.0),
                          vac, vac, surface=det_surf, color=0x33ff4444),
                    displacement=(0.0, 0.0, 220.0))
        return create_geometry_from_obj(
            det, bvh_method=bvh_method, leaf_size=leaf_size,
            update_bvh_cache=False, read_bvh_cache=False,
        )

    def test_simulation_parity_sah_vs_legacy_grid(self):
        rng = np.random.default_rng(12345)
        n = 4096
        pos = rng.uniform(-80.0, 80.0, size=(n, 3))
        pos[:, 2] = -180.0
        dirs = rng.normal(size=(n, 3))
        dirs[:, 2] = np.abs(dirs[:, 2]) + 0.5
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        pol = np.cross(dirs, np.array([1.0, 0.0, 0.0]))
        bad = np.linalg.norm(pol, axis=1) < 1e-3
        pol[bad] = np.cross(dirs[bad], np.array([0.0, 1.0, 0.0]))
        pol /= np.linalg.norm(pol, axis=1, keepdims=True)
        photons = Photons(pos=pos, dir=dirs, pol=pol,
                          wavelengths=np.full(n, 450.0))

        results = {}
        for key, method, ls in (
            ('sah4', 'sah', 4),
            ('sah1', 'sah', 1),
            ('grid', 'grid', 4),
        ):
            det = self._build_mixed_scale_detector(bvh_method=method, leaf_size=ls)
            with Simulation(det, seed=99) as sim:
                ev = next(sim.simulate([photons], keep_photons_end=True,
                                       keep_flat_hits=True, max_steps=30))
                results[key] = ev

        ref = results['grid'].photons_end
        for key in ('sah4', 'sah1'):
            cur = results[key].photons_end
            np.testing.assert_array_equal(cur.flags, ref.flags, err_msg=f'{key} flags mismatch')
            np.testing.assert_array_equal(cur.last_hit_triangles, ref.last_hit_triangles,
                                          err_msg=f'{key} last_hit_triangles mismatch')
            np.testing.assert_allclose(cur.pos, ref.pos, rtol=1e-5, atol=1e-4,
                                       err_msg=f'{key} pos mismatch')
            np.testing.assert_allclose(cur.t, ref.t, rtol=1e-5, atol=1e-5,
                                       err_msg=f'{key} t mismatch')
            self.assertEqual(len(results[key].flat_hits), len(results['grid'].flat_hits))

    def test_render_parity_sah_vs_legacy_grid(self):
        det_sah = self._build_mixed_scale_detector(bvh_method='sah')
        det_grid = self._build_mixed_scale_detector(bvh_method='grid')

        xs = np.linspace(-150.0, 150.0, 64)
        ys = np.linspace(-150.0, 150.0, 64)
        gx, gy = np.meshgrid(xs, ys)
        pos = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, -400.0)], axis=1)
        dirs = np.tile(np.array([[0.0, 0.0, 1.0]]), (gx.size, 1))

        ctx = chroma.gpu.create_cuda_context()
        try:
            gpu_sah = chroma.gpu.GPUGeometry(det_sah)
            gpu_grid = chroma.gpu.GPUGeometry(det_grid)
            rays = chroma.gpu.GPURays(pos, dirs)
            px_sah = rays.snapshot(gpu_sah)
            px_grid = rays.snapshot(gpu_grid)
            np.testing.assert_array_equal(px_sah, px_grid)
        finally:
            ctx.pop()
