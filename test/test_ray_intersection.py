from .unittest_find import unittest
import chroma
import numpy as np
import os
from pycuda import gpuarray as ga

class TestRayIntersection(unittest.TestCase):
    def setUp(self):
        self.context = chroma.gpu.create_cuda_context()
        self.module = chroma.gpu.get_cu_module('mesh.h')
        self.gpu_funcs = chroma.gpu.GPUFuncs(self.module)
        cube = chroma.loader.create_geometry_from_obj(chroma.make.cube(size=1000.0), update_bvh_cache=False)
        self.box = chroma.gpu.GPUGeometry(cube)

        pos, dir = chroma.project.from_film()
        self.pos_gpu = ga.to_gpu(chroma.gpu.to_float3(pos))
        self.dir_gpu = ga.to_gpu(chroma.gpu.to_float3(dir))

        testdir = os.path.dirname(os.path.abspath(__file__))
        self.dx_standard = np.load(os.path.join(testdir,
                                                'data/ray_intersection.npy'))

    @unittest.skip('Ray data file needs to be updated')
    def test_intersection_distance(self):
        dx = ga.zeros(self.pos_gpu.size, dtype=np.float32)
        self.gpu_funcs.distance_to_mesh(np.int32(self.pos_gpu.size), self.pos_gpu, self.dir_gpu, self.box.gpudata, dx, block=(64,1,1), grid=(self.pos_gpu.size//64+1,1))

        self.assertTrue((dx.get() == self.dx_standard).all())

    def tearDown(self):
        self.context.pop()


class TestMeshWatertightAndCoplanar(unittest.TestCase):
    @staticmethod
    def _make_material(name, n=1.0):
        m = chroma.geometry.Material(name)
        m.set('refractive_index', n)
        m.set('absorption_length', 1e30)
        m.set('scattering_length', 1e30)
        return m

    @staticmethod
    def _make_surface(name, **props):
        s = chroma.geometry.Surface(name)
        for k, v in props.items():
            s.set(k, v)
        return s

    def test_watertight_shared_edge_no_leak(self):
        """Rays aimed directly at a shared diagonal edge between two triangles must not leak."""
        vac = self._make_material('vac', n=1.0)
        det_surf = self._make_surface('det', detect=1.0)

        verts = np.array([
            [0.0, 0.0, 500.0],
            [100.0, 0.0, 500.0],
            [100.0, 100.0, 500.0],
            [0.0, 100.0, 500.0],
        ], dtype=np.float64)
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
        mesh = chroma.geometry.Mesh(verts, tris, remove_duplicate_vertices=False)

        det = chroma.detector.Detector(vac)
        det.add_pmt(chroma.geometry.Solid(mesh, vac, vac, surface=det_surf))
        det = chroma.loader.create_geometry_from_obj(det, update_bvh_cache=False)

        rng = np.random.default_rng(7)
        n = 10000
        u = rng.uniform(1.0, 99.0, size=n)
        targets = np.stack([u, u, np.full(n, 500.0)], axis=1)
        origins = np.stack([
            rng.uniform(-200.0, 300.0, size=n),
            rng.uniform(-200.0, 300.0, size=n),
            rng.uniform(-500.0, 0.0, size=n),
        ], axis=1)
        dirs = targets - origins
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        pol = np.cross(dirs, np.array([0.0, 1.0, 0.0]))
        bad = np.linalg.norm(pol, axis=1) < 1e-3
        pol[bad] = np.cross(dirs[bad], np.array([1.0, 0.0, 0.0]))
        pol /= np.linalg.norm(pol, axis=1, keepdims=True)

        ph = chroma.event.Photons(origins, dirs, pol, np.full(n, 450.0, dtype=np.float32))
        with chroma.sim.Simulation(det, seed=7) as sim:
            ev = next(sim.simulate([ph], keep_photons_end=True, max_steps=5))

        detected = int(np.sum((ev.photons_end.flags & chroma.event.SURFACE_DETECT) != 0))
        self.assertEqual(detected, n, f'Watertight test leaked {n - detected}/{n} rays on shared edge')

    def test_coplanar_flush_faces_no_leak(self):
        """Photons exiting a solid whose face is flush with a mirror box wall must not leak out."""
        X0 = -2295.4148
        n = 20000

        def against_wall(mesh, axis):
            v = np.asarray(mesh.vertices, np.float64)[:, [axis, (axis + 1) % 3, (axis + 2) % 3]]
            v[:, 0] += X0 - v[:, 0].min()
            return chroma.geometry.Mesh(v, np.asarray(mesh.triangles), remove_duplicate_vertices=False)

        argon = self._make_material('argon', n=1.38)
        glass = self._make_material('glass', n=1.5)
        vac = self._make_material('vac', n=1.0)
        mirror = self._make_surface('mirror', reflect_specular=1.0)
        absorber = self._make_surface('absorber', absorb=1.0)

        geo = chroma.geometry.Geometry(vac)
        geo.add_solid(chroma.geometry.Solid(against_wall(chroma.make.box(600.0, 800.0, 800.0), 0),
                                            argon, vac, surface=mirror))
        tube = chroma.make.cylinder(50.0, 10.0, nsteps=32)
        length_axis = int(np.argmin(np.ptp(np.asarray(tube.vertices), axis=0)))
        geo.add_solid(chroma.geometry.Solid(against_wall(tube, length_axis), glass, argon))
        geo.add_solid(chroma.geometry.Solid(chroma.make.box(8000.0, 3000.0, 3000.0),
                                            vac, vac, surface=absorber))
        geo = chroma.loader.create_geometry_from_obj(geo, update_bvh_cache=False)

        rng = np.random.default_rng(5)
        r = 40.0 * np.sqrt(rng.random(n))
        phi = rng.uniform(0.0, 2.0 * np.pi, n)
        pos = np.stack([np.full(n, X0 + 5.0), r * np.cos(phi), r * np.sin(phi)], axis=1)
        d = rng.normal(size=(n, 3))
        d[:, 0] = -np.abs(d[:, 0])
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        keep = d[:, 0] < -0.2
        pos, d = pos[keep], d[keep]
        pol = np.cross(d, rng.normal(size=d.shape))
        pol /= np.linalg.norm(pol, axis=1, keepdims=True)

        ph = chroma.event.Photons(pos, d, pol, np.full(len(d), 400.0, dtype=np.float32))
        with chroma.sim.Simulation(geo, seed=5) as sim:
            ev = next(sim.simulate([ph], keep_photons_end=True, keep_hits=False,
                                   keep_flat_hits=False, max_steps=20))

        escaped = int(np.sum(ev.photons_end.pos[:, 0] < X0 - 1e-3))
        aborted = int(np.sum((ev.photons_end.flags & chroma.event.NAN_ABORT) != 0))
        self.assertGreater(len(d), 10000)
        self.assertEqual(aborted, 0)
        self.assertEqual(escaped, 0, f'{escaped}/{len(d)} photons leaked through coplanar wall')
