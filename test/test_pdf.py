from .unittest_find import unittest
import numpy as np

import chroma.demo
from chroma.loader import create_geometry_from_obj
from chroma.event import Event, Photons
from chroma import gpu
from chroma.sim import Simulation
from chroma.sample import uniform_sphere
from chroma.transform import normalize


def _make_isotropic_events(nevents=10, nphotons=2000):
    events = []
    for i in range(nevents):
        pos = np.zeros((nphotons, 3), dtype=np.float32)
        direction = uniform_sphere(nphotons).astype(np.float32)
        pol = normalize(np.cross(uniform_sphere(nphotons), direction)).astype(np.float32)
        wavelengths = np.full(nphotons, 400.0, dtype=np.float32)
        t = np.zeros(nphotons, dtype=np.float32)
        events.append(Event(id=i, photons_beg=Photons(pos=pos, dir=direction, pol=pol, wavelengths=wavelengths, t=t)))
    return events


class TestPDF(unittest.TestCase):
    def setUp(self):
        self.detector = create_geometry_from_obj(chroma.demo.tiny(), update_bvh_cache=False)
        self.events = _make_isotropic_events(nevents=10, nphotons=2000)

    def testGPUPDF(self):
        '''Create a hit count and (q,t) PDF for synthetic events in demo.tiny'''
        context = gpu.create_cuda_context()
        try:
            gpu_geometry = gpu.GPUDetector(self.detector)

            nthreads_per_block, max_blocks = 64, 1024

            rng_states = gpu.get_rng_states(nthreads_per_block*max_blocks)

            gpu_daq = gpu.GPUDaq(gpu_geometry)
            gpu_pdf = gpu.GPUPDF()
            gpu_pdf.setup_pdf(self.detector.num_channels(), 100, (-0.5, 999.5), 10, (-0.5, 9.5))

            gpu_pdf.clear_pdf()

            for ev in self.events:
                gpu_photons = gpu.GPUPhotons(ev.photons_beg)
                gpu_photons.propagate(gpu_geometry, rng_states, nthreads_per_block,
                                      max_blocks)
                gpu_daq.begin_acquire()
                gpu_daq.acquire(gpu_photons, rng_states,
                                nthreads_per_block, max_blocks)
                gpu_channels = gpu_daq.end_acquire()
                gpu_pdf.add_hits_to_pdf(gpu_channels)

            hitcount, pdf = gpu_pdf.get_pdfs()
            self.assertTrue((hitcount > 0).any())
            self.assertTrue((pdf > 0).any())

            # Consistency checks
            for i, nhits in enumerate(hitcount):
                self.assertEqual(nhits, pdf[i].sum())
        finally:
            context.pop()

    def testSimPDF(self):
        sim = Simulation(self.detector, geant4_processes=0)

        hitcount, pdf = sim.create_pdf(self.events, 100, (-0.5, 999.5), 10, (-0.5, 9.5))

        self.assertTrue((hitcount > 0).any())
        self.assertTrue((pdf > 0).any())

        # Consistency checks
        for i, nhits in enumerate(hitcount):
            self.assertEqual(nhits, pdf[i].sum())
