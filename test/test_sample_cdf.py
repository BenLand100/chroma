import pycuda.driver as cuda
from pycuda.compiler import SourceModule
from pycuda import gpuarray
import numpy as np
import os
from .unittest_find import unittest
import chroma

class TestSampling(unittest.TestCase):
    def setUp(self):
        self.context = chroma.gpu.create_cuda_context()
        current_directory = os.path.split(os.path.realpath(__file__))[0]
        from chroma.cuda import srcdir as source_directory
        source = open(current_directory + '/test_sample_cdf.cu').read()
        self.mod = SourceModule(source, options=['-I' + source_directory], no_extern_c=True, cache_dir=False)
        self.test_sample_cdf = self.mod.get_function('test_sample_cdf')

    def compare_sampling(self, cdf_x, cdf_y, reps=10):
        cdf_x_gpu = gpuarray.to_gpu(cdf_x.astype(np.float32))
        cdf_y_gpu = gpuarray.to_gpu(cdf_y.astype(np.float32))
        block = (128, 1, 1)
        grid = (128, 1)
        out_gpu = gpuarray.empty(shape=int(block[0] * grid[0]), dtype=np.float32)

        samples = []
        for i in range(reps):
            self.test_sample_cdf(np.int32(i),
                                 np.int32(len(cdf_x_gpu)),
                                 cdf_x_gpu, cdf_y_gpu, out_gpu, block=block, grid=grid)
            samples.append(out_gpu.get())

        samples = np.concatenate(samples)
        sorted_s = np.sort(samples)
        n = len(sorted_s)
        expected_cdf = np.interp(sorted_s, cdf_x, cdf_y)
        ecdf_hi = np.arange(1, n + 1, dtype=np.float64) / n
        ecdf_lo = np.arange(0, n, dtype=np.float64) / n
        ks_stat = max(np.max(np.abs(ecdf_hi - expected_cdf)), np.max(np.abs(expected_cdf - ecdf_lo)))
        return ks_stat * np.sqrt(n)

    def test_sampling(self):
        '''Verify that the CDF-based sampler on the GPU reproduces a binned
        Gaussian distribution'''
        cdf_x = np.linspace(-5.0, 5.0, 101)
        centers = 0.5 * (cdf_x[:-1] + cdf_x[1:])
        pdf = np.exp(-0.5 * centers ** 2) / np.sqrt(2.0 * np.pi)
        cdf_y = np.concatenate(([0.0], np.cumsum(pdf)))
        cdf_y /= cdf_y[-1]

        ks_scaled = self.compare_sampling(cdf_x, cdf_y, reps=20)
        # Critical value for p = 0.01 in 1-sample KS test is ~1.63
        self.assertLess(ks_scaled, 1.63)

    def tearDown(self):
        self.context.pop()
