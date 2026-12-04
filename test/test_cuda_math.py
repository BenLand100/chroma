from .unittest_find import unittest


class TestCudaMath(unittest.TestCase):
    def _run_module_tests(self, module):
        funcs = [getattr(module, name) for name in sorted(dir(module)) if name.startswith('test')]
        self.assertGreater(len(funcs), 0)
        for fn in funcs:
            fn()

    def test_linalg(self):
        from . import linalg_test
        self._run_module_tests(linalg_test)

    def test_matrix(self):
        from . import matrix_test
        self._run_module_tests(matrix_test)

    def test_rotate(self):
        from . import rotate_test
        self._run_module_tests(rotate_test)
