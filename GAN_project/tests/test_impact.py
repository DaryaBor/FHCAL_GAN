import unittest
from types import SimpleNamespace

import numpy as np

from pipeline.impact import IMPACT_Z_CM, nominal_impact_points


class NominalImpactTests(unittest.TestCase):
    def setUp(self):
        self.geometry = SimpleNamespace(modules=[
            SimpleNamespace(module_id=8, x=0., y=30.),
            SimpleNamespace(module_id=16, x=30., y=0.),
            SimpleNamespace(module_id=19, x=-30., y=0.),
        ])

    def test_centers_all_modules(self):
        data = dict(TargetModule=[8, 16, 19], DX=[0, 0, 0], DY=[0, 0, 0])
        actual = nominal_impact_points(data, self.geometry, 3)
        np.testing.assert_allclose(actual, [
            [0, 30, IMPACT_Z_CM], [30, 0, IMPACT_Z_CM], [-30, 0, IMPACT_Z_CM]
        ], atol=1e-5)
        self.assertEqual(actual.dtype, np.float32)

    def test_angles_do_not_move_impact_and_offsets_are_applied(self):
        data = dict(TargetModule=[8, 8, 16, 19], DX=[0, 0, 6.5, -2],
                    DY=[0, 0, -1, 3], ThetaValue=[0, 10, 10, 5],
                    PhiValue=[0, 90, 0, 180],
                    ParticlePoint=[[0, 30, 0], [0, -5, 0], [1, 2, 0], [3, 4, 0]])
        result = nominal_impact_points(data, self.geometry, 4)
        np.testing.assert_allclose(result, [
            [0, 30, IMPACT_Z_CM], [0, 30, IMPACT_Z_CM],
            [36.5, -1, IMPACT_Z_CM], [-32, 3, IMPACT_Z_CM]
        ], atol=1e-5)

    def test_rejects_missing_metadata(self):
        with self.assertRaisesRegex(ValueError, 'require NPZ fields'):
            nominal_impact_points(dict(ParticlePoint=[[0, 0, 0]]), self.geometry, 1)

    def test_rejects_bad_metadata(self):
        for modules, dx, dy, n in [
            ([99], [0], [0], 1),
            ([8.5], [0], [0], 1),
            ([8], [np.nan], [0], 1),
            ([8], [0], [0, 1], 1),
        ]:
            with self.subTest(modules=modules, dx=dx, dy=dy):
                with self.assertRaises(ValueError):
                    nominal_impact_points(dict(TargetModule=modules, DX=dx, DY=dy),
                                          self.geometry, n)


if __name__ == '__main__':
    unittest.main()
