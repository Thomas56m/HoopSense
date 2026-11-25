"""Pruebas de la parte de validacion_cruzada.py que no necesita TensorFlow.
    python -m unittest training/test_validacion_cruzada.py -v
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import validacion_cruzada as V


class PruebasValidacion(unittest.TestCase):

    def test_pliegues_cubren_todo_sin_repetir(self):
        y = np.array([1] * 27 + [0] * 38)
        pl = V.pliegues_estratificados(y, 5, seed=0)
        todos = np.concatenate(pl)
        self.assertEqual(sorted(todos.tolist()), list(range(65)))
        for p in pl:                               # cada pliegue con 5 o 6 anotados
            self.assertIn(int(y[p].sum()), (5, 6))

    def test_auc(self):
        self.assertAlmostEqual(V.auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(V.auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)
        self.assertAlmostEqual(V.auc([0, 1], [0.5, 0.5]), 0.5)
        self.assertTrue(np.isnan(V.auc([1, 1], [0.2, 0.3])))


if __name__ == "__main__":
    unittest.main()
