import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from monticulo3 import MonticuloK


class PruebasMonticulo(unittest.TestCase):

    def test_menos_de_k(self):
        h = MonticuloK(3)
        h.insertar(1.5, "codo")
        h.insertar(0.2, "rodilla")
        self.assertEqual(len(h), 2)
        self.assertEqual(h.top(), [(1.5, "codo"), (0.2, "rodilla")])

    def test_se_queda_con_los_3_mayores_en_orden(self):
        h = MonticuloK(3)
        datos = [(0.4, "a"), (2.1, "b"), (0.9, "c"), (3.3, "d"), (0.1, "e"),
                 (1.7, "f"), (2.0, "g"), (0.0, "h")]
        for p, x in datos:
            h.insertar(p, x)
        self.assertEqual(len(h), 3)
        self.assertEqual(h.top(), [(3.3, "d"), (2.1, "b"), (2.0, "g")])
        self.assertEqual(h.minimo(), (2.0, "g"))

    def test_rechaza_los_menores(self):
        h = MonticuloK(3)
        for p in (5, 6, 7):
            h.insertar(p, p)
        self.assertFalse(h.insertar(1, 1))
        self.assertTrue(h.insertar(8, 8))
        self.assertEqual([p for p, _ in h.top()], [8, 7, 6])

    def test_empates_gana_el_primero(self):
        h = MonticuloK(3)
        for nombre in ("primero", "segundo", "tercero", "cuarto"):
            h.insertar(1.0, nombre)
        self.assertEqual([x for _, x in h.top()], ["primero", "segundo", "tercero"])

    def test_top_no_modifica(self):
        h = MonticuloK(3)
        for p in (4, 1, 3, 2):
            h.insertar(p, p)
        a = h.top()
        self.assertEqual(h.top(), a)
        self.assertEqual(len(h), 3)

    def test_vacio(self):
        h = MonticuloK(3)
        self.assertEqual(h.top(), [])
        with self.assertRaises(IndexError):
            h.minimo()
        with self.assertRaises(IndexError):
            h.extraer_minimo()

    def test_k_invalido(self):
        with self.assertRaises(ValueError):
            MonticuloK(0)

    def test_aleatorio_contra_ordenar(self):
        rng = random.Random(7)
        for _ in range(500):
            k = rng.randint(1, 5)
            vals = [round(rng.uniform(0, 4), 1) for _ in range(rng.randint(0, 20))]
            h = MonticuloK(k)
            for i, v in enumerate(vals):
                h.insertar(v, i)
                self.assertTrue(h.es_monticulo())
                self.assertLessEqual(len(h), k)
            esperado = sorted(enumerate(vals), key=lambda p: (-p[1], p[0]))[:k]
            self.assertEqual(h.top(), [(v, i) for i, v in esperado])


if __name__ == "__main__":
    unittest.main()
