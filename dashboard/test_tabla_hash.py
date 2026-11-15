import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tabla_hash import TablaHash, fnv1a


def hash_constante(_):
    return 7          # todas las claves a la misma cubeta: colisión total


class PruebasTablaHash(unittest.TestCase):

    def test_insertar_y_buscar(self):
        t = TablaHash()
        self.assertTrue(t.insertar("S01_serie01#1", [95, 168]))
        self.assertEqual(t.buscar("S01_serie01#1"), [95, 168])
        self.assertEqual(len(t), 1)
        self.assertIn("S01_serie01#1", t)

    def test_clave_inexistente(self):
        t = TablaHash()
        self.assertIsNone(t.buscar("nada"))
        self.assertEqual(t.buscar("nada", -1), -1)
        self.assertNotIn("nada", t)
        with self.assertRaises(KeyError):
            t["nada"]
        with self.assertRaises(KeyError):
            t.borrar("nada")

    def test_actualizar_no_duplica(self):
        t = TablaHash()
        t.insertar("S01", "a")
        self.assertFalse(t.insertar("S01", "b"))
        self.assertEqual(t["S01"], "b")
        self.assertEqual(len(t), 1)

    def test_colisiones_en_la_misma_cubeta(self):
        t = TablaHash(capacidad=4, funcion_hash=hash_constante)
        for i in range(50):
            t.insertar(f"k{i}", i)
        self.assertEqual(len(t), 50)
        self.assertEqual(t.cadena_mas_larga(), 50)   # todas encadenadas en una sola
        for i in range(50):
            self.assertEqual(t[f"k{i}"], i)
        t.insertar("k10", "nuevo")                   # actualizar dentro de la cadena
        self.assertEqual(t["k10"], "nuevo")
        self.assertEqual(len(t), 50)

    def test_borrar_en_cadena(self):
        t = TablaHash(capacidad=4, funcion_hash=hash_constante)
        for i in range(10):
            t.insertar(i, i * 10)
        t.borrar(0)      # el primero de la cadena
        t.borrar(9)      # el último
        t.borrar(5)      # uno del medio
        self.assertEqual(len(t), 7)
        for i in (0, 5, 9):
            self.assertNotIn(i, t)
        for i in (1, 2, 3, 4, 6, 7, 8):
            self.assertEqual(t[i], i * 10)
        t.insertar(5, "otra vez")
        self.assertEqual(t[5], "otra vez")

    def test_crece_y_conserva_todo(self):
        t = TablaHash(capacidad=2)
        for i in range(1000):
            t.insertar(f"S{i:03d}", i)
        self.assertGreater(t.capacidad, 2)
        self.assertLessEqual(t.factor_carga(), TablaHash.CARGA_MAX)
        self.assertEqual(len(t), 1000)
        self.assertEqual(sorted(t.claves()), sorted(f"S{i:03d}" for i in range(1000)))
        self.assertTrue(all(t[f"S{i:03d}"] == i for i in range(1000)))

    def test_hash_determinista(self):
        # mismos valores en Mac y Windows (el hash() de Python no lo garantiza)
        self.assertEqual(fnv1a(""), 2166136261)
        self.assertEqual(fnv1a("a"), 0xE40C292C)
        self.assertEqual(fnv1a("S01_serie01#1"), fnv1a("S01_serie01#1"))

    def test_aleatorio_contra_modelo(self):
        """Mil operaciones al azar comparadas con una lista de pares simple."""
        rng = random.Random(42)
        t = TablaHash(capacidad=1)
        modelo = []                        # lista de [clave, valor], sin dict
        for _ in range(3000):
            k = rng.randrange(200)
            op = rng.random()
            pos = next((i for i, p in enumerate(modelo) if p[0] == k), None)
            if op < 0.6:
                t.insertar(k, op)
                if pos is None:
                    modelo.append([k, op])
                else:
                    modelo[pos][1] = op
            elif pos is not None:
                t.borrar(k)
                modelo.pop(pos)
            self.assertEqual(len(t), len(modelo))
        for k, v in modelo:
            self.assertEqual(t[k], v)


if __name__ == "__main__":
    unittest.main()
