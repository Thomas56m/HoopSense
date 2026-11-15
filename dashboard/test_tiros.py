"""Pruebas de carga de CSV, referencia y top 3 de |z|.
La última clase usa los CSV reales de dataset/features/ (se salta si no hay)."""
import csv
import math
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tiros as T
from tabla_hash import TablaHash

CAB = ["tiro", "cuadro_salida", "seg", "codo_carga", "codo_salida", "rodilla_min",
       "tronco", "muneca", "angulo_salida", "vel_x", "vel_y", "prob",
       "resultado", "posicion", "pct_esqueleto", "pct_balon_post", "avisos"]

FILAS = [  # feat: codo_carga, codo_salida, rodilla_min, tronco, muneca, angulo, vel_x, vel_y
    [1, 140, 4.7, 82, 168, 112, 131, 160, 52, 139, 141, 71, 1, "tiro_libre", 100, 100, ""],
    [2, 300, 10.0, 85, 170, 110, 130, 162, 50, 140, 142, 75, 1, "tiro_libre", 100, 100, ""],
    [3, 460, 15.3, 80, 166, 115, 132, 158, 54, 138, 140, 68, 1, "tiro_libre", 100, 80, ""],
    [4, 620, 20.7, 95, 150, 130, 140, 145, 40, 145, 135, 20, 0, "tiro_libre", 100, 100, "codo_salida"],
]


def escribir_csv(carpeta, nombre, filas):
    ruta = Path(carpeta) / f"{nombre}_tiros.csv"
    with open(ruta, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CAB)
        w.writerows(filas)
    return ruta


def top_por_fuerza_bruta(tiro, ref, k=3):
    zs = T.puntajes_z(tiro, ref)
    orden = sorted(range(len(zs)), key=lambda j: (-abs(zs[j][1]), j))
    return [zs[j][0] for j in orden[:k]]


class PruebasSinteticas(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.r1 = escribir_csv(self.dir.name, "S01_serie01", FILAS)
        self.r2 = escribir_csv(self.dir.name, "S02_serie01", FILAS[:2])

    def tearDown(self):
        self.dir.cleanup()

    def test_lee_e_indexa(self):
        tabla = T.indexar([self.r1, self.r2])
        self.assertEqual(len(tabla), 6)
        t = tabla["S01_serie01#4"]
        self.assertEqual(t.tirador, "S01")
        self.assertEqual(t.feat, [95, 150, 130, 140, 145, 40, 145, 135])
        self.assertEqual(t.resultado, 0)
        self.assertIn("S02_serie01#2", tabla)
        self.assertNotIn("S02_serie01#3", tabla)

    def test_reindexar_actualiza(self):
        tabla = T.indexar([self.r1])
        escribir_csv(self.dir.name, "S01_serie01", [[1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 50, 0, "x", 0, 0, ""]])
        T.indexar([self.r1], tabla)
        self.assertEqual(len(tabla), 4)                 # no duplica claves
        self.assertEqual(tabla["S01_serie01#1"].feat, [1, 2, 3, 4, 5, 6, 7, 8])

    def test_referencia_con_anotados(self):
        tabla = T.indexar([self.r1])
        refs = T.referencias_por_tirador(tabla)
        ref = refs["S01"]
        self.assertEqual(ref.n, 3)                      # el tiro 4 (fallado) no entra
        self.assertAlmostEqual(ref.media[0], (82 + 85 + 80) / 3)
        m = (82 + 85 + 80) / 3
        s = math.sqrt(((82 - m) ** 2 + (85 - m) ** 2 + (80 - m) ** 2) / 2)
        self.assertAlmostEqual(ref.desv[0], s)

    def test_top3_ordenado_y_correcto(self):
        tabla = T.indexar([self.r1])
        ref = T.referencias_por_tirador(tabla)["S01"]
        top = T.top_desviaciones(tabla["S01_serie01#4"], ref)
        self.assertEqual(len(top), 3)
        absz = [abs(z) for _, z, _, _ in top]
        self.assertEqual(absz, sorted(absz, reverse=True))
        self.assertEqual([n for n, *_ in top], top_por_fuerza_bruta(tabla["S01_serie01#4"], ref))

    def test_desviacion_cero(self):
        iguales = [f[:] for f in FILAS[:2]]
        iguales[1][3:11] = iguales[0][3:11]             # mismos 8 valores
        r = escribir_csv(self.dir.name, "S03_serie01", iguales)
        tabla = T.indexar([r])
        ref = T.referencias_por_tirador(tabla)["S03"]
        self.assertTrue(all(z == 0.0 for _, z in T.puntajes_z(tabla["S03_serie01#1"], ref)))

    def test_falta_columna(self):
        malo = Path(self.dir.name) / "malo_tiros.csv"
        malo.write_text("tiro,codo_carga\n1,80\n")
        with self.assertRaises(ValueError):
            T.leer_csv_tiros(malo)

    def test_pocos_tiros_de_referencia(self):
        with self.assertRaises(ValueError):
            T.Referencia.desde_tiros([])


CSV_REALES = sorted((HERE.parent / "dataset" / "features").glob("*_tiros.csv"))


@unittest.skipUnless(CSV_REALES, "no hay dataset/features/*_tiros.csv")
class PruebasConCSVReales(unittest.TestCase):

    def setUp(self):
        self.tabla = T.indexar(CSV_REALES)
        self.filas = []
        for r in CSV_REALES:
            serie = r.stem[:-len("_tiros")]
            with open(r, newline="", encoding="utf-8-sig") as f:
                for fila in csv.DictReader(f):     # solo para comparar en la prueba
                    self.filas.append((serie, fila))

    def test_todos_indexados_y_fieles_al_csv(self):
        self.assertEqual(len(self.tabla), len(self.filas))
        for serie, fila in self.filas:
            t = self.tabla[f"{serie}#{fila['tiro']}"]
            self.assertEqual(t.feat, [int(fila[c]) for c in T.CARACTERISTICAS])

    def test_valores_en_rango_de_byte(self):
        for _, t in self.tabla.pares():
            self.assertTrue(all(0 <= v <= 254 for v in t.feat), t.clave)

    def test_top3_de_cada_tiro(self):
        refs = T.referencias_por_tirador(self.tabla)
        if len(refs) == 0:
            self.skipTest("ningún tirador tiene 2 o más tiros anotados")
        probados = 0
        for _, t in self.tabla.pares():
            ref = refs.buscar(t.tirador)
            if ref is None:
                continue
            top = T.top_desviaciones(t, ref)
            nombres = [n for n, *_ in top]
            self.assertEqual(len(nombres), 3)
            self.assertEqual(len(set(nombres)), 3)
            absz = [abs(z) for _, z, _, _ in top]
            self.assertEqual(absz, sorted(absz, reverse=True))
            self.assertEqual(nombres, top_por_fuerza_bruta(t, ref))
            probados += 1
        self.assertGreater(probados, 0)


if __name__ == "__main__":
    unittest.main()
