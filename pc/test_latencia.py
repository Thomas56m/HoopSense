"""Pruebas de pc/analizar_latencia.py sin hardware.
    python -m unittest pc/test_latencia.py -v
"""
import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analizar_latencia as AL


class PruebasLectura(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.dir.cleanup()

    def escribir(self, nombre, texto):
        ruta = os.path.join(self.dir.name, nombre)
        with open(ruta, "w") as f:
            f.write(texto)
        return ruta

    def test_formato_send_file(self):
        r = self.escribir("resp01.csv", "R,73,82,168,112,131,160,52,139,141,912\n"
                                        "R,20,95,150,130,140,145,40,145,135,908\n\n")
        self.assertEqual(AL.leer_latencias(r), [912.0, 908.0])

    def test_csv_con_encabezado(self):
        r = self.escribir("lat.csv", "tiro,prob,Latencia_US\n1,50,900\n2,60,904\n3,70,x\n")
        self.assertEqual(AL.leer_latencias(r), [900.0, 904.0])

    def test_columna_dt(self):
        r = self.escribir("lat2.csv", "dt,otra\n800,1\n")
        self.assertEqual(AL.leer_latencias(r), [800.0])

    def test_sin_columna(self):
        r = self.escribir("malo.csv", "a,b\n1,2\n")
        with self.assertRaises(ValueError):
            AL.leer_latencias(r)

    def test_vacio(self):
        self.assertEqual(AL.leer_latencias(self.escribir("v.csv", "")), [])

    def test_buscar_archivos_sin_repetir(self):
        a = self.escribir("resp01.csv", "R,1,1,1,1,1,1,1,1,1,900\n")
        self.escribir("resp02.csv", "R,1,1,1,1,1,1,1,1,1,904\n")
        rutas = AL.buscar_archivos([os.path.join(self.dir.name, "resp*.csv"), a])
        self.assertEqual([os.path.basename(r) for r in rutas], ["resp01.csv", "resp02.csv"])


class PruebasEstadistica(unittest.TestCase):

    def test_percentiles_como_numpy(self):
        xs = [15, 20, 35, 40, 50]
        self.assertAlmostEqual(AL.percentil(xs, 50), 35)
        self.assertAlmostEqual(AL.percentil(xs, 40), 29)        # numpy.percentile(xs, 40) = 29.0
        self.assertAlmostEqual(AL.percentil(xs, 95), 48)
        self.assertAlmostEqual(AL.percentil(xs, 0), 15)
        self.assertAlmostEqual(AL.percentil(xs, 100), 50)
        self.assertAlmostEqual(AL.percentil(list(range(1, 101)), 99), 99.01)
        self.assertTrue(math.isnan(AL.percentil([], 50)))

    def test_percentil_no_depende_del_orden(self):
        self.assertEqual(AL.percentil([5, 1, 3], 50), AL.percentil([1, 3, 5], 50))

    def test_estadisticas(self):
        e = AL.estadisticas([2, 4, 4, 4, 5, 5, 7, 9])
        self.assertEqual(e["n"], 8)
        self.assertAlmostEqual(e["media"], 5.0)
        self.assertAlmostEqual(e["desv"], math.sqrt(32 / 7))
        self.assertEqual((e["min"], e["max"]), (2, 9))
        self.assertAlmostEqual(e["ms"]["media"], 0.005)
        self.assertEqual(AL.estadisticas([])["n"], 0)
        self.assertEqual(AL.estadisticas([7])["desv"], 0.0)

    def test_presupuesto(self):
        e = AL.estadisticas([1000, 2000, 40000], presupuesto=AL.PRESUPUESTO_US)
        self.assertAlmostEqual(AL.PRESUPUESTO_US, 33333.333, places=2)
        self.assertEqual(e["sobre_presupuesto"], 1)
        self.assertAlmostEqual(e["margen_us_max"], AL.PRESUPUESTO_US - 40000)
        self.assertAlmostEqual(e["uso_presupuesto_max"], 1.2)

    def test_global_junta_las_series(self):
        res = AL.analizar([("a", [1, 2, 3]), ("b", [10, 20]), ("vacia", [])])
        self.assertEqual(list(res["series"].keys()), ["a", "b"])
        self.assertEqual(res["global"]["n"], 5)
        self.assertAlmostEqual(res["global"]["media"], 36 / 5)
        self.assertAlmostEqual(res["fps"], 30.0)


class PruebasSimulacionYSalida(unittest.TestCase):

    def test_simulacion_determinista_y_cuantizada(self):
        a, b = AL.simular(semilla=4), AL.simular(semilla=4)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 3)
        self.assertTrue(all(x % 4 == 0 for _, xs in a for x in xs))
        self.assertTrue(all(800 < x < 1100 for _, xs in a for x in xs))

    def test_main_simulado_genera_todo(self):
        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, "logs", "lat")
            AL.main(["--simular", "--salida", base])
            for ext in (".md", ".json"):
                self.assertTrue(os.path.exists(base + ext))
            with open(base + ".md", encoding="utf-8") as f:
                md = f.read()
            self.assertIn("**Global**", md)
            self.assertIn("33 333", md)
            self.assertIn("simulado", md)
            with open(base + ".json") as f:
                j = json.load(f)
            self.assertEqual(j["global"]["n"], 600)
            self.assertEqual(j["global"]["sobre_presupuesto"], 0)
            try:
                import matplotlib  # noqa: F401
                self.assertTrue(os.path.exists(base + ".png"))
            except ImportError:
                pass

    def test_main_con_archivos(self):
        with tempfile.TemporaryDirectory() as d:
            r1 = os.path.join(d, "resp01.csv")
            with open(r1, "w") as f:
                f.write("".join(f"R,50,1,2,3,4,5,6,7,8,{900 + 4 * (i % 5)}\n" for i in range(10)))
            base = os.path.join(d, "out")
            AL.main([r1, "--salida", base, "--sin-grafica"])
            with open(base + ".json") as f:
                j = json.load(f)
            self.assertEqual(j["series"]["resp01"]["n"], 10)
            self.assertAlmostEqual(j["global"]["media"], 908.0)
            self.assertFalse(os.path.exists(base + ".png"))

    def test_sin_archivos(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                AL.main([os.path.join(d, "no_existe_*.csv")])


if __name__ == "__main__":
    unittest.main()
