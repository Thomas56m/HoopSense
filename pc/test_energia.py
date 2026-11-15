"""Pruebas de pc/medir_energia.py sin hardware.
    python -m unittest pc/test_energia.py -v
"""
import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import medir_energia as ME


def reloj_falso(paso=0.15):
    t = [0.0]

    def r():
        t[0] += paso
        return t[0]
    return r


class PruebasParseo(unittest.TestCase):

    def test_linea_valida(self):
        m = ME.parsear("P,INFER,9012,19.53,176.01,812\r\n")
        self.assertEqual(m, {"modo": "INFER", "mV": 9012.0, "mA": 19.53, "mW": 176.01, "us": 812.0})

    def test_lineas_invalidas(self):
        for l in ("# ciclo 0", "", "P,OTRO,1,2,3,4", "P,INFER,1,2,3", "P,INFER,a,2,3,4", "R,50,1,2"):
            self.assertIsNone(ME.parsear(l), l)

    def test_corriente_negativa(self):
        self.assertEqual(ME.parsear("P,REPOSO,5000,-0.05,-0.25,0")["mA"], -0.05)


class PruebasRecoleccion(unittest.TestCase):

    def test_descarta_la_transicion(self):
        lineas = ["P,REPOSO,9000,99.00,891.00,0",          # transición: se descarta
                  "P,REPOSO,9000,14.00,126.00,0",
                  "P,INFER,9000,99.00,891.00,800",         # transición: se descarta
                  "P,INFER,9000,20.00,180.00,800"]
        m = ME.recolectar(lineas, descartar=1, reloj=reloj_falso())
        self.assertEqual([x["mA"] for x in m], [14.0, 20.0])

    def test_sin_descartar(self):
        lineas = ["P,REPOSO,9000,99.00,891.00,0", "P,REPOSO,9000,14.00,126.00,0"]
        self.assertEqual(len(ME.recolectar(lineas, descartar=0, reloj=reloj_falso())), 2)

    def test_corta_por_muestras(self):
        m = ME.recolectar(ME.lineas_simuladas(), muestras=50, reloj=reloj_falso())
        self.assertEqual(len(m), 50)

    def test_corta_por_tiempo(self):
        m = ME.recolectar(ME.lineas_simuladas(), segundos=3.0, reloj=reloj_falso(0.15))
        self.assertLessEqual(len(m), 20)
        self.assertGreater(len(m), 10)

    def test_ignora_basura(self):
        lineas = ["# hola", "garbage", "P,REPOSO,9000,14.00,126.00,0", "P,REPOSO,9000,14.00,126.00,0"]
        self.assertEqual(len(ME.recolectar(lineas, descartar=1, reloj=reloj_falso())), 1)


class PruebasCalculo(unittest.TestCase):

    def muestras(self, reposo, infer, us):
        out = [{"modo": "REPOSO", "mV": 9000.0, "mA": a, "mW": 9 * a, "us": 0.0} for a in reposo]
        out += [{"modo": "INFER", "mV": 9000.0, "mA": a, "mW": 9 * a, "us": u} for a, u in zip(infer, us)]
        return out

    def test_media_y_desviacion(self):
        m, s = ME.media_desv([2, 4, 4, 4, 5, 5, 7, 9])
        self.assertAlmostEqual(m, 5.0)
        self.assertAlmostEqual(s, math.sqrt(32 / 7))          # muestral (n-1)
        self.assertEqual(ME.media_desv([3.0]), (3.0, 0.0))
        self.assertTrue(math.isnan(ME.media_desv([])[0]))

    def test_energia_exacta(self):
        # reposo 14 mA x 9 V = 126 mW; inferencia 20 mA x 9 V = 180 mW; 800 us por inferencia
        r = ME.resumir(self.muestras([14, 14, 14], [20, 20, 20], [800, 800, 800]))
        self.assertAlmostEqual(r["modos"]["REPOSO"]["mW"][0], 126.0)
        self.assertAlmostEqual(r["modos"]["INFER"]["V"][0], 9.0)
        self.assertAlmostEqual(r["potencia_neta_mW"], 54.0)
        self.assertAlmostEqual(r["energia_total_uJ"], 180 * 800 / 1000)     # 144 uJ
        self.assertAlmostEqual(r["energia_neta_uJ"], 54 * 800 / 1000)       # 43,2 uJ
        self.assertAlmostEqual(r["inferencias_por_s"], 1250.0)
        self.assertAlmostEqual(r["potencia_neta_ee_mW"], 0.0)

    def test_unidades(self):
        # 1 mW durante 1000 us = 1 uJ
        r = ME.resumir([{"modo": "REPOSO", "mV": 1000.0, "mA": 0.0, "mW": 0.0, "us": 0.0},
                        {"modo": "INFER", "mV": 1000.0, "mA": 1.0, "mW": 1.0, "us": 1000.0}])
        self.assertAlmostEqual(r["energia_total_uJ"], 1.0)

    def test_error_estandar_de_la_diferencia(self):
        r = ME.resumir(self.muestras([13, 15], [19, 21], [800, 800]))
        s = math.sqrt(2) * 9                                # desv. de [117, 135] y de [171, 189]
        self.assertAlmostEqual(r["potencia_neta_ee_mW"], math.sqrt(s * s / 2 + s * s / 2))

    def test_simulacion_recupera_los_parametros(self):
        m = ME.recolectar(ME.lineas_simuladas(semilla=3, ma_reposo=14.2, ma_infer=19.6, us=812),
                          muestras=400, reloj=reloj_falso())
        r = ME.resumir(m)
        self.assertAlmostEqual(r["modos"]["REPOSO"]["mA"][0], 14.2, delta=0.05)
        self.assertAlmostEqual(r["modos"]["INFER"]["mA"][0], 19.6, delta=0.05)
        self.assertAlmostEqual(r["us_inferencia"][0], 812, delta=1)
        self.assertAlmostEqual(r["energia_total_uJ"], 9.0 * 19.6 * 812 / 1000, delta=0.5)
        self.assertLess(r["max_dif_mW_vs_VxI"], 0.01)
        self.assertEqual(ME.avisos(r), [])

    def test_simulacion_determinista(self):
        a = [next(g) for g in [ME.lineas_simuladas(7)] for _ in range(20)]
        g = ME.lineas_simuladas(7)
        self.assertEqual(a, [next(g) for _ in range(20)])

    def test_avisos(self):
        r = ME.resumir(self.muestras([0.1, 0.1], [0.1, 0.1], [800, 800]))
        texto = " ".join(ME.avisos(r))
        self.assertIn("pocas muestras", texto)
        self.assertIn("USB", texto)
        self.assertIn("ruido", texto)


class PruebasSalida(unittest.TestCase):

    def test_tabla_y_archivos(self):
        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, "sub", "energia_prueba")
            ME.main(["--simular", "--muestras", "200", "--salida", base])
            for ext in (".csv", ".md", ".json"):
                self.assertTrue(os.path.exists(base + ext), ext)
            md = open(base + ".md", encoding="utf-8").read()
            self.assertIn("| Reposo (CPU en idle) |", md)
            self.assertIn("µJ", md)
            self.assertIn("simulado", md)
            with open(base + ".csv") as fh:
                self.assertEqual(fh.readline().strip(), "t,modo,mV,mA,mW,us")
                self.assertEqual(sum(1 for _ in fh), 200)
            with open(base + ".json") as fh:
                j = json.load(fh)
            self.assertGreater(j["energia_total_uJ"], j["energia_neta_uJ"])

    def test_tabla_con_nan(self):
        r = ME.resumir([{"modo": "REPOSO", "mV": 5000.0, "mA": 10.0, "mW": 50.0, "us": 0.0}])
        md = ME.tabla_md(r, "prueba")
        self.assertIn("—", md)                              # sin datos de INFER no revienta


if __name__ == "__main__":
    unittest.main()
