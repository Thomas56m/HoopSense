"""Pruebas de training/evaluar.py (no necesitan TensorFlow).
    python -m unittest discover -s training -v
"""
import csv
import json
import math
import os
import random
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pc"))
import evaluar as EV                     # noqa: E402
import hoopsense_ref as ref              # noqa: E402
import make_placeholder_model as base    # noqa: E402
import sim                               # noqa: E402
import train_model as TM                 # noqa: E402


class PruebasMetricas(unittest.TestCase):

    def test_auc_perfecta_invertida_y_azar(self):
        y = [0, 0, 1, 1]
        self.assertEqual(EV.auc_roc(y, [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(EV.auc_roc(y, [0.9, 0.8, 0.2, 0.1]), 0.0)
        self.assertEqual(EV.auc_roc(y, [0.5, 0.5, 0.5, 0.5]), 0.5)

    def test_auc_caso_conocido(self):
        # pares (anotado, fallado): (0.8>0.3) (0.8>0.6) (0.4>0.3) (0.4<0.6) -> 3/4
        self.assertAlmostEqual(EV.auc_roc([1, 1, 0, 0], [0.8, 0.4, 0.3, 0.6]), 0.75)

    def test_auc_una_clase(self):
        self.assertTrue(math.isnan(EV.auc_roc([1, 1, 1], [0.2, 0.5, 0.9])))

    def test_confusion_y_f1(self):
        y = [1, 1, 1, 0, 0, 0, 0, 1]
        p = [0.9, 0.7, 0.2, 0.6, 0.1, 0.3, 0.4, 0.55]
        r = EV.evaluar(y, p)
        self.assertEqual(r["confusion"], {"VP": 3, "FP": 1, "FN": 1, "VN": 3})
        self.assertAlmostEqual(r["exactitud"], 6 / 8)
        self.assertAlmostEqual(r["f1_anotado"], 0.75)
        self.assertAlmostEqual(r["f1_macro"], 0.75)
        lo, hi = r["exactitud_ic95"]
        self.assertTrue(lo < 0.75 < hi)

    def test_umbral(self):
        r = EV.evaluar([1, 0], [0.6, 0.4], umbral=0.7)
        self.assertEqual(r["confusion"], {"VP": 0, "FP": 0, "FN": 1, "VN": 1})

    def test_wilson(self):
        lo, hi = EV.wilson(8, 10)
        self.assertAlmostEqual(lo, 0.490, places=3)
        self.assertAlmostEqual(hi, 0.943, places=3)

    def test_mayoritaria_usa_el_entrenamiento(self):
        p, c = EV.mayoritaria([1, 1, 1, 0], 3)
        self.assertEqual(c, 1)
        self.assertEqual(list(p), [1.0, 1.0, 1.0])

    def test_regresion_logistica_separable(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(100, 5, (40, 8)), rng.normal(130, 5, (40, 8))])
        y = np.array([0] * 40 + [1] * 40)
        rl = EV.RegresionLogistica().ajustar(X, y)
        self.assertGreater(EV.evaluar(y, rl.probabilidad(X))["exactitud"], 0.95)
        a = EV.RegresionLogistica().ajustar(X, y).probabilidad(X)
        self.assertTrue(np.allclose(a, rl.probabilidad(X)))          # determinista


def generar_serie(rng, n_tiros):
    """Cuadros de una serie simulada y la lista de anotados."""
    frames, anot = [], []
    for i in range(n_tiros):
        a = rng.random() < 0.5
        frames += sim.gen_shot(rng, a, idle_pre=rng.randint(10, 16))
        anot.append(int(a))
    return frames, anot


def escribir_serie(carpeta, serie, frames, anot):
    with open(os.path.join(carpeta, f"{serie}_cuadros.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cuadro", "codo", "rodilla", "tronco", "muneca", "balon_x", "balon_y"])
        for t, fr in enumerate(frames):
            w.writerow([t, *fr])
    tiros = EV.extraer(frames, ref.POST)
    with open(os.path.join(carpeta, f"{serie}_tiros.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tiro", "cuadro_salida", *TM.CARACTERISTICAS, "prob", "resultado", "posicion"])
        for k, (sal, feat) in enumerate(tiros):
            res = anot[k] if k != 2 else ""            # el tiro 3 queda sin etiqueta
            w.writerow([k + 1, sal, *feat, 50, res, "tiro_libre"])
    return tiros


class PruebasExtraccion(unittest.TestCase):

    def test_ventana_5_igual_a_la_referencia(self):
        rng = random.Random(3)
        frames, _ = generar_serie(rng, 12)
        m = ref.load_model() if os.path.exists(os.path.join(ref.HERE, "model.json")) else None
        nulo = {"H": 8, "w1": [[0] * 8] * 8, "b1": [0] * 8, "m1": 1, "s1": 1, "w2": [0] * 8,
                "b2": 0, "m2": 1, "s2": 1, "sigmoid": [0] * 256}
        esperado = [f for f, _ in ref.run(frames, m or nulo)]
        self.assertEqual([f for _, f in EV.extraer(frames, ref.POST)], esperado)

    def test_ventana_corta_mismas_salidas(self):
        rng = random.Random(4)
        frames, _ = generar_serie(rng, 8)
        s5 = [t for t, _ in EV.extraer(frames, 5)]
        s1 = [t for t, _ in EV.extraer(frames, 1)]
        self.assertEqual(s1, s5)
        # con 1 cuadro, el balón recorre menos que con 5
        f1 = [f[7] for _, f in EV.extraer(frames, 1)]
        f5 = [f[7] for _, f in EV.extraer(frames, 5)]
        self.assertTrue(all(a <= b for a, b in zip(f1, f5)))


class PruebasDeExtremoAExtremo(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        d = self.dir.name
        rng = random.Random(11)
        for serie in ("S01_serie01", "S02_serie01"):
            frames, anot = generar_serie(rng, 30)
            escribir_serie(d, serie, frames, anot)
        self.patron = os.path.join(d, "*_tiros.csv")
        # modelo pequeño entrenado con numpy (sin TensorFlow) y exportado igual que train_model.py
        Xs, ys = base.features(300, 5)
        W1, b1, W2, b2 = base.train(Xs, ys, epochs=400)
        self.m = base.quantize(W1, b1, W2, b2, Xs)
        self.ruta_m = os.path.join(d, "model.json")
        with open(self.ruta_m, "w") as f:
            json.dump(self.m, f)
        self.ruta_f = os.path.join(d, "modelo_float.json")
        with open(self.ruta_f, "w") as f:
            json.dump({"W1": W1.tolist(), "b1": b1.tolist(), "W2": W2.tolist(), "b2": float(b2),
                       "particion": {"seed": 0, "frac_prueba": 0.25, "tirador_prueba": None,
                                     "csv": self.patron},
                       "demo_mix": 0, "model_json": TM.huella(self.ruta_m)}, f)
        self.salida = os.path.join(d, "evaluacion")

    def tearDown(self):
        self.dir.cleanup()

    def test_misma_lectura_que_train_model(self):
        X, y, g, _, _ = EV.leer_tiros(self.patron)
        X2, y2, g2, _ = TM.leer_reales(self.patron)
        self.assertTrue(np.array_equal(X, X2) and np.array_equal(y, y2) and g == g2)

    def test_corre_y_guarda(self):
        EV.main(["--modelo-float", self.ruta_f, "--modelo-int8", self.ruta_m, "--salida", self.salida])
        with open(self.salida + ".json") as f:
            r = json.load(f)
        X, y, g, _, _ = EV.leer_tiros(self.patron)
        self.assertEqual(r["n_total"], len(y))                       # sin el tiro sin etiqueta
        self.assertEqual(r["n_prueba"], sum(1 for x in g if x == "S02"))   # prueba = último tirador
        for k in ("int8_firmware", "float32", "regresion_logistica", "clase_mayoritaria"):
            c = r["resultados"][k]["confusion"]
            self.assertEqual(sum(c.values()), r["n_prueba"])
        self.assertAlmostEqual(r["resultados"]["clase_mayoritaria"]["auc"], 0.5)
        self.assertEqual([v["cuadros"] for v in r["ventana"]], [1, 2, 3, 4, 5])
        # con 5 cuadros, el modelo desplegado da lo mismo que la evaluación principal
        self.assertAlmostEqual(r["ventana"][-1]["desplegado_int8"]["exactitud"],
                               r["resultados"]["int8_firmware"]["exactitud"])
        self.assertGreater(r["resultados"]["int8_firmware"]["exactitud"], 0.8)   # datos simulados
        self.assertTrue(os.path.exists(self.salida + ".md"))

    def test_sin_cuadros_omite_la_ventana(self):
        for ruta in os.listdir(self.dir.name):
            if ruta.endswith("_cuadros.csv"):
                os.remove(os.path.join(self.dir.name, ruta))
        EV.main(["--modelo-float", self.ruta_f, "--modelo-int8", self.ruta_m, "--salida", self.salida])
        with open(self.salida + ".json") as f:
            self.assertIsNone(json.load(f)["ventana"])

    def test_una_sola_clase_se_rechaza(self):
        for ruta in os.listdir(self.dir.name):
            if ruta.endswith("_tiros.csv"):
                p = os.path.join(self.dir.name, ruta)
                with open(p, newline="") as f:
                    filas = list(csv.reader(f))
                i = filas[0].index("resultado")
                for r in filas[1:]:
                    r[i] = "1"
                with open(p, "w", newline="") as f:
                    csv.writer(f).writerows(filas)
        with self.assertRaises(SystemExit):
            EV.main(["--modelo-float", self.ruta_f, "--modelo-int8", self.ruta_m, "--salida", self.salida])


if __name__ == "__main__":
    unittest.main()
