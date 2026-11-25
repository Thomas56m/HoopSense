"""Pruebas de kappa.py y de la parte sin ventana de etiquetar.py.
    python -m unittest pc/test_kappa.py -v      (o: python -m unittest discover -s pc -p "test_*.py")
"""
import csv
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import etiquetar as E
import kappa as K


def tabla_2x2(si_si, si_no, no_si, no_no):
    """Construye dos listas a partir de una tabla de contingencia (A en filas, B en columnas)."""
    a = ["1"] * (si_si + si_no) + ["0"] * (no_si + no_no)
    b = ["1"] * si_si + ["0"] * si_no + ["1"] * no_si + ["0"] * no_no
    return a, b


class PruebasKappa(unittest.TestCase):

    def test_acuerdo_perfecto(self):
        a = ["1", "0", "1", "1", "0", "x"]
        k, po, pe = K.kappa_cohen(a, list(a))
        self.assertAlmostEqual(k, 1.0)
        self.assertAlmostEqual(po, 1.0)

    def test_acuerdo_igual_al_azar(self):
        # cada uno marca la mitad 1 y la mitad 0, y coinciden justo en la mitad: po = pe = 0,5
        a, b = tabla_2x2(1, 1, 1, 1)
        k, po, pe = K.kappa_cohen(a, b)
        self.assertAlmostEqual(po, 0.5)
        self.assertAlmostEqual(pe, 0.5)
        self.assertAlmostEqual(k, 0.0)

    def test_azar_desbalanceado(self):
        # A dice 1 en el 80 %, B en el 50 %, de forma independiente: kappa = 0
        a, b = tabla_2x2(20, 20, 5, 5)
        self.assertAlmostEqual(K.kappa_cohen(a, b)[0], 0.0)

    def test_caso_parcial_conocido(self):
        # tabla clásica 20/5/10/15 (n = 50): po = 0,70, pe = 0,50, kappa = 0,40
        a, b = tabla_2x2(20, 5, 10, 15)
        k, po, pe = K.kappa_cohen(a, b)
        self.assertAlmostEqual(po, 0.70)
        self.assertAlmostEqual(pe, 0.50)
        self.assertAlmostEqual(k, 0.40)

    def test_caso_parcial_alto(self):
        # 10 tiros, un solo desacuerdo
        a = list("1101101001")
        b = list("1101101011")
        k, po, _ = K.kappa_cohen(a, b)
        self.assertAlmostEqual(po, 0.9)
        # A: 6 unos de 10, B: 7 de 10 -> pe = 0,6*0,7 + 0,4*0,3 = 0,54
        self.assertAlmostEqual(k, (0.9 - 0.54) / (1 - 0.54))

    def test_desacuerdo_total(self):
        a, b = tabla_2x2(0, 5, 5, 0)
        self.assertAlmostEqual(K.kappa_cohen(a, b)[0], -1.0)

    def test_tres_categorias(self):
        a = ["1", "1", "0", "0", "x", "x"]
        b = ["1", "1", "0", "1", "x", "0"]
        k, po, pe = K.kappa_cohen(a, b)
        self.assertAlmostEqual(po, 4 / 6)
        self.assertAlmostEqual(pe, (2 / 6) * (3 / 6) + (2 / 6) * (2 / 6) + (2 / 6) * (1 / 6))
        self.assertAlmostEqual(k, (po - pe) / (1 - pe))

    def test_simetrico(self):
        a, b = tabla_2x2(7, 2, 4, 9)
        self.assertAlmostEqual(K.kappa_cohen(a, b)[0], K.kappa_cohen(b, a)[0])

    def test_todo_igual_no_definido(self):
        # el caso de la primera serie: los dos ponen 1 en todos los tiros
        k, po, pe = K.kappa_cohen(["1"] * 10, ["1"] * 10)
        self.assertTrue(math.isnan(k))
        self.assertEqual((po, pe), (1.0, 1.0))
        self.assertEqual(K.interpretar(k), "no definido")

    def test_errores(self):
        with self.assertRaises(ValueError):
            K.kappa_cohen(["1"], ["1", "0"])
        with self.assertRaises(ValueError):
            K.kappa_cohen([], [])

    def test_interpretacion(self):
        self.assertEqual(K.interpretar(0.85), "casi perfecto")
        self.assertEqual(K.interpretar(0.65), "sustancial")
        self.assertEqual(K.interpretar(0.40), "aceptable")
        self.assertEqual(K.interpretar(-0.1), "peor que el azar")


def escribir_anotacion(ruta, anotador, resultados, ojos, sistema=None):
    sistema = sistema or [100 * (i + 1) for i in range(len(resultados))]
    with open(ruta, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=K.COLUMNAS)
        w.writeheader()
        for i, (r, o) in enumerate(zip(resultados, ojos)):
            w.writerow({"tiro": i + 1, "resultado": r,
                        "posicion": "falsa_deteccion" if r == "x" else "tiro_libre",
                        "cuadro_salida_sistema": sistema[i], "cuadro_salida_ojo": "" if o is None else o,
                        "anotador": anotador, "nota": ""})


class PruebasArchivos(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.raw = os.path.join(self.dir.name, "raw")
        os.makedirs(self.raw)
        self.ta = os.path.join(self.raw, "S01_serie01_thomas.csv")
        self.tb = os.path.join(self.raw, "S01_serie01_angel.csv")
        self.original = os.path.join(self.raw, "S01_serie01.csv")
        with open(self.original, "w") as f:
            f.write("tiro,resultado,posicion\n1,1,tiro_libre\n2,1,tiro_libre\n3,1,tiro_libre\n4,1,tiro_libre\n")

    def tearDown(self):
        self.dir.cleanup()

    def leer(self, ruta):
        with open(ruta, newline="") as f:
            return list(csv.DictReader(f))

    def test_ruta_final(self):
        self.assertEqual(K.ruta_final(self.ta), self.original)

    def test_consenso_con_preferencia_y_copia_del_original(self):
        escribir_anotacion(self.ta, "thomas", ["1", "0", "1", "x"], [101, 199, 302, None])
        escribir_anotacion(self.tb, "angel", ["1", "0", "0", "x"], [99, 201, 300, None])
        K.main([self.ta, self.tb, "--preferir", "thomas"])
        final = self.leer(self.original)
        self.assertEqual([r["resultado"] for r in final], ["1", "0", "1", ""])
        self.assertEqual(final[3]["posicion"], "falsa_deteccion")
        self.assertEqual([r["cuadro_salida_ojo"] for r in final], ["100", "200", "301", ""])
        self.assertIn("desacuerdo resuelto", final[2]["nota"])
        orig = self.leer(os.path.join(self.raw, "S01_serie01.orig.csv"))
        self.assertEqual([r["resultado"] for r in orig], ["1", "1", "1", "1"])   # el original intacto

    def test_la_copia_se_hace_una_sola_vez(self):
        escribir_anotacion(self.ta, "thomas", ["1", "0"], [100, 200])
        escribir_anotacion(self.tb, "angel", ["1", "0"], [100, 200])
        K.main([self.ta, self.tb])
        K.main([self.ta, self.tb])
        orig = self.leer(os.path.join(self.raw, "S01_serie01.orig.csv"))
        self.assertEqual(len(orig), 4)              # sigue siendo el de 4 tiros, no el consenso

    def test_sirve_para_vision_extract(self):
        # vision_extract.py lee 'resultado' por orden con csv.DictReader
        escribir_anotacion(self.ta, "thomas", ["0", "1"], [100, 200])
        escribir_anotacion(self.tb, "angel", ["0", "1"], [100, 200])
        K.main([self.ta, self.tb])
        final = self.leer(self.original)
        self.assertEqual(list(final[0].keys())[:3], ["tiro", "resultado", "posicion"])
        self.assertEqual([r["resultado"] for r in final], ["0", "1"])

    def test_tiros_distintos(self):
        escribir_anotacion(self.ta, "thomas", ["1", "0", "1"], [1, 2, 3])
        escribir_anotacion(self.tb, "angel", ["1", "0"], [1, 2])
        with self.assertRaises(ValueError):
            K.emparejar(K.leer_anotacion(self.ta), K.leer_anotacion(self.tb))

    def test_anotacion_incompleta(self):
        escribir_anotacion(self.ta, "thomas", ["1", ""], [1, None])
        with self.assertRaises(ValueError):
            K.leer_anotacion(self.ta)

    def test_estadisticas_de_cuadro(self):
        escribir_anotacion(self.ta, "thomas", ["1", "0", "1", "x"], [100, 205, 300, None],
                           sistema=[101, 200, 306, 400])
        escribir_anotacion(self.tb, "angel", ["1", "0", "1", "x"], [102, 205, 300, None],
                           sistema=[101, 200, 306, 400])
        est = K.estadisticas_cuadros(K.leer_anotacion(self.ta), K.leer_anotacion(self.tb))
        self.assertEqual(est["n"], 3)                   # la falsa detección no cuenta
        self.assertAlmostEqual(est["entre_anotadores"], 2 / 3)
        self.assertEqual(est["sistema_ok"], 1)          # solo el tiro 1 (101 vs 101); 200 vs 205 y 306 vs 300 no


class PruebasEtiquetar(unittest.TestCase):
    """Partes de etiquetar.py que no abren ventana."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.tiros = os.path.join(self.dir.name, "S01_serie01_tiros.csv")
        with open(self.tiros, "w") as f:
            f.write("tiro,cuadro_salida,seg\n1,140,4.7\n2,300,10.0\n3,460,15.3\n")
        self.salida = os.path.join(self.dir.name, "S01_serie01_thomas.csv")

    def tearDown(self):
        self.dir.cleanup()

    def test_serie_y_rutas(self):
        self.assertEqual(E.serie_de("dataset/control/S01_serie01_control.mp4"), "S01_serie01")
        self.assertEqual(E.ruta_salida("dataset/raw/S01_serie01.csv", "S01_serie01", "angel"),
                         os.path.join("dataset/raw", "S01_serie01_angel.csv"))

    def test_plantilla_no_copia_el_resultado_original(self):
        filas = E.plantilla(E.leer_salidas(self.tiros), ["tiro_libre", "media"], "thomas")
        self.assertEqual([r["cuadro_salida_sistema"] for r in filas], ["140", "300", "460"])
        self.assertEqual([r["resultado"] for r in filas], ["", "", ""])      # a ciegas
        self.assertEqual([r["posicion"] for r in filas], ["tiro_libre", "media", "tiro_libre"])

    def test_guardar_retomar_y_terminar(self):
        salidas = E.leer_salidas(self.tiros)
        filas = E.cargar_o_crear(self.salida, salidas, [], "thomas")
        E.aplicar(filas[0], "1", 141)
        E.aplicar(filas[1], "x", None)
        E.guardar(filas, self.salida)
        otra_vez = E.cargar_o_crear(self.salida, salidas, [], "thomas")
        self.assertEqual(E.primer_pendiente(otra_vez), 2)
        E.aplicar(otra_vez[2], "0", 460)
        E.guardar(otra_vez, self.salida)
        leidas = K.leer_anotacion(self.salida)             # kappa.py lo acepta tal cual
        self.assertEqual([r["resultado"] for r in leidas], ["1", "x", "0"])
        self.assertEqual(leidas[0]["cuadro_salida_ojo"], "141")

    def test_no_retoma_otra_corrida(self):
        E.guardar(E.plantilla([(1, 999)], [], "thomas"), self.salida)
        with self.assertRaises(ValueError):
            E.cargar_o_crear(self.salida, E.leer_salidas(self.tiros), [], "thomas")

    def test_corregir_falsa_deteccion(self):
        f = E.plantilla([(1, 100)], [], "thomas")[0]
        E.aplicar(f, "x", None)
        E.aplicar(f, "1", 102)
        self.assertEqual((f["resultado"], f["posicion"], f["cuadro_salida_ojo"]), ("1", "tiro_libre", "102"))

    def test_franja_a_tapar(self):
        # desde 6e76754 se tapa desde arriba hasta y=200 (escalado), para ocultar la probabilidad
        self.assertEqual(E.franja_a_tapar(540), (0, 100))     # video de control a escala 0,5
        self.assertEqual(E.franja_a_tapar(1080), (0, 200))


if __name__ == "__main__":
    unittest.main()
