"""Pruebas de medir_carga.py sin placa (la parte que lee líneas y hace las cuentas).
    python -m unittest pc/test_medir_carga.py -v
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import medir_carga as M

R_LINEA = "R,40,90,150,80,130,100,60,140,150,548"
R_VALORES = [40, 90, 150, 80, 130, 100, 60, 140, 150]


class PruebasMedirCarga(unittest.TestCase):

    def test_parsear_ignora_basura(self):
        F, C, R = M.parsear(["# comentario", "F,1600", "F,abc", "C,16000,8000", R_LINEA, "R,1,2", "", "X,1"])
        self.assertEqual(F, [1600])
        self.assertEqual(C, [(16000, 8000)])
        self.assertEqual(R, [R_VALORES])

    def test_cuentas(self):
        # 3 cuadros sin tiro de 1600 ciclos (100 us) y uno con tiro: 16000 ciclos (1000 us) + 8000 us de salida
        c = dict(archivo="a.bin", enviados=4, esperado=[R_VALORES],
                 lineas=["F,1600", "F,1600", "F,1600", R_LINEA, "C,16000,8000"])
        r = M.resumir([c])
        self.assertEqual(r["cuadros_procesados"], 4)
        self.assertEqual(r["cuadros_perdidos"], 0)
        self.assertEqual(r["tiros"], 1)
        self.assertEqual(r["archivos_identicos"], 1)
        self.assertAlmostEqual(r["cuadro_sin_tiro_us"]["media"], 100.0)
        self.assertAlmostEqual(r["cuadro_con_tiro_total_us"]["max"], 9000.0)
        self.assertAlmostEqual(r["carga_media_pct"], 100 * 9300 / (4 * M.CUADRO_US))
        self.assertAlmostEqual(r["carga_media_sin_salida_pct"], 100 * 1300 / (4 * M.CUADRO_US))
        self.assertAlmostEqual(r["peor_cuadro_pct"], 100 * 9000 / M.CUADRO_US)
        self.assertAlmostEqual(r["capacidad_cuadros_con_tiro_por_s"], 1e6 / 9000)

    def test_detecta_perdidos_y_diferencias(self):
        c = dict(archivo="a.bin", enviados=5, esperado=[[0] * 9],
                 lineas=["F,1600", "F,1600", "F,1600", R_LINEA, "C,16000,8000"])
        r = M.resumir([c])
        self.assertEqual(r["cuadros_perdidos"], 1)
        self.assertEqual(r["archivos_identicos"], 0)

    def test_crudo_ida_y_vuelta(self):
        c = dict(archivo="no/existe.bin", enviados=4, esperado=None,
                 lineas=["F,1600", "F,1700", R_LINEA, "C,16000,8000"])
        with tempfile.TemporaryDirectory() as d:
            ruta = os.path.join(d, "crudo.txt")
            M.escribir_crudo(ruta, [c])
            leidas = M.leer_crudo(ruta)
        self.assertEqual(len(leidas), 1)
        self.assertEqual(leidas[0]["lineas"], c["lineas"])
        self.assertEqual(leidas[0]["enviados"], 4)
        self.assertIsNone(leidas[0]["esperado"])

    def test_paquetes_de_un_bin_real(self):
        ruta = os.path.join(M.ROOT, "dataset", "packets", "S03_tiro01.bin")
        if not os.path.exists(ruta):
            self.skipTest("no está el .bin")
        pk, esperado = M.paquetes(ruta)
        self.assertTrue(all(len(p) == 8 for p in pk))
        self.assertTrue(all(len(e) == 9 for e in esperado))


if __name__ == "__main__":
    unittest.main()
