"""Pruebas de calibración, recorte y lado del aro de vision_extract.py (sin MediaPipe ni YOLO).
    python -m pytest pc/test_vision_extract.py -v
"""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vision_extract as VE            # noqa: E402

W, H_IMG = 1920, 1080


def pose(cx=600.0, pie=900.0, alto=240.0, flexion=0.0, salto=0.0, mira=+1):
    """Persona de perfil. flexion (0-1) dobla las rodillas; salto sube todo el cuerpo (px);
    mira=+1 nariz hacia la derecha, -1 hacia la izquierda."""
    pie -= salto
    pts = [(cx, pie - alto)] * 33
    pts[0] = (cx + 6 * mira, pie - alto)                   # nariz
    pts[7] = pts[8] = (cx - 4 * mira, pie - alto + 2)      # orejas
    for i in (11, 12):
        pts[i] = (cx, pie - 0.80 * alto)
    for i in (23, 24):
        pts[i] = (cx, pie - 0.45 * alto)
    for i in (25, 26):
        pts[i] = (cx + flexion * 0.20 * alto, pie - 0.22 * alto)
    for i in (27, 28):
        pts[i] = (cx, pie)
    return pts


def clip(lista):
    return [(n, W, p) for n, p in enumerate(lista)]


class PruebasCalibracion(unittest.TestCase):

    def test_inicio_como_antes(self):
        cal, info = VE.calibrar_poses(clip([pose()] * 60), espejo=False)
        self.assertAlmostEqual(cal.H, 240)
        self.assertAlmostEqual(cal.piso_y, 900)
        self.assertAlmostEqual(cal.x0, 600)
        self.assertEqual(info["cuadros"], 60)
        self.assertEqual(info["modo"], "inicio")

    def test_inicio_falla_con_pocos_cuadros_y_sugiere_opciones(self):
        poses = clip([pose()] * 9 + [None] * 51 + [pose()] * 40)
        with self.assertRaises(SystemExit) as e:
            VE.calibrar_poses(poses, espejo=False)
        self.assertIn("solo 9 cuadros", str(e.exception))
        self.assertIn("--calibracion-flexible", str(e.exception))

    def test_flexible_usa_todo_el_clip_y_descarta_carga_y_salto(self):
        # 9 cuadros al inicio, luego carga (rodillas dobladas), salto, y de pie al final
        poses = ([pose()] * 9 + [None] * 10 + [pose(flexion=1.0, alto=200)] * 15 +
                 [pose(salto=60)] * 12 + [pose()] * 6)
        cal, info = VE.calibrar_poses(clip(poses), espejo=False, flexible=True)
        self.assertEqual(info["cuadros"], 15)               # 9 + 6 de pie y apoyado
        self.assertAlmostEqual(cal.H, 240)
        self.assertAlmostEqual(cal.piso_y, 900)

    def test_flexible_tambien_falla_si_no_hay_nada(self):
        with self.assertRaises(SystemExit):
            VE.calibrar_poses(clip([None] * 80 + [pose()] * 3), espejo=False, flexible=True)

    def test_espejo(self):
        cal, _ = VE.calibrar_poses(clip([pose(cx=500)] * 20), espejo=True)
        self.assertAlmostEqual(cal.x0, W - 500)

    def test_x0_propio(self):
        x0, med = VE.x0_propio(clip([None] * 5 + [pose(cx=1300)] * 4 + [pose(cx=1300, salto=50)]), False)
        self.assertAlmostEqual(x0, 1300)
        self.assertEqual(VE.x0_propio(clip([None] * 5), False), (None, None))


class PruebasJSON(unittest.TestCase):

    def test_ida_y_vuelta_con_archivo(self):
        cal = VE.Calibracion(240, 900, 600)
        d = VE.cal_a_json(cal, False, (W, H_IMG), origen="S02_tiro03.mp4", cuadros=40)
        ruta = os.path.join(tempfile.mkdtemp(), "logs", "cal.json")
        VE.guardar_calibracion(ruta, d)
        d2 = VE.cargar_calibracion(ruta)
        self.assertEqual(d2["origen"], "S02_tiro03.mp4")
        c2 = VE.cal_de_json(d2, False, (W, H_IMG))
        self.assertEqual((c2.H, c2.piso_y, c2.x0), (240, 900, 600))

    def test_aro_al_otro_lado_espeja_x0(self):
        d = VE.cal_a_json(VE.Calibracion(240, 900, 600), False, (W, H_IMG))
        self.assertAlmostEqual(VE.cal_de_json(d, True, (W, H_IMG)).x0, W - 600)

    def test_formato_de_vision_stream_sin_ancho(self):
        d = {"H": 600, "piso_y": 900, "x0": 500, "espejo": False}       # calibracion.json viejo
        self.assertEqual(VE.cal_de_json(d, False, (W, H_IMG)).x0, 500)
        with self.assertRaises(SystemExit):
            VE.cal_de_json(d, True, (W, H_IMG))

    def test_otra_resolucion_falla(self):
        d = VE.cal_a_json(VE.Calibracion(240, 900, 600), False, (W, H_IMG))
        with self.assertRaises(SystemExit):
            VE.cal_de_json(d, False, (1280, 720))

    def test_es_json_valido(self):
        d = VE.cal_a_json(VE.Calibracion(240.5, 900.25, 600), True, (W, H_IMG), aro="izquierda")
        self.assertEqual(json.loads(json.dumps(d))["aro"], "izquierda")


class PruebasAro(unittest.TestCase):

    def test_derecha_e_izquierda(self):
        self.assertEqual(VE.detectar_aro(clip([pose(mira=+1)] * 10))[0], "derecha")
        self.assertEqual(VE.detectar_aro(clip([pose(mira=-1)] * 10))[0], "izquierda")

    def test_mayoria(self):
        lado, frac = VE.detectar_aro(clip([pose(mira=+1)] * 8 + [pose(mira=-1)] * 2))
        self.assertEqual(lado, "derecha")
        self.assertAlmostEqual(frac, 0.8)

    def test_sin_esqueleto(self):
        self.assertIsNone(VE.detectar_aro(clip([None] * 30 + [pose()] * 2)))


class PruebasRecorte(unittest.TestCase):

    def test_tirador_es_el_del_balon_en_las_manos_aunque_otro_este_mas_cerca(self):
        # Como en S02_tiro50: un peatón grande cruza por delante; al principio hay un balón en el
        # piso a sus pies y el tirador recibe el balón recién en el cuadro 10.
        dets = []
        for n in range(30):
            tirador = (580, 640, 680, 900, 0.8)
            peaton = (0 + 20 * n, 500, 200 + 20 * n, 1000, 0.9)   # camina hacia la derecha
            balones = [(150, 985, 30, 30, 0.5)] if n < 10 else [(665, 740, 30, 30, 0.5)]
            dets.append((balones, [peaton, tirador] if n % 2 else [tirador, peaton]))
        t = VE.Tirador(dets)
        self.assertEqual(len(VE.seguir_personas(t.personas)), 2)
        for n in range(30):
            self.assertEqual(t.caja(n)[:4], (580, 640, 680, 900))
            self.assertEqual(len(t.otras(n)), 1)
        a, b, c, d = t.rect(0, W, H_IMG)
        self.assertTrue(a <= 580 and c >= 680 and b <= 640 and d >= 900)
        self.assertAlmostEqual(c - a, 1.6 * 260, delta=1)

    def test_cuadros_sin_tirador_usan_su_caja_mas_cercana(self):
        dets = [([], [])] * 3 + [([], [(100, 100, 200, 300, 0.9)])] + [([], [])] * 2 + \
            [([], [(110, 100, 210, 300, 0.9)])]
        t = VE.Tirador(dets)
        self.assertEqual(t.caja(0)[0], 100)
        self.assertEqual(t.caja(5)[0], 110)
        self.assertIsNone(t.caja(99))

    def test_sin_balon_elige_la_que_mas_aparece(self):
        dets = [([], [(100, 100, 200, 300, 0.9)] + ([(900, 100, 1200, 700, 0.9)] if n < 3 else []))
                for n in range(10)]
        self.assertEqual(VE.Tirador(dets).caja(0)[0], 100)

    def test_sin_personas_nunca(self):
        t = VE.Tirador([([], [])] * 5)
        self.assertIsNone(t.trayectoria)
        self.assertIsNone(t.rect(0, W, H_IMG))
        self.assertEqual(t.otras(0), [])

    def test_seguir_personas_corta_tras_un_hueco_largo(self):
        cuadros = [[(0, 0, 100, 200, 1)]] + [[]] * 20 + [[(0, 0, 100, 200, 1)]]
        self.assertEqual(len(VE.seguir_personas(cuadros)), 2)
        self.assertEqual(len(VE.seguir_personas(cuadros, max_hueco=30)), 1)

    def test_recorte_dentro_del_cuadro(self):
        t = VE.Tirador([([], [(1850, 800, 1915, 1075, 0.9)])])
        a, b, c, d = t.rect(0, W, H_IMG)
        self.assertTrue(0 <= a < c <= W and 0 <= b < d <= H_IMG)
        self.assertEqual(c - a, d - b)

    def test_tapa_a_las_otras_personas_pero_no_al_tirador(self):
        import numpy as np
        fr = np.full((H_IMG, W, 3), 7, np.uint8)
        rect = (400, 400, 800, 800)
        caja = (550, 450, 650, 780)
        otra = (420, 420, 600, 790)                          # se solapa con el tirador
        rec = fr[400:800, 400:800]
        out = VE.tapar_otras(rec, rect, caja, [otra])
        self.assertEqual(out[50, 30, 0], 128)                # otra persona: gris
        self.assertEqual(out[200, 175, 0], 7)                # zona del tirador: intacta
        self.assertEqual(out[390, 390, 0], 7)                # fondo: intacto
        self.assertEqual(rec[50, 30, 0], 7)                  # no modifica el cuadro original
        self.assertIs(VE.tapar_otras(rec, rect, caja, []), rec)

    def test_pose_en_recorte_vuelve_a_coordenadas_del_cuadro(self):
        import numpy as np
        visto = {}

        def falsa(det, fr, n):
            visto["forma"] = fr.shape
            return [(10.0, 20.0)] * 33
        orig = VE.detectar_pose
        VE.detectar_pose = falsa
        try:
            fr = np.zeros((H_IMG, W, 3), np.uint8)
            pts = VE.detectar_pose_recorte(None, fr, 0, (500, 300, 900, 700))
            self.assertEqual(visto["forma"][:2], (400, 400))
            self.assertEqual(pts[0], (510.0, 320.0))
            pts = VE.detectar_pose_recorte(None, fr, 0, None)
            self.assertEqual(visto["forma"][:2], (H_IMG, W))
            self.assertEqual(pts[0], (10.0, 20.0))
        finally:
            VE.detectar_pose = orig


class PruebasRastreadorBalon(unittest.TestCase):
    """Casos sacados de S02 (H = altura del jugador en px)."""
    H = 220.0

    def balon(self, x, y):
        return (x, y, 25.0, 25.0, 0.5)

    def test_en_la_mano_la_prediccion_sigue_a_la_muneca(self):
        # S02_tiro06: YOLO pierde el balón mientras sube con la mano; la mano frena en el punto de tiro
        # sin la regla: sigue subiendo a 15 px/cuadro (560 - 4*15) aunque la mano se paró;
        # con la regla: muñeca + el mismo desfase (545 - 15)
        for seguir, espera_y in ((False, 500.0), (True, 530.0)):
            r = VE.RastreadorBalon(seguir_mano=seguir)
            r.actualizar([self.balon(610, 575)], (600, 590), self.H)       # en la mano
            r.actualizar([self.balon(610, 560)], (600, 575), self.H)       # sube 15 px/cuadro
            for muneca_y in (560, 550, 545, 545):                          # la mano frena
                b = r.actualizar([], (600, muneca_y), self.H)
            self.assertEqual(b[4], "pred")
            self.assertAlmostEqual(b[1], espera_y)

    def test_recien_tomado_no_se_congela_si_sale_volando(self):
        # S02_tiro09: se toma en la salida (velocidad 0) y en el cuadro siguiente ya subió 60 px
        for reeng, tipo in ((False, "pred"), (True, "det")):
            r = VE.RastreadorBalon(reenganchar=reeng)
            r.actualizar([self.balon(665, 381)], (589, 472), self.H)
            b = r.actualizar([self.balon(714, 341)], (592, 480), self.H)
            self.assertEqual(b[4], tipo)
        self.assertAlmostEqual(r.vel[0], 49)
        b = r.actualizar([self.balon(760, 302)], (590, 480), self.H)       # y sigue en vuelo
        self.assertEqual((b[0], b[4]), (760, "det"))

    def test_reenganchar_no_toma_lo_que_baja_ni_lo_quieto(self):
        r = VE.RastreadorBalon()
        r.actualizar([self.balon(665, 381)], (589, 472), self.H)
        self.assertEqual(r.actualizar([self.balon(714, 441)], (589, 472), self.H)[4], "pred")  # baja
        r = VE.RastreadorBalon()
        r.actualizar([self.balon(665, 381)], (589, 472), self.H)
        self.assertEqual(r.actualizar([self.balon(668, 300)], (589, 472), self.H)[4], "pred")  # 81 px: muy rápido

    def test_balon_en_el_piso_no_se_toma(self):
        # S02_tiro50: un balón rueda a los pies del tirador (0,5 alturas bajo la muñeca)
        r = VE.RastreadorBalon()
        self.assertIsNone(r.actualizar([self.balon(560, 690)], (532, 575), self.H))
        b = r.actualizar([self.balon(560, 690), self.balon(545, 590)], (532, 575), self.H)
        self.assertEqual((b[0], b[1]), (545, 590))                         # el de la mano sí
        r = VE.RastreadorBalon(ignorar_piso=False)
        self.assertEqual(r.actualizar([self.balon(560, 690)], (532, 575), self.H)[4], "det")


if __name__ == "__main__":
    unittest.main()
