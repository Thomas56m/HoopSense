"""Pruebas del puente en vivo sin cámara, sin MediaPipe/YOLO y sin placa.
    python -m unittest pc/test_vision_stream.py -v

La última clase levanta el Arduino virtual sobre un pty real y le habla con pyserial
(se salta en Windows o si falta pyserial).
"""
import csv
import math
import os
import random
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "dashboard"))
import arduino_virtual as AV           # noqa: E402
import hoopsense_ref as ref            # noqa: E402
import sim                             # noqa: E402
import vision_extract as VE            # noqa: E402
import vision_stream as VS             # noqa: E402

MODELO = ref.load_model()


def pose(cx=500.0, pie=900.0, alto=600.0, codo_recto=True):
    """33 puntos de una persona de pie mirando de lado: nariz arriba, tobillos en `pie`."""
    pts = [(cx, pie - alto)] * 33
    pts = list(pts)
    pts[0] = (cx, pie - alto)                          # nariz
    for i in (11, 12):
        pts[i] = (cx, pie - 0.80 * alto)               # hombros
    for i in (23, 24):
        pts[i] = (cx, pie - 0.45 * alto)               # caderas
    for i in (25, 26):
        pts[i] = (cx, pie - 0.22 * alto)               # rodillas
    for i in (27, 28):
        pts[i] = (cx, pie)                             # tobillos
    for i in (13, 14):
        pts[i] = (cx, pie - 0.62 * alto)               # codos
    for i in (15, 16):                                 # muñecas: brazo recto o en 90°
        pts[i] = (cx, pie - 0.45 * alto) if codo_recto else (cx + 0.18 * alto, pie - 0.62 * alto)
    return pts


def frames_sim(n_tiros=6, semilla=5):
    rng = random.Random(semilla)
    out = []
    for i in range(n_tiros):
        out += sim.gen_shot(rng, i % 2 == 0, idle_pre=rng.randint(10, 16))
    return out


class PruebasCalibracionYMedida(unittest.TestCase):

    def test_calibrador(self):
        c = VS.Calibrador()
        for _ in range(9):
            c.agregar(pose(), 1920)
        self.assertIsNone(c.resultado())                  # pocas muestras
        c.agregar(None, 1920)                             # cuadro sin esqueleto: se ignora
        c.agregar(pose(), 1920)
        cal = c.resultado()
        self.assertAlmostEqual(cal.H, 600)
        self.assertAlmostEqual(cal.piso_y, 900)
        self.assertAlmostEqual(cal.x0, 500)
        self.assertAlmostEqual(c.variacion(), 0.0)

    def test_calibrador_espejo(self):
        c = VS.Calibrador(espejo=True)
        for _ in range(10):
            c.agregar(pose(cx=500), 1920)
        self.assertAlmostEqual(c.resultado().x0, 1420)

    def test_calibracion_json_ida_y_vuelta(self):
        cal = VE.Calibracion(600, 900, 500)
        c2 = VS.cal_de_dict(VS.cal_a_dict(cal, False))
        self.assertEqual((c2.H, c2.piso_y, c2.x0), (600, 900, 500))

    def test_medidor_valores(self):
        cal = VE.Calibracion(600, 900, 500)
        m = VS.Medidor(cal, "derecho")
        # brazo recto (180°), rodilla recta, tronco vertical, balón a 0,2 de altura sobre la muñeca
        muneca_y = 900 - 0.45 * 600
        balon = (520, muneca_y - 0.2 * 600, 60, 60, 0.9)
        v = m.paso(pose(), [balon], 1920)
        self.assertEqual(v[0], 180)                                   # codo
        self.assertEqual(v[1], 180)                                   # rodilla
        U, C = ref.UNIDAD, ref.CENTRO                                 # 64 por altura, centro 128
        self.assertEqual(v[2], C)                                     # tronco 0°
        self.assertEqual(v[3], round(0.45 * U))                       # muñeca a 0,45 de la altura
        self.assertEqual(v[4], round(C + 20 / 600 * U))               # balón x
        self.assertEqual(v[5], round(0.65 * U))                       # balón y

    def test_medidor_codo_90_y_sin_balon(self):
        m = VS.Medidor(VE.Calibracion(600, 900, 500), "derecho")
        v = m.paso(pose(codo_recto=False), [], 1920)
        self.assertEqual(v[0], 90)
        self.assertEqual(v[5], v[3])          # sin balón: a la altura de la muñeca (sep 0)

    def test_medidor_sin_esqueleto_repite(self):
        m = VS.Medidor(VE.Calibracion(600, 900, 500), "derecho")
        a = m.paso(pose(codo_recto=False), [], 1920)
        b = m.paso(None, [], 1920)
        self.assertEqual(a, b)

    def test_paquete_valido(self):
        m = VS.Medidor(VE.Calibracion(600, 900, 500), "derecho")
        p = VS.to_packet(m.paso(pose(), [], 1920))
        self.assertEqual((len(p), p[0]), (8, 0xFF))
        x = 0
        for b in p[1:7]:
            x ^= b
        self.assertEqual(x, p[7])
        self.assertTrue(all(b <= 254 for b in p[1:]))


class PruebasRespuestas(unittest.TestCase):

    def test_lector_por_pedazos(self):
        l = VS.LectorLineas()
        self.assertEqual(l.alimentar(b"R,73,1,2,3"), [])
        self.assertEqual(l.alimentar(b",4,5,6,7,8,900\r\nR,1"), ["R,73,1,2,3,4,5,6,7,8,900"])
        self.assertEqual(l.alimentar(b"0,1,1,1,1,1,1,1,1,5\n"), ["R,10,1,1,1,1,1,1,1,1,5"])

    def test_parsear(self):
        r = VS.parsear_respuesta("R,73,82,168,112,131,160,52,139,141,912")
        self.assertEqual(r, {"prob": 73, "feat": [82, 168, 112, 131, 160, 52, 139, 141], "us": 912})
        for malo in ("", "# hola", "R,1,2,3", "R,a,1,1,1,1,1,1,1,1,1", "X,1,1,1,1,1,1,1,1,1,1"):
            self.assertIsNone(VS.parsear_respuesta(malo))

    def test_nucleo_python_igual_a_la_referencia(self):
        fr = frames_sim()
        n = AV.NucleoPython(MODELO)
        lineas = [r for f in fr for b in VS.to_packet(f) for r in [n.byte(b)] if r]
        got = [VS.parsear_respuesta(l) for l in lineas]
        want = ref.run(fr, MODELO)
        self.assertEqual([(g["feat"], g["prob"]) for g in got], [(f, p) for f, p in want])

    def test_nucleo_python_descarta_basura_y_paquetes_malos(self):
        fr = frames_sim(2)
        n = AV.NucleoPython(MODELO)
        datos = bytearray(b"\x01\x02\x03")
        for i, f in enumerate(fr):
            p = bytearray(VS.to_packet(f))
            if i == 3:
                p[7] ^= 0x55
            datos += p
        lineas = [r for b in datos for r in [n.byte(b)] if r]
        self.assertEqual(n.malos, 1)
        self.assertEqual(len(lineas), len(ref.run(fr[:3] + fr[4:], MODELO)))

    def test_verificador(self):
        fr = frames_sim(3)
        v = VS.Verificador(MODELO)
        for i, f in enumerate(fr):
            v.cuadro(f, i)
        esperados = list(v.esperados)
        self.assertEqual(len(esperados), 3)
        bien = {"prob": esperados[0]["prob"], "feat": esperados[0]["feat"], "us": 900}
        mal = {"prob": esperados[1]["prob"], "feat": [0] * 8, "us": 900}
        self.assertTrue(v.comparar(bien)[0])
        self.assertFalse(v.comparar(mal)[0])
        self.assertEqual((v.ok, v.mal), (1, 1))


class PruebasRegistro(unittest.TestCase):

    def test_registro_y_tablero(self):
        import tiros as T                         # dashboard/tiros.py
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "logs", "live_resp.csv")
            tir = os.path.join(d, "features", "S01_live20261114_tiros.csv")
            reg = VS.RegistroEnVivo(log, tir)
            r = {"prob": 73, "feat": [82, 168, 112, 131, 160, 52, 139, 141], "us": 912}
            reg.agregar(r, cuadro=150, coincide=True)
            reg.agregar(dict(r, prob=20), cuadro=320, coincide=False, cuadro_salida=310)
            with open(log) as f:
                filas = list(csv.DictReader(f))
            self.assertEqual([x["prob"] for x in filas], ["73", "20"])
            self.assertEqual(filas[1]["coincide_ref"], "0")
            with open(reg.ruta_r) as f:
                self.assertEqual(f.readline().strip(), "R,73,82,168,112,131,160,52,139,141,912")
            t = T.leer_csv_tiros(tir)                     # el tablero lo lee tal cual
            self.assertEqual([x.prob for x in t], [73, 20])
            self.assertEqual(t[0].tirador, "S01")
            self.assertEqual(t[0].feat, r["feat"])
            self.assertIsNone(t[0].resultado)
            self.assertEqual(t[0].numero, 1)

    def test_ritmo_30_fps(self):
        reloj = [0.0]
        dormido = []

        def dormir(s):
            dormido.append(s)
            reloj[0] += s
        r = VS.Ritmo(reloj=lambda: reloj[0], dormir=dormir)
        r.esperar(0)
        reloj[0] += 0.010                                # procesar el cuadro tardó 10 ms
        r.esperar(1)
        self.assertAlmostEqual(dormido[-1], 1 / 30 - 0.010)
        reloj[0] += 0.100                                # se atrasó: no duerme
        self.assertLess(r.esperar(2), 0)


@unittest.skipIf(os.name == "nt", "no hay pty en Windows")
class PruebasPuertoVirtual(unittest.TestCase):
    """Arduino virtual en un pty real: se le habla con pyserial, igual que a la placa."""

    def correr(self, motor):
        try:
            import serial
        except ImportError:
            self.skipTest("falta pyserial")
        fd, ruta, esclavo = AV.abrir_pty(enlace=None)
        parar = threading.Event()
        hilo = threading.Thread(target=AV.servir, args=(fd, motor, parar, lambda *a: None), daemon=True)
        hilo.start()
        ser = VS.abrir_serial(ruta)
        try:
            fr = frames_sim(5, semilla=9)
            lector, lineas = VS.LectorLineas(), []
            for f in fr:
                ser.write(VS.to_packet(f))
                lineas += lector.alimentar(ser.read(ser.in_waiting or 0) or b"")
            fin = time.monotonic() + 3
            want = ref.run(fr, MODELO)
            while len(lineas) < len(want) and time.monotonic() < fin:
                time.sleep(0.05)
                lineas += lector.alimentar(ser.read(ser.in_waiting or 0) or b"")
            got = [VS.parsear_respuesta(l) for l in lineas]
            self.assertEqual([(g["feat"], g["prob"]) for g in got], [(f, p) for f, p in want])
        finally:
            ser.close()
            parar.set()
            hilo.join(timeout=2)
            os.close(esclavo)
            os.close(fd)

    def test_motor_python(self):
        self.correr("python")

    def test_motor_c(self):
        import shutil
        if not (shutil.which("gcc") or shutil.which("cc")):
            self.skipTest("sin compilador de C")
        self.correr("c")


@unittest.skipIf(os.name == "nt", "no hay pty en Windows")
class PruebaDeHumoBuclePrincipal(unittest.TestCase):
    """main() completo con un video de verdad, pose y balón simulados (sin MediaPipe ni YOLO)
    y el Arduino virtual del lado del serial."""

    def test_main_con_video_y_puerto_virtual(self):
        try:
            import cv2
            import numpy as np
            import serial  # noqa: F401
        except ImportError:
            self.skipTest("falta opencv o pyserial")
        import types
        d = tempfile.mkdtemp()
        video = os.path.join(d, "prueba.mp4")
        w = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
        for _ in range(360):
            w.write(np.zeros((720, 1280, 3), np.uint8))
        w.release()

        H, piso = 600.0, 900.0
        muneca_y = piso - 0.45 * H

        def balon_en(n):
            """Ciclos de 120 cuadros: 60 con el balón en la mano y luego vuela hacia arriba y al aro."""
            if n < 60:
                return []
            k = (n - 60) % 120
            if k < 60:
                return [(510.0, muneca_y - 20, 60, 60, 0.9)]
            j = k - 59
            return [(510.0 + 12 * j, muneca_y - 20 - 18 * j + 0.4 * j * j, 60, 60, 0.9)]

        originales = (VE.crear_detector_pose, VE.detectar_pose, VE.detectar_balones)
        VE.crear_detector_pose = lambda modelo: None
        VE.detectar_pose = lambda det, fr, n: pose()
        VE.detectar_balones = lambda m, fr, imgsz, conf, disp: balon_en(VE._n_actual)
        orig_pose = VE.detectar_pose

        def pose_y_cuenta(det, fr, n):
            VE._n_actual = n
            return orig_pose(det, fr, n)
        VE.detectar_pose = pose_y_cuenta
        falsos = {"mediapipe": types.SimpleNamespace(__version__="falso"),
                  "ultralytics": types.SimpleNamespace(YOLO=lambda ruta: None)}
        guardados = {k: sys.modules.get(k) for k in falsos}
        sys.modules.update(falsos)

        fd, ruta, esclavo = AV.abrir_pty(enlace=None)
        parar = threading.Event()
        hilo = threading.Thread(target=AV.servir, args=(fd, "python", parar, lambda *a: None), daemon=True)
        hilo.start()
        try:
            VS.main(["--video", video, "--port", ruta, "--rapido", "--sin-ventana", "--datos", d,
                     "--tirador", "S01", "--dispositivo", "cpu"])
        finally:
            parar.set()
            hilo.join(timeout=2)
            os.close(esclavo)
            os.close(fd)
            VE.crear_detector_pose, VE.detectar_pose, VE.detectar_balones = originales
            for k, v in guardados.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

        with open(os.path.join(d, "logs", "live_resp.csv")) as f:
            filas = list(csv.DictReader(f))
        self.assertGreaterEqual(len(filas), 2)                       # hubo tiros
        self.assertTrue(all(x["coincide_ref"] == "1" for x in filas))  # y coinciden con la referencia
        self.assertTrue(os.path.exists(os.path.join(d, "logs", "calibracion.json")))
        tiros = [x for x in os.listdir(os.path.join(d, "features")) if x.startswith("S01_live")]
        self.assertEqual(len(tiros), 1)
        bins = os.listdir(os.path.join(d, "packets"))
        tam = os.path.getsize(os.path.join(d, "packets", bins[0]))
        self.assertEqual(tam, 8 * (360 - 60))                          # 2 s de calibración sin enviar


if __name__ == "__main__":
    unittest.main()


class TestCara(unittest.TestCase):
    def test_difumina_solo_la_cara(self):
        import numpy as np
        rng = np.random.default_rng(0)
        img = rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
        pts = pose()
        caja = VS.caja_cara(pts, 1080, 1920)
        x0, y0, x1, y1 = caja
        self.assertTrue(x0 <= pts[0][0] <= x1 and y0 <= pts[0][1] <= y1)
        self.assertLess(y1, pts[11][1])                 # no baja hasta los hombros
        antes = img.copy()
        VS.difuminar(img, caja)
        self.assertFalse((img[y0:y1, x0:x1] == antes[y0:y1, x0:x1]).all())
        fuera = np.ones(img.shape[:2], bool)
        fuera[y0:y1, x0:x1] = False
        self.assertTrue((img[fuera] == antes[fuera]).all())
