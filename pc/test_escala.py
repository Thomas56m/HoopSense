"""Escala de los paquetes (1/64 de la altura del jugador) y coincidencia Python <-> firmware.
    python -m pytest pc/test_escala.py -v

- Las constantes del firmware (hoopsense_core.h, en las dos copias) son las de hoopsense_ref.py.
- El peor tiro medido en S01 y S02 cabe en 0..254 sin recortar vel_x ni vel_y.
- El núcleo en C, compilado para el PC con gcc, da exactamente lo mismo que hoopsense_ref.run
  con los paquetes reales de dataset/packets/*.bin y con tiros simulados.
"""
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import hoopsense_ref as ref            # noqa: E402
import sim                             # noqa: E402
import vision_extract as VE            # noqa: E402

CABECERAS = [ROOT / "firmware" / "hoopsense" / "hoopsense_core.h",
             ROOT / "firmware" / "energia" / "hoopsense_core.h"]


def defines(ruta):
    return {m.group(1): int(m.group(2))
            for m in re.finditer(r"#define\s+(HS_\w+)\s+(\d+)", ruta.read_text())}


def leer_bin(datos):
    frames = []
    for i in range(0, len(datos) - 7, 8):
        p = datos[i:i + 8]
        x = 0
        for b in p[1:7]:
            x ^= b
        if p[0] == 0xFF and x == p[7]:
            frames.append(tuple(p[1:7]))
    return frames


class PruebasEscala(unittest.TestCase):

    def test_firmware_y_python_usan_las_mismas_constantes(self):
        for h in CABECERAS:
            d = defines(h)
            self.assertEqual(d["HS_UNIDAD"], ref.UNIDAD, h)
            self.assertEqual(d["HS_SEP_THR"], ref.THR, h)
            self.assertEqual(d["HS_POST"], ref.POST, h)
            self.assertEqual(d["HS_W"], ref.W, h)
        self.assertEqual(VE.UNIDAD, ref.UNIDAD)

    def test_las_dos_copias_del_nucleo_son_iguales(self):
        # model_weights.h no: train_model.py solo reescribe el de firmware/hoopsense
        for nombre in ("hoopsense_core.c", "hoopsense_core.h", "hs_atan_lut.h"):
            self.assertEqual((ROOT / "firmware" / "hoopsense" / nombre).read_bytes(),
                             (ROOT / "firmware" / "energia" / nombre).read_bytes(), nombre)

    def test_umbral_de_salida_es_la_misma_distancia_fisica_que_antes(self):
        self.assertEqual(ref.THR / ref.UNIDAD, 20 / 128)       # 0,156 alturas

    def test_rango_alcanza_para_el_peor_tiro_medido(self):
        # S01 + S02 (65 tiros), en alturas del jugador: balón y hasta 2,21 a los 5 cuadros de la
        # salida y balón x hasta 1,18 a la derecha de los pies (con 1/128 se recortaban en 254)
        self.assertGreaterEqual(254 / ref.UNIDAD, 2.21 * 1.25)
        self.assertGreaterEqual((254 - ref.CENTRO) / ref.UNIDAD, 1.18 * 1.25)

    def test_peor_tiro_no_se_recorta(self):
        U, C = ref.UNIDAD, ref.CENTRO
        muneca = round(1.31 * U)
        quieto = [(170, 170, C, muneca, C, muneca)] * 10
        # sale a 1,75 alturas y 0,62 a la derecha; 5 cuadros después, 2,21 y 1,18
        y = [1.75 + (2.21 - 1.75) * k / 5 for k in range(8)]
        x = [0.62 + (1.18 - 0.62) * k / 5 for k in range(8)]
        vuelo = [(170, 170, C, muneca, round(C + x[k] * U), round(y[k] * U)) for k in range(8)]
        (feat, _), = ref.run(quieto + vuelo, ref.load_model())
        dx, dy = round(C + 1.18 * U) - round(C + 0.62 * U), round(2.21 * U) - round(1.75 * U)
        self.assertEqual(feat[6] - C, dx)                      # vel_x sin recortar
        self.assertEqual(feat[7] - C, dy)                      # vel_y sin recortar
        self.assertTrue(all(v < 254 for f in vuelo for v in f))

    def test_calibracion_en_la_nueva_escala(self):
        cal = VE.Calibracion(H=220, piso_y=800, x0=600)
        self.assertAlmostEqual(cal.altura(800 - 220), ref.UNIDAD)          # una altura = UNIDAD
        self.assertAlmostEqual(cal.horiz(600 + 110), ref.CENTRO + ref.UNIDAD / 2)
        self.assertAlmostEqual(cal.y_de_altura(ref.UNIDAD), 800 - 220)

    def test_aviso_si_el_modelo_es_de_otra_escala(self):
        self.assertIn("1/128", ref.aviso_escala({"H": 8}))               # model.json viejo
        self.assertIsNone(ref.aviso_escala({"H": 8, "unidad": ref.UNIDAD}))

    def test_sim_cruza_el_umbral_en_la_salida(self):
        rng = random.Random(3)
        for k in range(20):
            fr = sim.gen_shot(rng, k % 2 == 0)
            self.assertEqual(len(ref.run(fr, ref.load_model())), 1)


@unittest.skipUnless(shutil.which("gcc") or shutil.which("cc"), "no hay compilador de C")
class PruebasNucleoCIgualAPython(unittest.TestCase):
    """El mismo hoopsense_core.c del Arduino, compilado en el PC (host_main.c)."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.bin = os.path.join(cls.dir, "host_core")
        cc = shutil.which("gcc") or shutil.which("cc")
        subprocess.check_call([cc, "-O2", "-Wall", "-o", cls.bin,
                               str(ROOT / "firmware" / "host" / "host_main.c"),
                               str(ROOT / "firmware" / "hoopsense" / "hoopsense_core.c")])
        cls.modelo = ref.load_model()

    def comparar(self, datos):
        out = subprocess.run([self.bin], input=datos, capture_output=True, check=True).stdout.decode()
        c = [list(map(int, l.split()[1:])) for l in out.splitlines() if l.startswith("R ")]
        py = [[p] + f for f, p in ref.run(leer_bin(datos), self.modelo)]
        self.assertEqual(c, py)
        return len(py)

    def test_paquetes_reales(self):
        archivos = sorted((ROOT / "dataset" / "packets").glob("*.bin"))
        if not archivos:
            self.skipTest("no hay dataset/packets/*.bin")
        tiros = sum(self.comparar(p.read_bytes()) for p in archivos)
        self.assertGreater(tiros, 0)

    def test_tiros_simulados(self):
        rng = random.Random(11)
        datos = b"".join(sim.to_packet(f) for k in range(40)
                         for f in sim.gen_shot(rng, k % 2 == 0, idle_pre=rng.randint(10, 16)))
        self.assertEqual(self.comparar(datos), 40)


if __name__ == "__main__":
    unittest.main()
