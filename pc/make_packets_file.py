"""Genera un archivo de paquetes con tiros simulados (para probar send_file.py sin cámara).
    python pc/make_packets_file.py salida.bin --shots 20
"""
import argparse, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim
ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--shots", type=int, default=20)
a = ap.parse_args()
rng = random.Random(3)
with open(a.out, "wb") as f:
    for n in range(a.shots):
        for fr in sim.gen_shot(rng, n % 2 == 0):
            f.write(sim.to_packet(fr))
print("escrito", a.out)
