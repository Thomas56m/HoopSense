"""Reproduce un archivo de paquetes (.bin, 8 bytes por cuadro) en el Arduino a 30 cuadros/s
y guarda lo que responde. Sirve para probar el Arduino con lo que salió de la visión,
aunque la cámara esté en otro computador.
    python pc/send_file.py paquetes.bin --out respuesta.csv            (busca el Arduino solo)
    python pc/send_file.py paquetes.bin --port COM3 --out respuesta.csv
Requiere:  pip install pyserial
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ports
ap = argparse.ArgumentParser()
ap.add_argument("file"); ap.add_argument("--port", default="auto")
ap.add_argument("--fps", type=float, default=30); ap.add_argument("--out", default="respuesta.csv")
a = ap.parse_args()
data = open(a.file, "rb").read()
assert len(data) % 8 == 0, "el archivo no tiene un número entero de paquetes de 8 bytes"
import serial
ser = serial.Serial(ports.resolver(a.port), 115200, timeout=0.02)
time.sleep(2)
lines = []
def drain():
    while True:
        l = ser.readline().decode(errors="ignore").strip()
        if not l: break
        if l.startswith("R,"):
            lines.append(l); print(l)
for i in range(0, len(data), 8):
    ser.write(data[i:i + 8]); time.sleep(1 / a.fps); drain()
time.sleep(0.5); drain()
open(a.out, "w").write("\n".join(lines) + "\n")
print(f"{len(data)//8} cuadros enviados, {len(lines)} tiros recibidos -> {a.out}")
