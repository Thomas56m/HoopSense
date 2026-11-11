"""Manda tiros falsos al Arduino por serial y muestra lo que responde.
    python pc/send_fake_shots.py --shots 10            (busca el Arduino solo)
    python pc/send_fake_shots.py --port COM3 --shots 10
Requiere:  pip install pyserial
"""
import argparse, random, sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim

ap = argparse.ArgumentParser()
ap.add_argument("--port", default="auto", help="COM3, /dev/cu.usbserial-110, etc. Por defecto lo busca solo")
ap.add_argument("--shots", type=int, default=10)
ap.add_argument("--fps", type=float, default=30)
args = ap.parse_args()

import serial, ports
ser = serial.Serial(ports.resolver(args.port), 115200, timeout=0.05)
time.sleep(2)                       # el Arduino se reinicia al abrir el puerto
rng = random.Random(1)
for n in range(args.shots):
    make = n % 2 == 0
    print(f"tiro {n + 1}: {'anotado' if make else 'fallado'} (simulado)")
    for f in sim.gen_shot(rng, make):
        ser.write(sim.to_packet(f))
        time.sleep(1 / args.fps)
        line = ser.readline().decode(errors="ignore").strip()
        if line.startswith("R,"):
            p = line.split(",")
            print(f"   Arduino: probabilidad {p[1]} %  características {p[2:10]}  tiempo {p[10]} us")
