"""Compara lo que respondió el Arduino con la referencia en Python, sobre el mismo archivo de paquetes.
    python pc/compare_run.py paquetes.bin respuesta.csv
Los resultados deben ser idénticos (la columna de microsegundos se ignora)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hoopsense_ref as ref
data = open(sys.argv[1], "rb").read()
frames = []
for i in range(0, len(data), 8):
    p = data[i:i + 8]
    x = 0
    for b in p[1:7]: x ^= b
    if p[0] == 0xFF and x == p[7]:
        frames.append(tuple(p[1:7]))
want = [[p] + f for f, p in ref.run(frames, ref.load_model())]
got = []
for l in open(sys.argv[2]):
    t = l.replace(",", " ").split()
    if t and t[0] == "R": got.append(list(map(int, t[1:10])))
print(f"esperados {len(want)}  recibidos {len(got)}")
bad = [i for i, (a, b) in enumerate(zip(got, want)) if a != b]
print("IDÉNTICOS" if (not bad and len(got) == len(want)) else f"DIFERENCIAS en los tiros {bad[:10]}")
