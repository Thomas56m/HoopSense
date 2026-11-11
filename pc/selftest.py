"""Prueba de punta a punta sin hardware: simulador -> paquetes -> núcleo en C
(el mismo código del Arduino, compilado para el PC) -> comparación con Python."""
import os, random, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import sim, hoopsense_ref as ref

BIN = os.path.join(ROOT, "firmware", "host", "host_core")

def build():
    subprocess.check_call(["gcc", "-O2", "-Wall", "-o", BIN,
                           os.path.join(ROOT, "firmware", "host", "host_main.c"),
                           os.path.join(ROOT, "firmware", "hoopsense", "hoopsense_core.c")])

def run_case(name, shots, t0=None, corrupt_at=None, garbage=False, seed=7):
    rng = random.Random(seed)
    model = ref.load_model()
    frames, stream, sent = [], bytearray(), 0
    for n, make in enumerate(shots):
        fr = sim.gen_shot(rng, make, idle_pre=rng.randint(10, 16))
        for k, f in enumerate(fr):
            pkt = bytearray(sim.to_packet(f))
            sent += 1
            if corrupt_at is not None and sent - 1 == corrupt_at:
                pkt[7] ^= 0x55                      # suma de verificación mala: el cuadro se descarta
            else:
                frames.append(f)
            stream += pkt
        if garbage and n % 7 == 3:
            stream += bytes(rng.randrange(0, 255) for _ in range(5))   # basura sin 0xFF
    exp = ref.run(frames, model)
    cmd = [BIN] + (["--t0", str(t0)] if t0 is not None else [])
    out = subprocess.run(cmd, input=bytes(stream), capture_output=True).stdout.decode().split("\n")
    got = [list(map(int, l.split()[1:])) for l in out if l.startswith("R ")]
    bad = [int(l.split()[1]) for l in out if l.startswith("BAD")][0]
    want = [[p] + f for f, p in exp]
    ok = got == want
    print(f"{name:<34} tiros esperados {len(want):>3}  recibidos {len(got):>3}  "
          f"paquetes malos {bad}  ->  {'OK' if ok else 'FALLA'}")
    if not ok:
        for i, (a, b) in enumerate(zip(got, want)):
            if a != b:
                print("  primer desacuerdo en el tiro", i, "C:", a, "Python:", b); break
    return ok, got, shots

if __name__ == "__main__":
    build()
    shots = [i % 2 == 0 for i in range(300)]
    results = [
        run_case("flujo normal (300 tiros)", shots),
        run_case("con basura entre tiros", shots, garbage=True),
        run_case("con un cuadro corrupto", shots, corrupt_at=777),
        run_case("contador cerca de la vuelta", shots, t0=63950),
    ]
    ok, got, sh = results[0]
    mk = [g[0] for g, s in zip(got, sh) if s]; ms = [g[0] for g, s in zip(got, sh) if not s]
    print(f"prob. media en tiros anotados {sum(mk)/len(mk):.0f}%, en fallados {sum(ms)/len(ms):.0f}% (datos simulados)")
    sys.exit(0 if all(r[0] for r in results) else 1)
