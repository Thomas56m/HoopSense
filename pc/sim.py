"""Simulador de tiros falsos. Sirve para probar todo el flujo sin cámara.
Los números NO vienen de jugadores reales: solo imitan la forma de un tiro."""
import math

import hoopsense_ref as ref

# Las longitudes de abajo (muñeca, balón, velocidad, gravedad) se pensaron en 1/128 de la altura
# del jugador; K las pasa a la escala de los paquetes (ref.UNIDAD). Ángulos y tronco van en grados.
K = ref.UNIDAD / 128

def clamp(x, lo=0, hi=254):
    return max(lo, min(hi, int(round(x))))

def _s(x, n):
    return 0.5 * (1 - math.cos(math.pi * min(1.0, max(0.0, x / n))))

def gen_shot(rng, make, idle_pre=10, post=8):
    """Devuelve una lista de cuadros (elbow, knee, torso, wrist, bx, by)."""
    if make:
        kmin, erel, emin = rng.gauss(112, 6), rng.gauss(168, 4), rng.gauss(82, 6)
        wrel, ang, lean = rng.gauss(160, 5) * K, rng.gauss(52, 3), rng.gauss(3, 2)
    else:
        kmin, erel, emin = rng.gauss(126, 12), rng.gauss(157, 9), rng.gauss(93, 10)
        wrel, ang, lean = rng.gauss(149, 9) * K, rng.gauss(45, 6), rng.gauss(7, 4)
    v = rng.gauss(17, 0.8) * K
    vx, vy, g = v * math.cos(math.radians(ang)), v * math.sin(math.radians(ang)), 0.8 * K
    w0 = 100 * K                                  # muñeca en reposo
    tr = idle_pre + 30
    frames = []
    for t in range(tr + 1):
        if t < idle_pre:
            knee, elbow, wrist, torso = 172, 100, w0, ref.CENTRO
        else:
            x = t - idle_pre
            knee = 172 - (172 - kmin) * _s(x, 12) if t < 22 else kmin + (174 - kmin) * _s(t - 22, 18)
            elbow = 100 - (100 - emin) * _s(x, 16) if t < 26 else emin + (erel - emin) * _s(t - 26, 14)
            wrist = w0 + (wrel - w0) * _s(x, 30)
            torso = ref.CENTRO + lean * _s(x, 30)
        sep = 24 * K if t == tr else 6 * K          # cruza ref.THR (20/128 = 10/64) en el cuadro tr
        frames.append((clamp(elbow + rng.uniform(-1, 1)), clamp(knee + rng.uniform(-1, 1)),
                       clamp(torso), clamp(wrist), clamp(ref.CENTRO + 4 * K), clamp(wrist + sep)))
    e, k, to, w, bx0, by0 = frames[-1]
    for i in range(1, post + 1):
        frames.append((e, k, to, w, clamp(bx0 + vx * i), clamp(by0 + vy * i - 0.5 * g * i * i)))
    return frames

def to_packet(fr):
    body = [clamp(v) for v in fr]
    chk = 0
    for b in body:
        chk ^= b
    return bytes([0xFF] + body + [chk])
