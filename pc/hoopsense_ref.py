"""Referencia en Python del núcleo en C. Hace lo mismo de forma simple
(sin buffer circular ni deque) para comprobar que el C da los mismos números."""
import json, os

W, POST, THR = 40, 5, 20
HERE = os.path.dirname(os.path.abspath(__file__))
ATAN = [int(round(__import__('math').degrees(__import__('math').atan(i / 64)))) for i in range(65)]

def angle_deg(dy, dx):
    if dy <= 0: return 0
    if dx <= 0: return 90
    if dy <= dx:
        return ATAN[(dy * 64 + dx // 2) // dx]
    return 90 - ATAN[(dx * 64 + dy // 2) // dy]

def sat128(d):
    return max(0, min(254, 128 + d))

def load_model(path=None):
    with open(path or os.path.join(HERE, "model.json")) as f:
        return json.load(f)

def infer(feat, m):
    h = []
    for j in range(m["H"]):
        acc = m["b1"][j] + sum((feat[i] - 128) * m["w1"][j][i] for i in range(8))
        q = (acc * m["m1"] + (1 << (m["s1"] - 1))) >> m["s1"]
        h.append(max(0, min(127, q)))
    acc = m["b2"] + sum(h[j] * m["w2"][j] for j in range(m["H"]))
    q = (acc * m["m2"] + (1 << (m["s2"] - 1))) >> m["s2"]
    q = max(-128, min(127, q))
    return m["sigmoid"][q + 128]

def run(frames, model):
    """frames: lista de tuplas (elbow, knee, torso, wrist, bx, by). Devuelve [(feat, prob), ...]."""
    out, state, prev_sep, n_post = [], "IDLE", 0, 0
    snap = org = None
    for t, f in enumerate(frames):
        elbow, knee, torso, wrist, bx, by = f
        sep = by - wrist
        if state == "IDLE":
            if prev_sep <= THR and sep > THR:
                lo = max(0, t - W + 1)
                snap = (min(x[0] for x in frames[lo:t + 1]), elbow,
                        min(x[1] for x in frames[lo:t + 1]), torso, wrist)
                org, n_post, state = (bx, by), 0, "COLLECT"
        elif state == "COLLECT":
            n_post += 1
            if n_post == POST:
                dx, dy = bx - org[0], by - org[1]
                feat = [snap[0], snap[1], snap[2], snap[3], snap[4],
                        angle_deg(dy, dx), sat128(dx), sat128(dy)]
                out.append((feat, infer(feat, model)))
                state = "REARM"
        elif sep <= THR:
            state = "IDLE"
        prev_sep = sep
    return out
