"""Modelo de PRUEBA. Se entrena con tiros simulados para validar la ruta
int8 -> C -> Arduino. El modelo real se entrena con el dataset propio
(y pasa por TensorFlow Lite) en los días 7 a 9."""
import sys, os, json, math, random
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pc"))
import sim, hoopsense_ref as ref

H, SX, SL = 8, 1 / 32, 0.125

def find_mult(M):
    s = 1
    while M * 2 ** (s + 1) < 8192:
        s += 1
    return int(round(M * 2 ** s)), s

def features(n, seed):
    rng = random.Random(seed)
    dummy = {"H": 8}
    X, y = [], []
    for i in range(n):
        make = i % 2 == 0
        fr = sim.gen_shot(rng, make)
        # extraer características sin inferir (se usa la misma lógica de ref.run)
        out = ref.run(fr, {"H": 8, "w1": [[0] * 8] * 8, "b1": [0] * 8, "m1": 1, "s1": 1,
                           "w2": [0] * 8, "b2": 0, "m2": 1, "s2": 1, "sigmoid": [0] * 256})
        X.append(out[0][0]); y.append(1 if make else 0)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

def train(X, y, epochs=2500, lr=0.3, seed=0):
    """Entrena sobre características estandarizadas y luego pliega la
    estandarización dentro de la primera capa, para que la red reciba (f-128)/32."""
    r = np.random.default_rng(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    z = (X - mu) / sd
    W1 = r.normal(0, 0.5, (H, 8)); b1 = np.full(H, 0.1)
    W2 = r.normal(0, 0.5, H); b2 = 0.0
    for _ in range(epochs):
        z1 = z @ W1.T + b1; a1 = np.maximum(z1, 0)
        p = 1 / (1 + np.exp(-(a1 @ W2 + b2)))
        d2 = (p - y) / len(y)
        d1 = np.outer(d2, W2) * (z1 > 0)
        W2 -= lr * (a1.T @ d2); b2 -= lr * d2.sum()
        W1 -= lr * (d1.T @ z);  b1 -= lr * d1.sum(0)
    W1e = W1 / (sd * SX)
    b1e = b1 - W1 @ ((mu - 128) / sd)
    return W1e, b1e, W2, b2

def quantize(W1, b1, W2, b2, X):
    sw1 = np.abs(W1).max() / 127
    w1q = np.round(W1 / sw1).astype(int)
    b1q = np.round(b1 / (SX * sw1)).astype(int)
    x = (X - 128) * SX
    hmax = np.maximum(x @ W1.T + b1, 0).max()
    sh = hmax / 127
    m1, s1 = find_mult(SX * sw1 / sh)
    sw2 = np.abs(W2).max() / 127
    w2q = np.round(W2 / sw2).astype(int)
    b2q = int(round(b2 / (sh * sw2)))
    m2, s2 = find_mult(sh * sw2 / SL)
    sig = [int(round(100 / (1 + math.exp(-(i - 128) * SL)))) for i in range(256)]
    worst1 = 8 * 128 * np.abs(w1q).max() + np.abs(b1q).max()
    worst2 = H * 127 * np.abs(w2q).max() + abs(b2q)
    assert worst1 * m1 < 2 ** 31 and worst2 * m2 < 2 ** 31, "posible desbordamiento"
    return {"H": H, "w1": w1q.tolist(), "b1": b1q.tolist(), "m1": m1, "s1": s1,
            "w2": w2q.tolist(), "b2": b2q, "m2": m2, "s2": s2, "sigmoid": sig}

def c_array(name, vals, ctype, dims=None, pgm=True):
    flat = ", ".join(str(v) for v in vals)
    return f"static const {ctype} {name}{dims or ''} {'HS_PGM ' if pgm else ''}= {{ {flat} }};\n"

def write_headers(m, outdir):
    with open(os.path.join(outdir, "hs_atan_lut.h"), "w") as f:
        f.write("/* generado por training/make_placeholder_model.py */\n")
        f.write(c_array("HS_ATAN", ref.ATAN, "uint8_t", "[65]"))
    w1 = "{ " + ", ".join("{ " + ", ".join(str(v) for v in row) + " }" for row in m["w1"]) + " }"
    with open(os.path.join(outdir, "model_weights.h"), "w") as f:
        f.write("/* generado por training/make_placeholder_model.py. No editar a mano. */\n")
        f.write(f"#define HS_H {m['H']}\n#define HS_S1 {m['s1']}\n#define HS_S2 {m['s2']}\n")
        f.write(f"static const uint16_t HS_M1 HS_PGM = {m['m1']};\n")
        f.write(f"static const uint16_t HS_M2 HS_PGM = {m['m2']};\n")
        f.write(f"static const int8_t HS_W1[{m['H']}][8] HS_PGM = {w1};\n")
        f.write(c_array("HS_B1", m["b1"], "int32_t", f"[{m['H']}]"))
        f.write(c_array("HS_W2", m["w2"], "int8_t", f"[{m['H']}]"))
        f.write(f"static const int32_t HS_B2 HS_PGM = {m['b2']};\n")
        f.write(c_array("HS_SIGMOID", m["sigmoid"], "uint8_t", "[256]"))

if __name__ == "__main__":
    Xtr, ytr = features(1500, 1)
    Xte, yte = features(600, 2)
    W1, b1, W2, b2 = train(Xtr, ytr)
    m = quantize(W1, b1, W2, b2, Xtr)
    xt = (Xte - 128) * SX
    pf = 1 / (1 + np.exp(-(np.maximum(xt @ W1.T + b1, 0) @ W2 + b2)))
    acc_f = ((pf > 0.5) == (yte > 0.5)).mean()
    pq = np.array([ref.infer(list(map(int, r)), m) for r in Xte]) / 100.0
    acc_q = ((pq > 0.5) == (yte > 0.5)).mean()
    print(f"exactitud float32: {acc_f:.3f}   int8: {acc_q:.3f}   (datos simulados, no reales)")
    print(f"multiplicadores: m1={m['m1']} s1={m['s1']}  m2={m['m2']} s2={m['s2']}")
    write_headers(m, os.path.join(ROOT, "firmware", "hoopsense"))
    with open(os.path.join(ROOT, "pc", "model.json"), "w") as f:
        json.dump(m, f)
    print("escritos: hs_atan_lut.h, model_weights.h, pc/model.json")
