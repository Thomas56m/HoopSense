"""Entrena el modelo REAL de HoopSense y lo exporta al formato del Arduino.

    python training/train_model.py                    # solo tiros reales
    python training/train_model.py --demo-mix 600     # reales + 600 tiros simulados (temporal)
    python training/train_model.py --demo-mix 600 --no-exportar   # solo ver métricas

Flujo:
  1. Lee dataset/features/*_tiros.csv (8 características + resultado).
  2. Separa prueba por tirador si hay 2 o más; si hay uno solo, al azar estratificado.
  3. Entrena en Keras un MLP 8-8-1 (ReLU, sigmoide) sobre características estandarizadas.
  4. Pliega la estandarización dentro de la capa 1, para que la red reciba (f-128)/32,
     igual que make_placeholder_model.py.
  5. Valida tres versiones del mismo modelo sobre la misma prueba:
       float32 (Keras)  |  int8 TensorFlow Lite  |  int8 del firmware (bit a bit igual al Arduino)
  6. Cuantiza con el MISMO esquema de make_placeholder_model.quantize (H=8, m1/s1, m2/s2,
     sigmoid[256]) y escribe firmware/hoopsense/model_weights.h, pc/model.json y
     training/hoopsense_int8.tflite.

Sobre TFLite: el .tflite usa su propia cuantización (escalas por canal, punto cero de
entrada). Sirve para validar que el modelo aguanta int8, pero el Arduino no lo lee:
el núcleo en C usa los pesos de model_weights.h, y esa es la columna "firmware".
"""
import argparse
import csv
import glob
import json
import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "pc"))
sys.path.insert(0, HERE)
import sim                                   # noqa: E402
import hoopsense_ref as ref                  # noqa: E402
import make_placeholder_model as base        # noqa: E402  (quantize, write_headers, H, SX)

H, SX = base.H, base.SX
CARACTERISTICAS = ["codo_carga", "codo_salida", "rodilla_min", "tronco",
                   "muneca", "angulo_salida", "vel_x", "vel_y"]


# ---------------------------------------------------------------- datos

def leer_reales(patron):
    """Devuelve X (n,8), y (n,), grupos (tirador) y nombres de serie."""
    X, y, grupos, origen = [], [], [], []
    sin_etiqueta = 0
    for ruta in sorted(glob.glob(patron)):
        serie = os.path.basename(ruta)[:-len("_tiros.csv")]
        with open(ruta, newline="", encoding="utf-8-sig") as f:
            filas = list(csv.reader(f))
        if not filas:
            continue
        cab = filas[0]
        idx = [cab.index(c) for c in CARACTERISTICAS]
        i_res = cab.index("resultado")
        for fila in filas[1:]:
            if not fila:
                continue
            res = fila[i_res].strip()
            if res not in ("0", "1"):
                sin_etiqueta += 1
                continue
            X.append([int(fila[i]) for i in idx])
            y.append(int(res))
            grupos.append(serie.split("_")[0])
            origen.append(serie)
    if sin_etiqueta:
        print(f"  AVISO: {sin_etiqueta} tiros sin etiqueta 0/1, se ignoran")
    return (np.array(X, dtype=np.float32).reshape(-1, 8), np.array(y, dtype=np.float32),
            grupos, origen)


def generar_sim(n, seed):
    """Tiros simulados con la misma extracción de características que el Arduino."""
    rng = random.Random(seed)
    nulo = {"H": 8, "w1": [[0] * 8] * 8, "b1": [0] * 8, "m1": 1, "s1": 1,
            "w2": [0] * 8, "b2": 0, "m2": 1, "s2": 1, "sigmoid": [0] * 256}
    X, y = [], []
    for i in range(n):
        anotado = i % 2 == 0
        out = ref.run(sim.gen_shot(rng, anotado), nulo)
        X.append(out[0][0])
        y.append(1 if anotado else 0)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def separar(X, y, grupos, frac_prueba, seed, tirador_prueba):
    n = len(y)
    unicos = sorted(set(grupos))
    if tirador_prueba or len(unicos) >= 2:
        t = tirador_prueba or unicos[-1]
        if t not in unicos:
            raise SystemExit(f"--tirador-prueba {t} no aparece en los CSV ({unicos})")
        te = np.array([g == t for g in grupos])
        print(f"  prueba = tirador {t} (no visto en el entrenamiento)")
        return ~te, te
    rng = np.random.default_rng(seed)
    te = np.zeros(n, dtype=bool)
    for c in (0, 1):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        if len(idx) > 1:
            te[idx[:max(1, int(round(len(idx) * frac_prueba)))]] = True
    print("  AVISO: un solo tirador; la prueba es al azar y sale optimista (el modelo ya vio a esa persona)")
    return ~te, te


# ---------------------------------------------------------------- métricas

def metricas(y, p, umbral=0.5):
    y = y.astype(int)
    q = (np.asarray(p) >= umbral).astype(int)
    acc = float((q == y).mean()) if len(y) else float("nan")
    f1s = []
    for c in (0, 1):
        tp = int(((q == c) & (y == c)).sum())
        fp = int(((q == c) & (y != c)).sum())
        fn = int(((q != c) & (y == c)).sum())
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return acc, f1s[1], (f1s[0] + f1s[1]) / 2


# ---------------------------------------------------------------- modelo

def entrenar_keras(X, y, seed, epocas, lr, l2):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    z = (X - mu) / sd
    reg = tf.keras.regularizers.l2(l2)
    modelo = tf.keras.Sequential([
        tf.keras.Input(shape=(8,)),
        tf.keras.layers.Dense(H, activation="relu", kernel_regularizer=reg),
        tf.keras.layers.Dense(1, activation="sigmoid", kernel_regularizer=reg),
    ])
    modelo.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="binary_crossentropy")
    n1 = max(1.0, float(y.sum()))
    n0 = max(1.0, float(len(y) - y.sum()))
    pesos = {0: len(y) / (2 * n0), 1: len(y) / (2 * n1)}      # clases desbalanceadas
    modelo.fit(z, y, epochs=epocas, batch_size=min(32, len(y)), class_weight=pesos, verbose=0)
    k1, b1 = modelo.layers[0].get_weights()                     # k1: (8, H)
    k2, b2 = modelo.layers[1].get_weights()                     # k2: (H, 1)
    W1 = k1.T.astype(np.float64)
    # mismo plegado que make_placeholder_model.train: la red recibe x = (f-128)/32
    W1e = W1 / (sd * SX)
    b1e = b1 - W1 @ ((mu - 128) / sd)
    return W1e, b1e, k2[:, 0].astype(np.float64), float(b2[0])


def float_prob(X, W1, b1, W2, b2):
    x = (X - 128) * SX
    return 1 / (1 + np.exp(-(np.maximum(x @ W1.T + b1, 0) @ W2 + b2)))


def tflite_int8(W1, b1, W2, b2, X_calib, ruta):
    """Convierte el modelo plegado a TFLite int8 completo y devuelve una función de predicción."""
    import tensorflow as tf

    class Mlp(tf.Module):
        def __init__(self):
            super().__init__()
            self.w1 = tf.constant(W1.T, tf.float32)
            self.b1 = tf.constant(b1, tf.float32)
            self.w2 = tf.constant(W2[:, None], tf.float32)
            self.b2 = tf.constant([b2], tf.float32)

        @tf.function(input_signature=[tf.TensorSpec([1, 8], tf.float32)])
        def __call__(self, x):
            h = tf.nn.relu(tf.matmul(x, self.w1) + self.b1)
            return tf.sigmoid(tf.matmul(h, self.w2) + self.b2)

    m = Mlp()
    xc = ((X_calib - 128) * SX).astype(np.float32)

    def representativo():
        for i in range(len(xc)):
            yield [xc[i:i + 1]]

    conv = tf.lite.TFLiteConverter.from_concrete_functions([m.__call__.get_concrete_function()], m)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representativo
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    datos = conv.convert()
    with open(ruta, "wb") as f:
        f.write(datos)

    interp = tf.lite.Interpreter(model_content=datos)
    interp.allocate_tensors()
    ent, sal = interp.get_input_details()[0], interp.get_output_details()[0]
    (si, zi), (so, zo) = ent["quantization"], sal["quantization"]

    def predecir(X):
        out = []
        for fila in ((X - 128) * SX):
            q = np.clip(np.round(fila / si + zi), -128, 127).astype(np.int8)[None, :]
            interp.set_tensor(ent["index"], q)
            interp.invoke()
            out.append((int(interp.get_tensor(sal["index"])[0, 0]) - zo) * so)
        return np.array(out)

    return predecir, len(datos)


def firmware_prob(X, m):
    """Inferencia entera idéntica a hoopsense_core.c (vía hoopsense_ref.infer)."""
    return np.array([ref.infer([int(v) for v in fila], m) for fila in X]) / 100.0


def huella(ruta):
    import hashlib
    with open(ruta, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def guardar_float(W1, b1, W2, b2, a, ruta_model_json):
    """Guarda los pesos float32 (ya plegados) y la partición usada, para training/evaluar.py."""
    d = {"W1": np.asarray(W1).tolist(), "b1": np.asarray(b1).tolist(),
         "W2": np.asarray(W2).tolist(), "b2": float(b2),
         "particion": {"seed": a.seed, "frac_prueba": a.frac_prueba, "tirador_prueba": a.tirador_prueba,
                       "csv": a.csv},
         "demo_mix": a.demo_mix, "model_json": huella(ruta_model_json)}
    with open(os.path.join(HERE, "modelo_float.json"), "w") as f:
        json.dump(d, f)


# ---------------------------------------------------------------- principal

def main():
    ap = argparse.ArgumentParser(description="Entrena el MLP 8-8-1 y lo exporta al Arduino")
    ap.add_argument("--csv", default=os.path.join(ROOT, "dataset", "features", "*_tiros.csv"))
    ap.add_argument("--demo-mix", type=int, default=0, metavar="N",
                    help="agrega N tiros simulados (sim.py) SOLO al entrenamiento (temporal)")
    ap.add_argument("--tirador-prueba", default=None, help="tirador que queda solo para prueba (p. ej. S02)")
    ap.add_argument("--frac-prueba", type=float, default=0.25)
    ap.add_argument("--epocas", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-exportar", action="store_true", help="solo métricas, no toca el firmware")
    a = ap.parse_args()

    print("Datos")
    Xr, yr, grupos, _ = leer_reales(a.csv)
    print(f"  reales: {len(yr)} tiros ({int(yr.sum())} anotados, {int(len(yr) - yr.sum())} fallados), "
          f"tiradores: {sorted(set(grupos)) or '-'}")

    hay_reales = len(yr) >= 4 and 0 < yr.sum() < len(yr)
    if not hay_reales and a.demo_mix == 0:
        raise SystemExit("No hay suficientes tiros reales con ambas clases. Usa --demo-mix N mientras graban.")

    if hay_reales:
        tr, te = separar(Xr, yr, grupos, a.frac_prueba, a.seed, a.tirador_prueba)
        Xtr, ytr, Xte, yte = Xr[tr], yr[tr], Xr[te], yr[te]
    else:
        print("  AVISO: sin tiros reales útiles; todo sale de sim.py")
        Xtr = np.zeros((0, 8), np.float32); ytr = np.zeros(0, np.float32)
        Xte = yte = None

    pruebas = []
    if hay_reales:
        pruebas.append(("reales", Xte, yte))
    if a.demo_mix:
        Xs, ys = generar_sim(a.demo_mix, seed=1000 + a.seed)
        Xst, yst = generar_sim(max(200, a.demo_mix // 3), seed=2000 + a.seed)
        Xtr, ytr = np.concatenate([Xtr, Xs]), np.concatenate([ytr, ys])
        pruebas.append(("simulados", Xst, yst))
        print(f"  --demo-mix: +{a.demo_mix} tiros simulados en el entrenamiento "
              f"(prueba simulada aparte: {len(yst)})")
    print(f"  entrenamiento: {len(ytr)} tiros | prueba real: {0 if not hay_reales else len(yte)}")

    print("Entrenando en Keras...")
    W1, b1, W2, b2 = entrenar_keras(Xtr, ytr, a.seed, a.epocas, a.lr, a.l2)

    try:
        m = base.quantize(W1, b1, W2, b2, Xtr)
    except AssertionError as e:
        raise SystemExit(f"La cuantización del firmware falló ({e}). Prueba con --l2 más alto.")

    ruta_tfl = os.path.join(HERE, "hoopsense_int8.tflite")
    if a.no_exportar:
        # con --no-exportar no se toca el .tflite exportado: la conversión se prueba en un temporal
        import tempfile
        ruta_tfl = os.path.join(tempfile.gettempdir(), "hoopsense_int8_no_exportar.tflite")
    pred_tfl, bytes_tfl = tflite_int8(W1, b1, W2, b2, Xtr, ruta_tfl)

    print()
    print(f"{'prueba':<10} {'n':>4}  {'':<10} {'exactitud':>9} {'F1 anot.':>9} {'F1 macro':>9}")
    for nombre, X, y in pruebas:
        filas = [("float32", float_prob(X, W1, b1, W2, b2)),
                 ("int8 TFL", pred_tfl(X)),
                 ("int8 FW", firmware_prob(X, m))]
        for etiqueta, p in filas:
            acc, f1p, f1m = metricas(y, p)
            print(f"{nombre:<10} {len(y):>4}  {etiqueta:<10} {acc:>9.3f} {f1p:>9.3f} {f1m:>9.3f}")
        acuerdo = float(((filas[0][1] >= 0.5) == (filas[2][1] >= 0.5)).mean())
        print(f"{'':<16}acuerdo float32 vs firmware: {100 * acuerdo:.1f} %")
    base_may = max(yte.mean(), 1 - yte.mean()) if hay_reales else float("nan")
    if hay_reales:
        print(f"  línea base (clase mayoritaria en la prueba real): {base_may:.3f}")
    print(f"  m1={m['m1']} s1={m['s1']}  m2={m['m2']} s2={m['s2']}  | .tflite: {bytes_tfl} bytes")

    if a.no_exportar:
        print("No se exportó nada (--no-exportar).")
        return

    dir_fw = os.path.join(ROOT, "firmware", "hoopsense")
    base.write_headers(m, dir_fw)
    ruta_h = os.path.join(dir_fw, "model_weights.h")
    with open(ruta_h) as f:
        lineas = f.read().split("\n", 1)
    origen = (f"reales={len(yr)}" + (f" + simulados={a.demo_mix} (DEMO, no usar en el informe)"
                                     if a.demo_mix else ""))
    with open(ruta_h, "w") as f:
        f.write(f"/* generado por training/train_model.py ({origen}). No editar a mano. */\n" + lineas[1])
    with open(os.path.join(ROOT, "pc", "model.json"), "w") as f:
        json.dump({**m, "unidad": ref.UNIDAD}, f)      # escala de las características (1/64)
    guardar_float(W1, b1, W2, b2, a, os.path.join(ROOT, "pc", "model.json"))
    print(f"Escritos: firmware/hoopsense/model_weights.h, pc/model.json, training/hoopsense_int8.tflite,"
          f" training/modelo_float.json")
    print("Siguiente: python pc/selftest.py  (comprueba que el C y Python siguen dando lo mismo)")


if __name__ == "__main__":
    main()
