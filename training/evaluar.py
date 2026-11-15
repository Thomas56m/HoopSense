"""Evaluación completa del modelo de HoopSense para el informe.

    python training/evaluar.py
    python training/evaluar.py --umbral 0.5 --salida training/evaluacion

Necesita lo que deja training/train_model.py al exportar:
  pc/model.json                 modelo int8 (el mismo que corre en el Arduino)
  training/modelo_float.json    pesos float32 y la partición usada

Reporta sobre la PRUEBA (misma partición que train_model.py: por tirador si hay
2 o más, estratificada si hay uno):
  - exactitud (con intervalo de Wilson al 95 %), F1 macro, F1 de la clase anotado,
    AUC ROC y matriz de confusión, para int8 del firmware y float32;
  - líneas base: clase mayoritaria (del entrenamiento) y regresión logística sobre
    las mismas 8 características estandarizadas;
  - sensibilidad a la ventana después de la salida (1 a 5 cuadros): recalcula las
    características desde dataset/features/*_cuadros.csv con la lógica del Arduino.
    Para cada ventana muestra (a) el modelo desplegado, entrenado con 5 cuadros, y
    (b) una regresión logística reentrenada con esa ventana, que indica cuánta
    información hay disponible en ese momento.
Guarda <salida>.json y <salida>.md.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "pc"))
sys.path.insert(0, HERE)
import hoopsense_ref as ref        # noqa: E402
import train_model as TM           # noqa: E402

CARACT = TM.CARACTERISTICAS


# ---------------------------------------------------------------- métricas

def confusion(y, pred):
    """(VP, FP, FN, VN) con la clase positiva = anotado (1)."""
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    vp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    vn = int(((pred == 0) & (y == 0)).sum())
    return vp, fp, fn, vn


def f1(vp, fp, fn):
    return 0.0 if vp == 0 else 2 * vp / (2 * vp + fp + fn)


def auc_roc(y, puntaje):
    """AUC = probabilidad de que un anotado tenga más puntaje que un fallado
    (Mann-Whitney; los empates cuentan 1/2). nan si la prueba tiene una sola clase."""
    y = np.asarray(y).astype(int)
    s = np.asarray(puntaje, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    mayor = (pos[:, None] > neg[None, :]).sum()
    empate = (pos[:, None] == neg[None, :]).sum()
    return float((mayor + 0.5 * empate) / (len(pos) * len(neg)))


def wilson(aciertos, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = aciertos / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - m), min(1.0, c + m))


def evaluar(y, puntaje, umbral=0.5):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(puntaje, dtype=float) >= umbral).astype(int)
    vp, fp, fn, vn = confusion(y, pred)
    n = len(y)
    acc = (vp + vn) / n if n else float("nan")
    f1_pos, f1_neg = f1(vp, fp, fn), f1(vn, fn, fp)
    lo, hi = wilson(vp + vn, n)
    return {"n": n, "exactitud": acc, "exactitud_ic95": [lo, hi], "f1_macro": (f1_pos + f1_neg) / 2,
            "f1_anotado": f1_pos, "auc": auc_roc(y, puntaje),
            "confusion": {"VP": vp, "FP": fp, "FN": fn, "VN": vn}}


# ---------------------------------------------------------------- líneas base

class RegresionLogistica:
    """Regresión logística con L2, sobre características estandarizadas (media y desv. del
    entrenamiento). Descenso de gradiente en numpy: determinista y sin dependencias."""

    def __init__(self, l2=1e-2, lr=0.5, iteraciones=3000, balancear=True):
        self.l2, self.lr, self.it, self.balancear = l2, lr, iteraciones, balancear

    def ajustar(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        n = len(y)
        w = np.ones(n)
        if self.balancear and 0 < y.sum() < n:
            w = np.where(y == 1, n / (2 * y.sum()), n / (2 * (n - y.sum())))
        self.w, self.b = np.zeros(X.shape[1]), 0.0
        for _ in range(self.it):
            p = 1 / (1 + np.exp(-(Z @ self.w + self.b)))
            g = w * (p - y) / n
            self.w -= self.lr * (Z.T @ g + self.l2 * self.w)
            self.b -= self.lr * g.sum()
        return self

    def probabilidad(self, X):
        Z = (np.asarray(X, float) - self.mu) / self.sd
        return 1 / (1 + np.exp(-(Z @ self.w + self.b)))


def mayoritaria(y_entrenamiento, n):
    """Puntaje constante = la clase más frecuente del ENTRENAMIENTO."""
    c = 1 if np.mean(y_entrenamiento) >= 0.5 else 0
    return np.full(n, float(c)), c


# ---------------------------------------------------------------- datos

def leer_tiros(patron):
    """Igual que train_model.leer_reales (mismo orden y filtro) pero devuelve además
    la clave (serie, tiro) y el cuadro de salida de cada tiro."""
    X, y, grupos, claves, salidas = [], [], [], [], []
    for ruta in sorted(glob.glob(patron)):
        serie = os.path.basename(ruta)[:-len("_tiros.csv")]
        with open(ruta, newline="", encoding="utf-8-sig") as f:
            filas = list(csv.reader(f))
        if not filas:
            continue
        cab = filas[0]
        idx = [cab.index(c) for c in CARACT]
        i_res, i_tiro = cab.index("resultado"), cab.index("tiro")
        i_sal = cab.index("cuadro_salida") if "cuadro_salida" in cab else None
        for fila in filas[1:]:
            if not fila or fila[i_res].strip() not in ("0", "1"):
                continue
            X.append([int(fila[i]) for i in idx])
            y.append(int(fila[i_res]))
            grupos.append(serie.split("_")[0])
            claves.append((serie, int(fila[i_tiro])))
            salidas.append(int(fila[i_sal]) if i_sal is not None else None)
    return (np.array(X, dtype=np.float32).reshape(-1, 8), np.array(y, dtype=np.float32),
            grupos, claves, salidas)


def leer_cuadros(ruta):
    """Lista de tuplas (codo, rodilla, tronco, muneca, balon_x, balon_y) en orden."""
    with open(ruta, newline="", encoding="utf-8-sig") as f:
        return [tuple(int(r[c]) for c in ("codo", "rodilla", "tronco", "muneca", "balon_x", "balon_y"))
                for r in csv.DictReader(f)]


def extraer(frames, post):
    """Misma máquina de estados que hoopsense_ref.run / hoopsense_core.c, con la ventana
    después de la salida como parámetro. Devuelve [(cuadro_salida, feat), ...]."""
    out, estado, prev_sep, n_post = [], "IDLE", 0, 0
    snap = org = None
    t_sal = None
    for t, f in enumerate(frames):
        elbow, knee, torso, wrist, bx, by = f
        sep = by - wrist
        if estado == "IDLE":
            if prev_sep <= ref.THR and sep > ref.THR:
                lo = max(0, t - ref.W + 1)
                snap = (min(x[0] for x in frames[lo:t + 1]), elbow,
                        min(x[1] for x in frames[lo:t + 1]), torso, wrist)
                org, n_post, estado, t_sal = (bx, by), 0, "COLLECT", t
        elif estado == "COLLECT":
            n_post += 1
            if n_post == post:
                dx, dy = bx - org[0], by - org[1]
                out.append((t_sal, [snap[0], snap[1], snap[2], snap[3], snap[4],
                                    ref.angle_deg(dy, dx), ref.sat128(dx), ref.sat128(dy)]))
                estado = "REARM"
        elif sep <= ref.THR:
            estado = "IDLE"
        prev_sep = sep
    return out


def caracteristicas_por_ventana(patron_tiros, claves, salidas, post):
    """Para cada tiro etiquetado (en el orden de leer_tiros), sus 8 características con la
    ventana dada. None si ese tiro no se pudo recalcular."""
    cache = {}
    out = []
    for (serie, _), sal in zip(claves, salidas):
        if serie not in cache:
            ruta = os.path.join(os.path.dirname(patron_tiros), f"{serie}_cuadros.csv")
            if not os.path.exists(ruta):
                cache[serie] = None
            else:
                cache[serie] = {t: f for t, f in extraer(leer_cuadros(ruta), post)}
        tabla = cache[serie]
        out.append(None if tabla is None or sal is None else tabla.get(sal))
    return out


# ---------------------------------------------------------------- modelos

def cargar_modelos(ruta_float, ruta_int8):
    if not os.path.exists(ruta_float):
        raise SystemExit(f"No existe {ruta_float}. Corre training/train_model.py (sin --no-exportar) "
                         f"para generarlo junto con pc/model.json.")
    with open(ruta_float) as f:
        fl = json.load(f)
    m = ref.load_model(ruta_int8)
    if fl.get("model_json") and fl["model_json"] != TM.huella(ruta_int8):
        print("  AVISO: modelo_float.json no corresponde al pc/model.json actual "
              "(se reexportó uno sin el otro). Vuelve a correr train_model.py.")
    W = (np.array(fl["W1"]), np.array(fl["b1"]), np.array(fl["W2"]), fl["b2"])
    return W, m, fl


def puntajes_int8(X, m):
    return TM.firmware_prob(X, m)


def puntajes_float(X, W):
    return TM.float_prob(np.asarray(X, float), *W)


# ---------------------------------------------------------------- reporte

def fmt(x, d=3):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def tabla_md(filas):
    L = ["| Modelo | n | Exactitud (IC 95 %) | F1 macro | F1 anotado | AUC | VP | FP | FN | VN |",
         "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for nombre, r in filas:
        c = r["confusion"]
        lo, hi = r["exactitud_ic95"]
        L.append(f"| {nombre} | {r['n']} | {fmt(r['exactitud'])} ({fmt(lo, 2)}–{fmt(hi, 2)}) | "
                 f"{fmt(r['f1_macro'])} | {fmt(r['f1_anotado'])} | {fmt(r['auc'])} | "
                 f"{c['VP']} | {c['FP']} | {c['FN']} | {c['VN']} |")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluación del modelo de HoopSense")
    ap.add_argument("--csv", default=None, help="por defecto, el que usó train_model.py")
    ap.add_argument("--modelo-float", default=os.path.join(HERE, "modelo_float.json"))
    ap.add_argument("--modelo-int8", default=os.path.join(ROOT, "pc", "model.json"))
    ap.add_argument("--umbral", type=float, default=0.5)
    ap.add_argument("--salida", default=os.path.join(HERE, "evaluacion"))
    a = ap.parse_args(argv)

    W, m, fl = cargar_modelos(a.modelo_float, a.modelo_int8)
    part = fl.get("particion", {})
    patron = a.csv or part.get("csv") or os.path.join(ROOT, "dataset", "features", "*_tiros.csv")
    X, y, grupos, claves, salidas = leer_tiros(patron)
    if len(y) < 4 or not (0 < y.sum() < len(y)):
        raise SystemExit(f"Hacen falta tiros reales etiquetados de las dos clases (hay {len(y)}, "
                         f"{int(y.sum())} anotados). Etiqueta con pc/etiquetar.py y pc/kappa.py.")
    tr, te = TM.separar(X, y, grupos, part.get("frac_prueba", 0.25), part.get("seed", 0),
                        part.get("tirador_prueba"))
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    print(f"Tiros reales: {len(y)} | entrenamiento {len(ytr)} | prueba {len(yte)} "
          f"({int(yte.sum())} anotados, {int(len(yte) - yte.sum())} fallados)")
    if fl.get("demo_mix"):
        print(f"  AVISO: el modelo se entrenó con --demo-mix {fl['demo_mix']} (datos simulados).")
    if len(set(yte.astype(int))) < 2:
        print("  AVISO: la prueba tiene una sola clase; AUC y F1 de una clase no están definidos.")

    p_int8 = puntajes_int8(Xte, m)
    p_float = puntajes_float(Xte, W)
    rl = RegresionLogistica().ajustar(Xtr, ytr)
    p_rl = rl.probabilidad(Xte)
    p_may, clase_may = mayoritaria(ytr, len(yte))

    res = {"int8_firmware": evaluar(yte, p_int8, a.umbral),
           "float32": evaluar(yte, p_float, a.umbral),
           "regresion_logistica": evaluar(yte, p_rl, a.umbral),
           "clase_mayoritaria": evaluar(yte, p_may, a.umbral)}
    acuerdo = float(((p_int8 >= a.umbral) == (p_float >= a.umbral)).mean())
    nombres = [("MLP int8 (firmware)", "int8_firmware"), ("MLP float32", "float32"),
               ("Regresión logística", "regresion_logistica"),
               (f"Clase mayoritaria ({'anotado' if clase_may else 'fallado'})", "clase_mayoritaria")]
    t1 = tabla_md([(n, res[k]) for n, k in nombres])
    print()
    print(t1)
    print(f"\nAcuerdo int8 vs float32 en la prueba: {100 * acuerdo:.1f} %")

    # ---- ventana después de la salida
    ventana = []
    for post in range(1, ref.POST + 1):
        feats = caracteristicas_por_ventana(patron, claves, salidas, post)
        ok = np.array([f is not None for f in feats])
        if not ok.any():
            ventana = None
            break
        Xp = np.array([f if f is not None else [0] * 8 for f in feats], dtype=np.float32)
        mtr, mte = tr & ok, te & ok
        fila = {"cuadros": post, "ms": round(1000 * post / 30), "n_prueba": int(mte.sum())}
        if mte.sum() and len(set(y[mtr].astype(int))) == 2:
            fila["desplegado_int8"] = evaluar(y[mte], puntajes_int8(Xp[mte], m), a.umbral)
            rl_p = RegresionLogistica().ajustar(Xp[mtr], y[mtr])
            fila["logistica_reentrenada"] = evaluar(y[mte], rl_p.probabilidad(Xp[mte]), a.umbral)
        ventana.append(fila)

    t2 = None
    if ventana is None:
        print("\nVentana post-salida: no encontré dataset/features/*_cuadros.csv; se omite.")
    else:
        L = ["| Cuadros tras la salida | ms | n | Exactitud int8 desplegado | F1 macro int8 | "
             "Exactitud logística reentrenada | F1 macro logística |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
        for f in ventana:
            d, l = f.get("desplegado_int8"), f.get("logistica_reentrenada")
            L.append(f"| {f['cuadros']} | {f['ms']} | {f['n_prueba']} | "
                     f"{fmt(d['exactitud'] if d else None)} | {fmt(d['f1_macro'] if d else None)} | "
                     f"{fmt(l['exactitud'] if l else None)} | {fmt(l['f1_macro'] if l else None)} |")
        t2 = "\n".join(L)
        print("\nSensibilidad a la ventana después de la salida (a 30 fps):")
        print(t2)
        print("El modelo desplegado se entrenó con 5 cuadros; con menos, las velocidades del balón "
              "salen más pequeñas, por eso se muestra también una logística reentrenada.")

    resumen = {"n_total": int(len(y)), "n_entrenamiento": int(len(ytr)), "n_prueba": int(len(yte)),
               "umbral": a.umbral, "particion": part, "demo_mix": fl.get("demo_mix", 0),
               "acuerdo_int8_float": acuerdo, "resultados": res, "ventana": ventana,
               "logistica_coeficientes": dict(zip(CARACT, [float(v) for v in rl.w]))}
    with open(a.salida + ".json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False, allow_nan=True)
    md = ["# Evaluación del modelo", "",
          f"Tiros reales: {len(y)} (entrenamiento {len(ytr)}, prueba {len(yte)}). Umbral {a.umbral}.", "",
          t1, "", f"Acuerdo int8 vs float32: {100 * acuerdo:.1f} %", ""]
    if t2:
        md += ["## Ventana después de la salida", "", t2, ""]
    with open(a.salida + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\nGuardado: {a.salida}.json y {a.salida}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
