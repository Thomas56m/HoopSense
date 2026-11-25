"""Validación cruzada del MLP 8-8-1 sobre los tiradores de entrenamiento (S01 y S02).

Completa la partición train/val/test. El modelo desplegado se entrena con los 65 tiros de S01+S02
y se prueba en S03, que nunca ve. Con tan pocos tiros no se apartó un bloque fijo de validación,
así que aquí se estima la validación con 5 pliegues estratificados, repetidos, dentro de esos
65 tiros. La configuración es la misma de train_model.py (H=8, 400 épocas, lr 0,01, L2 1e-3,
pesos por clase) y no se ajusta nada con estos números.

    python training/validacion_cruzada.py                (entorno con TensorFlow: hoopsense-train)
    python training/validacion_cruzada.py --repeticiones 2   (más rápido)
    python training/validacion_cruzada.py --solo-diagnostico (sin TensorFlow: rehace solo el diagnóstico
                                                              y reutiliza el MLP del .json anterior)

Además del MLP hace un diagnóstico con la regresión logística de evaluar.py sobre los mismos
pliegues (numpy, sin TensorFlow): etiquetas del primer anotador frente al consenso, S01+S02 frente
a solo S02, y una prueba de permutación (mismas cuentas con las etiquetas barajadas) para saber
qué AUC da el procedimiento cuando no hay ninguna relación entre características y resultado.

No escribe pesos ni toca el firmware, pc/model.json ni el .tflite. Solo deja
training/validacion_cruzada.md y training/validacion_cruzada.json.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)


def pliegues_estratificados(y, k, seed):
    """Lista de k arreglos de índices de validación; cada clase se reparte por igual."""
    rng = np.random.default_rng(seed)
    pl = [[] for _ in range(k)]
    for c in (0, 1):
        idx = np.where(np.asarray(y).astype(int) == c)[0]
        rng.shuffle(idx)
        for i, j in enumerate(idx):
            pl[i % k].append(int(j))
    return [np.array(sorted(p), dtype=int) for p in pl]


def auc(y, p):
    """AUC por rangos (Mann-Whitney), con empates a la mitad."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    mayor = (pos[:, None] > neg[None, :]).sum()
    igual = (pos[:, None] == neg[None, :]).sum()
    return float((mayor + 0.5 * igual) / (len(pos) * len(neg)))


def resumen(v):
    v = [x for x in v if not math.isnan(x)]
    if not v:
        return None
    m = float(np.mean(v))
    return dict(n=len(v), media=m, de=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                min=float(min(v)), max=float(max(v)))


def cv_logistica_auc(X, y, repeticiones, pliegues):
    """AUC por pliegue de la regresión logística de evaluar.py, con los mismos pliegues del MLP."""
    import evaluar as EV
    a = []
    for r in range(repeticiones):
        for val in pliegues_estratificados(y, pliegues, seed=r):
            ent = np.setdiff1d(np.arange(len(y)), val)
            p = EV.RegresionLogistica().ajustar(X[ent], y[ent]).probabilidad(X[val])
            a.append(auc(y[val], p))
    return resumen(a)


def diagnostico(a):
    import analisis_generalizacion as A
    filas = A.leer(os.path.join(ROOT, "dataset", "features"), os.path.join(ROOT, "dataset", "raw"))
    out = {"configuraciones": []}
    for clave, etiqueta in (("y1", "primer anotador (las del modelo desplegado)"), ("yc", "consenso")):
        X, y, g = A.matriz(filas, clave)
        g = np.array(g)
        y = y.astype(int)
        for sub, m in (("S01+S02", g != a.tirador_prueba), ("solo S02", g == "S02")):
            out["configuraciones"].append(dict(etiquetas=etiqueta, tiradores=sub, n=int(m.sum()),
                                               anotados=int(y[m].sum()),
                                               auc=cv_logistica_auc(X[m], y[m], a.repeticiones, a.pliegues)))
    X, y, g = A.matriz(filas, "y1")
    m = np.array(g) != a.tirador_prueba
    X, y = X[m], y[m].astype(int)
    real = out["configuraciones"][0]["auc"]["media"]
    rng = np.random.default_rng(0)
    nulo = [cv_logistica_auc(X, rng.permutation(y), a.repeticiones, a.pliegues)["media"]
            for _ in range(a.permutaciones)]
    out["permutacion"] = dict(permutaciones=a.permutaciones, real=real, media=float(np.mean(nulo)),
                              p2_5=float(np.percentile(nulo, 2.5)), p97_5=float(np.percentile(nulo, 97.5)),
                              p_unilateral_menor=float((1 + sum(v <= real for v in nulo)) / (1 + len(nulo))))
    return out


def render(res, a):
    def fm(e):
        return f"{e['media']:.3f} ± {e['de']:.3f}" if e else "-"
    md = ["# Validación cruzada del MLP sobre los tiradores de entrenamiento", "",
          f"{res['pliegues']} pliegues estratificados × {res['repeticiones']} repeticiones sobre los {res['tiros']} "
          f"tiros de entrenamiento ({res['anotados']} anotados). Misma configuración de `train_model.py` (H=8, "
          f"{res['config']['epocas']} épocas, lr {res['config']['lr']}, L2 {res['config']['l2']}, pesos por clase); "
          f"no se ajustó nada con estos números. El tirador {a.tirador_prueba} no entra. "
          "Media ± desviación estándar entre pliegues.", "",
          "| Modelo | Exactitud | F1 macro | AUC |", "|---|---|---|---|"]
    for k, d in res["metricas"].items():
        md.append(f"| {k} | {fm(d['exactitud'])} | {fm(d['f1_macro'])} | {fm(d['auc'])} |")
    md += ["", f"Clase mayoritaria en estos tiros: {res['mayoritaria']:.3f}. "
           f"Acuerdo float32 vs firmware: {fm(res['acuerdo_float_vs_firmware'])}. "
           f"Pliegues en que falló la cuantización del firmware: {res['cuantizacion_fallida']}."]
    d = res.get("diagnostico")
    if d:
        md += ["", "## Diagnóstico con regresión logística (mismos pliegues, sin TensorFlow)", "",
               "| Etiquetas | Tiradores | n | Anotados | AUC |", "|---|---|---:|---:|---|"]
        for c in d["configuraciones"]:
            md.append(f"| {c['etiquetas']} | {c['tiradores']} | {c['n']} | {c['anotados']} | {fm(c['auc'])} |")
        p = d["permutacion"]
        md += ["", f"Prueba de permutación ({p['permutaciones']} veces con las etiquetas del primer anotador "
               f"barajadas, S01+S02): el mismo procedimiento da un AUC medio de {p['media']:.3f}, con el 95 % "
               f"entre {p['p2_5']:.3f} y {p['p97_5']:.3f}. El valor real es {p['real']:.3f} "
               f"(p unilateral de quedar tan bajo o más = {p['p_unilateral_menor']:.3f})."]
    return "\n".join(md) + "\n"


def escribir(res, a):
    with open(a.salida + ".json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    md = render(res, a)
    with open(a.salida + ".md", "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)


def main():
    ap = argparse.ArgumentParser(description="Validación cruzada del MLP sobre S01+S02")
    ap.add_argument("--csv", default=os.path.join(ROOT, "dataset", "features", "*_tiros.csv"))
    ap.add_argument("--tirador-prueba", default="S03")
    ap.add_argument("--pliegues", type=int, default=5)
    ap.add_argument("--repeticiones", type=int, default=5)
    ap.add_argument("--epocas", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--permutaciones", type=int, default=200)
    ap.add_argument("--solo-diagnostico", action="store_true",
                    help="no entrena el MLP: toma sus resultados del .json anterior y rehace el diagnóstico")
    ap.add_argument("--salida", default=os.path.join(HERE, "validacion_cruzada"))
    a = ap.parse_args()
    if a.solo_diagnostico:
        with open(a.salida + ".json", encoding="utf-8") as fh:
            res = json.load(fh)
        a.pliegues, a.repeticiones = res["pliegues"], res["repeticiones"]
        res["diagnostico"] = diagnostico(a)
        escribir(res, a)
        return

    import train_model as T                     # importa TensorFlow solo al entrenar
    import make_placeholder_model as base
    X, y, grupos, _ = T.leer_reales(a.csv)
    tr = np.array([g != a.tirador_prueba for g in grupos])
    X, y = X[tr], y[tr]
    print(f"Tiros de entrenamiento: {len(y)} ({int(y.sum())} anotados, {int(len(y) - y.sum())} fallados), "
          f"tiradores {sorted(set(g for g in grupos if g != a.tirador_prueba))}")

    filas = {"float32": {"exactitud": [], "f1_macro": [], "auc": []},
             "int8_firmware": {"exactitud": [], "f1_macro": [], "auc": []}}
    acuerdo, fallos, t0 = [], 0, time.time()
    for r in range(a.repeticiones):
        for f, val in enumerate(pliegues_estratificados(y, a.pliegues, seed=r)):
            ent = np.setdiff1d(np.arange(len(y)), val)
            W1, b1, W2, b2 = T.entrenar_keras(X[ent], y[ent], 1000 * r + f, a.epocas, a.lr, a.l2)
            pf = T.float_prob(X[val], W1, b1, W2, b2)
            try:
                m = base.quantize(W1, b1, W2, b2, X[ent])
                pq = T.firmware_prob(X[val], m)
            except AssertionError:
                fallos += 1
                pq = None
            for nombre, p in (("float32", pf), ("int8_firmware", pq)):
                if p is None:
                    continue
                acc, _, f1m = T.metricas(y[val], p)
                filas[nombre]["exactitud"].append(acc)
                filas[nombre]["f1_macro"].append(f1m)
                filas[nombre]["auc"].append(auc(y[val], p))
            if pq is not None:
                acuerdo.append(float(((pf >= 0.5) == (pq >= 0.5)).mean()))
            print(f"  repetición {r + 1}, pliegue {f + 1}: n_val={len(val)} "
                  f"exactitud float32={filas['float32']['exactitud'][-1]:.3f}", flush=True)

    res = dict(tiros=len(y), anotados=int(y.sum()), pliegues=a.pliegues, repeticiones=a.repeticiones,
               config=dict(H=8, epocas=a.epocas, lr=a.lr, l2=a.l2),
               mayoritaria=float(max(y.mean(), 1 - y.mean())),
               cuantizacion_fallida=fallos, acuerdo_float_vs_firmware=resumen(acuerdo),
               metricas={k: {m: resumen(v) for m, v in d.items()} for k, d in filas.items()},
               segundos=round(time.time() - t0, 1))
    res["diagnostico"] = diagnostico(a)
    escribir(res, a)


if __name__ == "__main__":
    main()
