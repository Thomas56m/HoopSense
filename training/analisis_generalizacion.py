"""Análisis complementarios del modelo de HoopSense. No reentrena ni modifica el modelo desplegado
(pc/model.json, firmware/hoopsense/model_weights.h, training/hoopsense_int8.tflite).

    python training/analisis_generalizacion.py
    python training/analisis_generalizacion.py --permutaciones 500 --repeticiones 50

A. Modelo desplegado con etiquetas de consenso. Los modelos no cambian (int8 del firmware,
   float32, TFLite y la regresión logística de evaluar.py, entrenada como allí con las etiquetas
   del primer anotador); solo se reemplazan las etiquetas de la prueba S03 por las del consenso
   (dataset/raw/<serie>.csv) y se quitan los tiros que el consenso marcó como falsa detección.
B. Segundo tirador no visto. Regresión logística con etiquetas de consenso: S01+S02 -> S03 y
   S01+S03 -> S02 (el MLP desplegado no se puede probar en S02 porque se entrenó con él).
C. Modelo personal. Para S02 y S03 por separado, validación cruzada estratificada de 5 grupos,
   repetida con semillas fijas, de la misma regresión logística. Se reporta la media y la
   desviación de AUC, exactitud y F1 macro entre repeticiones, y una prueba de permutación
   (etiquetas barajadas dentro del tirador) para ver si el AUC supera al azar.
D. AUC de cada característica por separado (anotado contra fallado), por tirador y en total.

Todo usa la regresión logística de evaluar.py porque es determinista y no necesita TensorFlow.
Guarda training/analisis_generalizacion.md y .json.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "pc"))
sys.path.insert(0, HERE)
import train_model as TM    # noqa: E402
import evaluar as EV        # noqa: E402

CARACT = TM.CARACTERISTICAS


def etiqueta(v):
    v = (v or "").strip()
    return int(v) if v in ("0", "1") else None


def leer(dir_features, dir_raw):
    """Una fila por tiro detectado en S01-S03 con la etiqueta del primer anotador (la de los
    _tiros.csv) y la del consenso (dataset/raw/<serie>.csv, mismo número de tiro)."""
    filas = []
    for ruta in sorted(glob.glob(os.path.join(dir_features, "S0[0-9]_tiro[0-9][0-9]_tiros.csv"))):
        serie = os.path.basename(ruta)[:-len("_tiros.csv")]
        with open(ruta, newline="", encoding="utf-8-sig") as f:
            tiros = list(csv.DictReader(f))
        cons = {}
        ruta_c = os.path.join(dir_raw, serie + ".csv")
        if os.path.exists(ruta_c):
            with open(ruta_c, newline="", encoding="utf-8-sig") as f:
                cons = {int(r["tiro"]): etiqueta(r["resultado"]) for r in csv.DictReader(f)}
        for t in tiros:
            n = int(t["tiro"])
            filas.append({"serie": serie, "tirador": serie.split("_")[0], "tiro": n,
                          "x": [int(t[c]) for c in CARACT],
                          "y1": etiqueta(t["resultado"]), "yc": cons.get(n)})
    return filas


def matriz(filas, clave):
    f = [r for r in filas if r[clave] is not None]
    return (np.array([r["x"] for r in f], float), np.array([r[clave] for r in f], float),
            [r["tirador"] for r in f])


def fmt_res(nombre, r):
    lo, hi = r["exactitud_ic95"]
    return (f"| {nombre} | {r['n']} | {r['exactitud']:.3f} ({lo:.2f}–{hi:.2f}) | "
            f"{r['f1_macro']:.3f} | {r['auc']:.3f} |")


def cv_logistica(X, y, k, semilla):
    """Predicciones fuera de grupo de una validación cruzada estratificada de k grupos."""
    rng = np.random.default_rng(semilla)
    grupo = np.zeros(len(y), int)
    for c in (0, 1):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        grupo[idx] = np.arange(len(idx)) % k
    p = np.zeros(len(y))
    for g in range(k):
        te = grupo == g
        modelo = EV.RegresionLogistica().ajustar(X[~te], y[~te])
        p[te] = modelo.probabilidad(X[te])
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description="Análisis complementarios (sin reentrenar el desplegado)")
    ap.add_argument("--features", default=os.path.join(ROOT, "dataset", "features"))
    ap.add_argument("--raw", default=os.path.join(ROOT, "dataset", "raw"))
    ap.add_argument("--repeticiones", type=int, default=50)
    ap.add_argument("--permutaciones", type=int, default=500)
    ap.add_argument("--grupos", type=int, default=5)
    ap.add_argument("--salida", default=os.path.join(HERE, "analisis_generalizacion"))
    a = ap.parse_args(argv)

    filas = leer(a.features, a.raw)
    out, md = {}, ["# Análisis complementarios del modelo", ""]

    # ---------------- A. modelo desplegado con etiquetas de consenso
    X1, y1, g1 = matriz(filas, "y1")
    tr1 = np.array([g != "S03" for g in g1])
    rl = EV.RegresionLogistica().ajustar(X1[tr1], y1[tr1])          # igual que evaluar.py
    W, m, _ = EV.cargar_modelos(os.path.join(HERE, "modelo_float.json"),
                                os.path.join(ROOT, "pc", "model.json"))
    prueba = [r for r in filas if r["tirador"] == "S03"]
    cambios = {"anotado_a_fallado": 0, "fallado_a_anotado": 0, "a_falsa_deteccion": 0,
               "de_falsa_deteccion": 0}
    for r in prueba:
        if r["y1"] is not None and r["yc"] is None:
            cambios["a_falsa_deteccion"] += 1
        elif r["y1"] is None and r["yc"] is not None:
            cambios["de_falsa_deteccion"] += 1
        elif r["y1"] is not None and r["y1"] != r["yc"]:
            cambios["anotado_a_fallado" if r["y1"] == 1 else "fallado_a_anotado"] += 1
    md += ["## A. Modelo desplegado, prueba S03 con etiquetas de consenso", "",
           f"Cambios del consenso en la prueba: {cambios}. Los modelos son los mismos de "
           "`evaluacion.md`; solo cambian las etiquetas de la prueba.", "",
           "| Modelo | n | Exactitud (IC 95 %) | F1 macro | AUC |", "|---|---:|---|---:|---:|"]
    resA = {}
    for etiq, clave in (("primer anotador", "y1"), ("consenso", "yc")):
        f = [r for r in prueba if r[clave] is not None]
        Xt = np.array([r["x"] for r in f], float)
        yt = np.array([r[clave] for r in f], float)
        puntajes = {"MLP int8 (firmware)": EV.puntajes_int8(Xt, m),
                    "MLP float32": EV.puntajes_float(Xt, W),
                    "Regresión logística": rl.probabilidad(Xt)}
        try:
            from evaluar_tflite import puntajes_tflite
            puntajes["TFLite int8"] = puntajes_tflite(Xt, os.path.join(HERE, "hoopsense_int8.tflite"))[0]
        except Exception as e:                                         # sin intérprete instalado
            print("  (TFLite omitido:", e, ")")
        resA[etiq] = {k: EV.evaluar(yt, p) for k, p in puntajes.items()}
        for k, r in resA[etiq].items():
            md.append(fmt_res(f"{k}, etiquetas del {etiq}", r))
    out["A_desplegado_consenso"] = {"cambios_en_prueba": cambios, "resultados": resA}

    # ---------------- B. segundo tirador no visto (logística, consenso)
    Xc, yc, gc = matriz(filas, "yc")
    md += ["", "## B. Tirador no visto, regresión logística con etiquetas de consenso", "",
           "| Entrenamiento → prueba | n | Exactitud (IC 95 %) | F1 macro | AUC |",
           "|---|---:|---|---:|---:|"]
    resB = {}
    for prueba_t in ("S03", "S02"):
        te = np.array([g == prueba_t for g in gc])
        modelo = EV.RegresionLogistica().ajustar(Xc[~te], yc[~te])
        r = EV.evaluar(yc[te], modelo.probabilidad(Xc[te]))
        nombre = " + ".join(sorted(set(g for g, t in zip(gc, te) if not t))) + f" → {prueba_t}"
        resB[nombre] = r
        md.append(fmt_res(nombre, r))
    out["B_tirador_no_visto"] = resB

    # ---------------- C. modelo personal (CV dentro de cada tirador)
    md += ["", f"## C. Modelo personal: validación cruzada de {a.grupos} grupos dentro de cada tirador",
           "", f"Regresión logística, etiquetas de consenso, {a.repeticiones} repeticiones con semillas "
           f"0–{a.repeticiones - 1}. Prueba de permutación: {a.permutaciones} barajadas de las etiquetas "
           "dentro del tirador, una validación cruzada cada una (prueba conservadora). "
           "p = (1 + nº de AUC permutados ≥ AUC observado) / (1 + permutaciones).", "",
           "| Tirador | n (anotados) | AUC media ± DE | Exactitud media ± DE | F1 macro media ± DE | "
           "Clase mayoritaria | p (permutación) |", "|---|---:|---|---|---|---:|---:|"]
    resC = {}
    for t in ("S02", "S03"):
        sel = np.array([g == t for g in gc])
        X, y = Xc[sel], yc[sel]
        aucs, accs, f1s = [], [], []
        for s in range(a.repeticiones):
            r = EV.evaluar(y, cv_logistica(X, y, a.grupos, s))
            aucs.append(r["auc"]); accs.append(r["exactitud"]); f1s.append(r["f1_macro"])
        obs = float(np.mean(aucs))
        rng = np.random.default_rng(12345)
        nulos = []
        for i in range(a.permutaciones):
            yp = rng.permutation(y)
            nulos.append(EV.auc_roc(yp, cv_logistica(X, yp, a.grupos, 10_000 + i)))
        p = (1 + sum(v >= obs for v in nulos)) / (1 + a.permutaciones)
        may = max(y.mean(), 1 - y.mean())
        resC[t] = {"n": int(len(y)), "anotados": int(y.sum()), "auc_media": obs,
                   "auc_de": float(np.std(aucs)), "exactitud_media": float(np.mean(accs)),
                   "exactitud_de": float(np.std(accs)), "f1_macro_media": float(np.mean(f1s)),
                   "f1_macro_de": float(np.std(f1s)), "clase_mayoritaria": float(may),
                   "p_permutacion": float(p), "auc_nulo_media": float(np.mean(nulos))}
        md.append(f"| {t} | {len(y)} ({int(y.sum())}) | {obs:.3f} ± {np.std(aucs):.3f} | "
                  f"{np.mean(accs):.3f} ± {np.std(accs):.3f} | {np.mean(f1s):.3f} ± {np.std(f1s):.3f} | "
                  f"{may:.3f} | {p:.3f} |")
    out["C_modelo_personal"] = resC

    # ---------------- D. AUC por característica
    md += ["", "## D. AUC de cada característica sola (anotado contra fallado, etiquetas de consenso)", "",
           "AUC > 0,5: valores más altos en los anotados; < 0,5: más altos en los fallados. Descriptivo.",
           "", "| Característica | S02 | S03 | Todos |", "|---|---:|---:|---:|"]
    resD = {}
    for j, c in enumerate(CARACT):
        fila = {}
        for t in ("S02", "S03", "todos"):
            sel = np.ones(len(gc), bool) if t == "todos" else np.array([g == t for g in gc])
            fila[t] = float(EV.auc_roc(yc[sel], Xc[sel, j]))
        resD[c] = fila
        md.append(f"| {c} | {fila['S02']:.3f} | {fila['S03']:.3f} | {fila['todos']:.3f} |")
    out["D_auc_por_caracteristica"] = resD

    texto = "\n".join(md) + "\n"
    print(texto)
    with open(a.salida + ".md", "w", encoding="utf-8") as f:
        f.write(texto)
    with open(a.salida + ".json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Guardado {a.salida}.md y .json")


if __name__ == "__main__":
    main()
