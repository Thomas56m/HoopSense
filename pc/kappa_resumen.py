"""Kappa de Cohen por serie y global entre los dos anotadores (Tabla VIII del paper).

    python pc/kappa_resumen.py
    python pc/kappa_resumen.py --salida dataset/logs/kappa_resumen.md

Junta todos los dataset/raw/<serie>_tiroNN_thomas.csv con su par _angel.csv (mismo número de
tiro), usa las tres categorías de kappa.py (1 entró, 0 falló, x falsa detección) y reporta por
tirador (S01, S02, S03) y en total: n, acuerdo observado Po, kappa y la escala de Landis y Koch.
También cuenta los tipos de desacuerdo y el acuerdo del cuadro de salida (sistema a 2 cuadros
o menos del anotador). No escribe ni cambia ninguna etiqueta.
"""
import argparse
import csv
import glob
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from kappa import kappa_cohen, interpretar   # noqa: E402


def leer(ruta):
    with open(ruta, newline="", encoding="utf-8-sig") as f:
        return {r["tiro"]: r for r in csv.DictReader(f)}


def pares(carpeta, a="thomas", b="angel"):
    """{tirador: [(fila_a, fila_b), ...]} para cada tiro presente en los dos archivos."""
    out = {}
    for ra in sorted(glob.glob(os.path.join(carpeta, f"S*_*_{a}.csv"))):
        rb = ra[:-len(f"_{a}.csv")] + f"_{b}.csv"
        if not os.path.exists(rb):
            continue
        tirador = os.path.basename(ra).split("_")[0]
        fa, fb = leer(ra), leer(rb)
        for k in fa:
            if k in fb:
                out.setdefault(tirador, []).append((fa[k], fb[k]))
    return out


def cuadro_ok(fila):
    """True/False si el anotador marcó un tiro (0/1) con cuadro propio; None si no aplica."""
    if fila.get("resultado") not in ("0", "1"):
        return None
    s, o = fila.get("cuadro_salida_sistema"), fila.get("cuadro_salida_ojo")
    if not s or not o:
        return None
    return abs(int(s) - int(o)) <= 2, int(s) == int(o)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Kappa por serie y global")
    ap.add_argument("--raw", default=os.path.join(ROOT, "dataset", "raw"))
    ap.add_argument("--salida", default=None, help="guarda la tabla en Markdown")
    a = ap.parse_args(argv)

    grupos = pares(a.raw)
    if not grupos:
        raise SystemExit("No hay pares *_thomas.csv / *_angel.csv en " + a.raw)
    L = ["| Serie | n | Po | kappa | Landis y Koch | Desacuerdos |", "|---|---:|---:|---:|---|---|"]
    todos = []
    for t in sorted(grupos):
        filas = grupos[t]
        ea = [x["resultado"].strip() or "x" for x, _ in filas]
        eb = [y["resultado"].strip() or "x" for _, y in filas]
        k, po, _ = kappa_cohen(ea, eb)
        des = Counter(f"{p}/{q}" for p, q in zip(ea, eb) if p != q)
        L.append(f"| {t} | {len(filas)} | {100 * po:.1f} % | {k:.4f} | {interpretar(k)} | "
                 f"{', '.join(f'{c}: {n}' for c, n in sorted(des.items())) or '-'} |")
        todos += filas
    ea = [x["resultado"].strip() or "x" for x, _ in todos]
    eb = [y["resultado"].strip() or "x" for _, y in todos]
    k, po, _ = kappa_cohen(ea, eb)
    L.append(f"| **Global** | {len(todos)} | {100 * po:.1f} % | {k:.4f} | {interpretar(k)} | "
             f"{sum(p != q for p, q in zip(ea, eb))} |")

    lineas = ["", "Cuadro de salida (sistema a 2 cuadros o menos del anotador):"]
    for i, quien in enumerate(("thomas", "angel")):
        res = [cuadro_ok(par[i]) for par in todos]
        res = [r for r in res if r is not None]
        if res:
            dentro = sum(r[0] for r in res)
            igual = sum(r[1] for r in res)
            lineas.append(f"  {quien}: {dentro}/{len(res)} dentro de 2 cuadros "
                          f"({igual} con el mismo cuadro del sistema)")
    texto = "\n".join(L + lineas)
    print(texto)
    if a.salida:
        with open(a.salida, "w", encoding="utf-8") as f:
            f.write("# Acuerdo entre anotadores\n\n" + texto + "\n")
        print(f"\nGuardado {a.salida}")


if __name__ == "__main__":
    main()
