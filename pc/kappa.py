"""Acuerdo entre dos anotadores (kappa de Cohen) y etiqueta final consensuada.

    python pc/kappa.py dataset/raw/S01_serie01_thomas.csv dataset/raw/S01_serie01_angel.csv

Hace cuatro cosas:
  1. Kappa de Cohen y % de acuerdo sobre la etiqueta de cada tiro detectado
     (categorías: 1 = entró, 0 = falló, x = no era un tiro / falsa detección).
  2. Acuerdo del cuadro de salida: diferencia entre anotadores y contra el sistema
     (criterio de la guía: el sistema a no más de 2 cuadros del ojo en 8 de 10 tiros).
  3. Lista los desacuerdos y los resuelve: en la terminal (por defecto) o con
     --preferir thomas|angel.
  4. Escribe dataset/raw/S01_serie01.csv (tiro,resultado,posicion,...) listo para
     volver a correr vision_extract.py. Antes guarda una copia S01_serie01.orig.csv
     del archivo original, una sola vez.

El CSV de salida tiene una fila por tiro DETECTADO, en el mismo orden en que
vision_extract.py los detecta, así cada etiqueta cae en su tiro. Las falsas
detecciones quedan con resultado vacío (train_model.py y el tablero las ignoran).
"""
import argparse
import csv
import math
import os
import shutil
import sys

CATEGORIAS = ("1", "0", "x")
COLUMNAS = ["tiro", "resultado", "posicion", "cuadro_salida_sistema", "cuadro_salida_ojo",
            "anotador", "nota"]


# ---------------------------------------------------------------- estadística

def kappa_cohen(a, b):
    """Kappa de Cohen entre dos listas de etiquetas del mismo largo.
    Devuelve (kappa, acuerdo_observado, acuerdo_esperado). kappa = nan si no está
    definido (los dos anotadores usaron una sola y la misma categoría en todo)."""
    if len(a) != len(b):
        raise ValueError("las dos listas deben tener el mismo largo")
    n = len(a)
    if n == 0:
        raise ValueError("no hay tiros para comparar")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    cats = sorted(set(a) | set(b))
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    if pe >= 1.0:
        return float("nan"), po, pe
    return (po - pe) / (1 - pe), po, pe


def interpretar(k):
    """Escala de Landis y Koch (1977)."""
    if math.isnan(k):
        return "no definido"
    if k < 0:
        return "peor que el azar"
    for limite, texto in ((0.20, "leve"), (0.40, "aceptable"), (0.60, "moderado"),
                          (0.80, "sustancial"), (1.0001, "casi perfecto")):
        if k <= limite:
            return texto
    return "casi perfecto"


def estadisticas_cuadros(filas_a, filas_b, tolerancia=2):
    """Diferencias de cuadro de salida. Devuelve un resumen con:
    n, entre_anotadores (media |a-b|), sistema_ok (tiros con el sistema a <= tolerancia
    del promedio de los dos ojos) y la lista de diferencias sistema - ojo."""
    dif_ab, dif_sis = [], []
    for fa, fb in zip(filas_a, filas_b):
        if fa["resultado"] == "x" or fb["resultado"] == "x":
            continue
        oa, ob = _entero(fa.get("cuadro_salida_ojo")), _entero(fb.get("cuadro_salida_ojo"))
        sis = _entero(fa.get("cuadro_salida_sistema"))
        if oa is None or ob is None:
            continue
        dif_ab.append(abs(oa - ob))
        if sis is not None:
            dif_sis.append(sis - (oa + ob) / 2)
    ok = sum(1 for d in dif_sis if abs(d) <= tolerancia)
    return {"n": len(dif_sis), "entre_anotadores": (sum(dif_ab) / len(dif_ab)) if dif_ab else None,
            "max_entre_anotadores": max(dif_ab) if dif_ab else None,
            "sistema_ok": ok, "dif_sistema": dif_sis}


# ---------------------------------------------------------------- archivos

def _entero(s):
    s = (s or "").strip()
    try:
        return int(round(float(s)))
    except ValueError:
        return None


def leer_anotacion(ruta):
    """Lee un CSV de etiquetar.py. Devuelve lista de filas ordenadas por tiro."""
    with open(ruta, newline="", encoding="utf-8-sig") as f:
        filas = [dict(r) for r in csv.DictReader(f)]
    if not filas:
        raise ValueError(f"{ruta} no tiene filas")
    faltan = [c for c in ("tiro", "resultado") if c not in filas[0]]
    if faltan:
        raise ValueError(f"{ruta}: faltan columnas {faltan}")
    for r in filas:
        r["resultado"] = (r.get("resultado") or "").strip().lower()
        if r["resultado"] == "" and (r.get("posicion") or "") == "falsa_deteccion":
            r["resultado"] = "x"
        if r["resultado"] not in CATEGORIAS:
            raise ValueError(f"{ruta}: tiro {r['tiro']} sin etiquetar (resultado='{r['resultado']}'); "
                             f"termina de etiquetar con etiquetar.py")
    return sorted(filas, key=lambda r: int(r["tiro"]))


def emparejar(filas_a, filas_b):
    ta = [r["tiro"] for r in filas_a]
    tb = [r["tiro"] for r in filas_b]
    if ta != tb:
        solo_a = sorted(set(ta) - set(tb), key=int)
        solo_b = sorted(set(tb) - set(ta), key=int)
        raise ValueError(f"los anotadores no etiquetaron los mismos tiros "
                         f"(solo en A: {solo_a}, solo en B: {solo_b})")
    return filas_a, filas_b


def consenso(filas_a, filas_b, decisiones):
    """Combina dos anotaciones. decisiones: lista (por tiro) con la categoría elegida
    cuando hubo desacuerdo, o None si estaban de acuerdo."""
    out = []
    for fa, fb, d in zip(filas_a, filas_b, decisiones):
        res = fa["resultado"] if d is None else d
        oa, ob = _entero(fa.get("cuadro_salida_ojo")), _entero(fb.get("cuadro_salida_ojo"))
        ojos = [o for o in (oa, ob) if o is not None]
        out.append({
            "tiro": fa["tiro"],
            "resultado": "" if res == "x" else res,
            "posicion": "falsa_deteccion" if res == "x" else (fa.get("posicion") or fb.get("posicion") or ""),
            "cuadro_salida_sistema": fa.get("cuadro_salida_sistema", ""),
            "cuadro_salida_ojo": str(round(sum(ojos) / len(ojos))) if ojos and res != "x" else "",
            "anotador": "consenso",
            "nota": "" if d is None else f"desacuerdo resuelto ({fa['resultado']} vs {fb['resultado']})",
        })
    return out


def escribir(filas, ruta):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        w.writeheader()
        for r in filas:
            w.writerow({c: r.get(c, "") for c in COLUMNAS})


def ruta_final(ruta_a):
    """dataset/raw/S01_serie01_thomas.csv -> dataset/raw/S01_serie01.csv"""
    d, nombre = os.path.split(ruta_a)
    base = nombre[:-4] if nombre.endswith(".csv") else nombre
    if "_" not in base:
        raise ValueError(f"no puedo deducir la serie de {nombre}")
    return os.path.join(d, base.rsplit("_", 1)[0] + ".csv")


# ---------------------------------------------------------------- principal

def preguntar(fa, fb, nombre_a, nombre_b):
    txt = {"1": "entró", "0": "falló", "x": "no era tiro"}
    while True:
        r = input(f"  tiro {fa['tiro']}: {nombre_a}={txt[fa['resultado']]}  {nombre_b}={txt[fb['resultado']]}"
                  f"  -> final (1/0/x, Enter = dejar sin etiqueta): ").strip().lower()
        if r in CATEGORIAS:
            return r
        if r == "":
            return "?"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Kappa de Cohen y etiqueta consensuada")
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--preferir", default=None,
                    help="nombre del anotador cuya etiqueta gana en los desacuerdos (sin preguntar)")
    ap.add_argument("--salida", default=None, help="por defecto dataset/raw/<serie>.csv")
    ap.add_argument("--solo-reporte", action="store_true", help="no escribe el CSV final")
    a = ap.parse_args(argv)

    fa, fb = emparejar(leer_anotacion(a.a), leer_anotacion(a.b))
    na = fa[0].get("anotador") or os.path.basename(a.a)
    nb = fb[0].get("anotador") or os.path.basename(a.b)
    la, lb = [r["resultado"] for r in fa], [r["resultado"] for r in fb]
    k, po, pe = kappa_cohen(la, lb)

    print(f"Tiros detectados comparados: {len(la)}  ({na} vs {nb})")
    print(f"  acuerdo observado: {100 * po:.1f} %   esperado por azar: {100 * pe:.1f} %")
    if math.isnan(k):
        print("  kappa: no definido (los dos usaron una sola y la misma etiqueta en todos los tiros;"
              " hace falta una serie con aciertos y fallos)")
    else:
        print(f"  kappa de Cohen: {k:.3f}  ({interpretar(k)}, escala de Landis y Koch)")
    for c, t in (("1", "entró"), ("0", "falló"), ("x", "no era tiro")):
        print(f"    {t:<12} {na}: {la.count(c):>3}   {nb}: {lb.count(c):>3}")

    est = estadisticas_cuadros(fa, fb)
    if est["n"]:
        print(f"Cuadro de salida ({est['n']} tiros válidos con cuadro de los dos):")
        print(f"  diferencia media entre anotadores: {est['entre_anotadores']:.1f} cuadros "
              f"(máx. {est['max_entre_anotadores']})")
        print(f"  sistema a <= 2 cuadros del ojo: {est['sistema_ok']}/{est['n']} "
              f"(la guía pide al menos 8 de 10)")

    desac = [i for i in range(len(la)) if la[i] != lb[i]]
    decisiones = [None] * len(la)
    if desac:
        print(f"Desacuerdos: {len(desac)} -> tiros {', '.join(fa[i]['tiro'] for i in desac)}")
        if a.solo_reporte:
            return 0
        for i in desac:
            if a.preferir:
                if a.preferir == na:
                    decisiones[i] = la[i]
                elif a.preferir == nb:
                    decisiones[i] = lb[i]
                else:
                    raise SystemExit(f"--preferir debe ser '{na}' o '{nb}'")
            elif sys.stdin.isatty():
                decisiones[i] = preguntar(fa[i], fb[i], na, nb)
            else:
                raise SystemExit("Hay desacuerdos y no hay terminal para preguntar. Usa --preferir.")
    else:
        print("Sin desacuerdos.")

    if a.solo_reporte:
        return 0
    final = consenso(fa, fb, [None if d is None else ("" if d == "?" else d) for d in decisiones])
    for r, d in zip(final, decisiones):
        if d == "?":
            r["resultado"], r["nota"] = "", "desacuerdo sin resolver"
    ruta = a.salida or ruta_final(a.a)
    if os.path.exists(ruta):
        copia = ruta[:-4] + ".orig.csv"
        if not os.path.exists(copia):
            shutil.copy2(ruta, copia)
            print(f"Copia del original: {copia}")
    escribir(final, ruta)
    validos = sum(1 for r in final if r["resultado"] in ("0", "1"))
    print(f"Escrito: {ruta} ({validos} tiros con etiqueta 0/1 de {len(final)})")
    print("Siguiente: volver a correr pc/vision_extract.py sobre el video para que tome estas etiquetas.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
