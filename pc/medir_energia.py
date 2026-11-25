"""Energía por inferencia con el INA219 (Hito 5).

    python pc/medir_energia.py --preparar-sketch          # copia el núcleo junto a firmware/energia/
    python pc/medir_energia.py --segundos 60              # mide con el Arduino (busca el puerto solo)
    python pc/medir_energia.py --port COM3 --muestras 400
    python pc/medir_energia.py --simular                  # sin hardware, para probar todo

Lee las líneas  P,modo,mV,mA,mW,us_inferencia  de firmware/energia/energia.ino y calcula,
para REPOSO e INFER: media y desviación estándar de tensión (V), corriente (mA) y potencia (mW).
Con eso:
  potencia dinámica neta  = P_infer - P_reposo                     (mW)
  energía por inferencia  = P_infer x t_inferencia / 1000           (uJ; mW x us = nJ)
  energía neta            = (P_infer - P_reposo) x t_inferencia / 1000
Descarta la primera lectura después de cada cambio de fase (el INA219 promedia ~68 ms
y esa lectura mezcla las dos). Guarda el CSV crudo, el resumen en Markdown y en JSON.
"""
import argparse
import csv
import datetime
import json
import math
import os
import random
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODOS = ("REPOSO", "INFER")


# ---------------------------------------------------------------- lectura

def parsear(linea):
    """'P,INFER,9012,19.53,176.01,812' -> dict, o None si no es una línea de datos válida."""
    linea = linea.strip()
    if not linea.startswith("P,"):
        return None
    p = linea.split(",")
    if len(p) != 6 or p[1] not in MODOS:
        return None
    try:
        return {"modo": p[1], "mV": float(p[2]), "mA": float(p[3]), "mW": float(p[4]), "us": float(p[5])}
    except ValueError:
        return None


def recolectar(lineas, segundos=None, muestras=None, descartar=1, reloj=time.monotonic):
    """Recorre un iterable de líneas y devuelve las muestras válidas.
    Corta por tiempo (segundos) o por cantidad (muestras), lo que ocurra primero."""
    out, previo, saltar, t0 = [], None, 0, reloj()
    for linea in lineas:
        ahora = reloj() - t0
        if segundos is not None and ahora >= segundos:
            break
        m = parsear(linea)
        if m is None:
            continue
        if m["modo"] != previo:
            previo, saltar = m["modo"], descartar
        if saltar > 0:
            saltar -= 1
            continue
        m["t"] = round(ahora, 3)
        out.append(m)
        if muestras is not None and len(out) >= muestras:
            break
    return out


def lineas_serial(puerto, baudios=115200):
    import serial
    ser = serial.Serial(puerto, baudios, timeout=1)
    time.sleep(2)                       # el Uno se reinicia al abrir el puerto
    ser.reset_input_buffer()
    try:
        while True:
            yield ser.readline().decode(errors="ignore")
    finally:
        ser.close()


def lineas_simuladas(semilla=1, mv=9000.0, ma_reposo=14.2, ma_infer=19.6, us=812.0, por_fase=30):
    """Imita energia.ino: alterna fases de por_fase lecturas con ruido gaussiano."""
    rng = random.Random(semilla)
    yield "# HoopSense energia (simulado)"
    while True:
        for modo, ma in (("REPOSO", ma_reposo), ("INFER", ma_infer)):
            for i in range(por_fase):
                v = round(mv + rng.gauss(0, 4))
                a = round(ma + rng.gauss(0, 0.15), 2)
                if i == 0:                                  # lectura de transición
                    a = round((ma_reposo + ma_infer) / 2, 2)
                t = 0 if modo == "REPOSO" else round(us + rng.gauss(0, 2))
                yield f"P,{modo},{v:.0f},{a:.2f},{v * a / 1000:.2f},{t}"


# ---------------------------------------------------------------- cálculo

def media_desv(xs):
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(xs) / n
    s = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    return m, s


def resumir(muestras):
    """Estadística por modo y energía por inferencia."""
    r = {}
    for modo in MODOS:
        g = [m for m in muestras if m["modo"] == modo]
        V = media_desv([m["mV"] / 1000 for m in g])
        I = media_desv([m["mA"] for m in g])
        P = media_desv([m["mW"] for m in g])
        r[modo] = {"n": len(g), "V": V, "mA": I, "mW": P}
    us = media_desv([m["us"] for m in muestras if m["modo"] == "INFER" and m["us"] > 0])
    pr, pi = r["REPOSO"], r["INFER"]
    neta = pi["mW"][0] - pr["mW"][0]
    # error estándar de una diferencia de medias independientes
    ee_neta = math.sqrt((pi["mW"][1] ** 2 / max(pi["n"], 1)) + (pr["mW"][1] ** 2 / max(pr["n"], 1)))
    t = us[0]
    e_total = pi["mW"][0] * t / 1000 if not math.isnan(t) else float("nan")
    e_neta = neta * t / 1000 if not math.isnan(t) else float("nan")
    # coherencia: mW reportado vs V x I
    dif = [abs(m["mW"] - m["mV"] * m["mA"] / 1000) for m in muestras]
    return {"modos": r, "us_inferencia": us, "potencia_neta_mW": neta, "potencia_neta_ee_mW": ee_neta,
            "energia_total_uJ": e_total, "energia_neta_uJ": e_neta,
            "inferencias_por_s": (1e6 / t) if t and not math.isnan(t) else float("nan"),
            "max_dif_mW_vs_VxI": max(dif) if dif else 0.0}


def avisos(res):
    a = []
    for modo in MODOS:
        if res["modos"][modo]["n"] < 10:
            a.append(f"pocas muestras en {modo} ({res['modos'][modo]['n']})")
    if res["modos"]["REPOSO"]["n"] and res["modos"]["REPOSO"]["mA"][0] < 1:
        a.append("la corriente en reposo es casi 0: ¿el Uno se está alimentando por USB y no a "
                 "través del INA219?")
    if res["potencia_neta_mW"] <= 2 * res["potencia_neta_ee_mW"]:
        a.append("la potencia neta no se distingue del ruido (menos de 2 errores estándar)")
    if res["max_dif_mW_vs_VxI"] > 1.0:
        a.append(f"mW no coincide con V x I (dif. máx. {res['max_dif_mW_vs_VxI']:.2f} mW)")
    return a


def f(x, d=2):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def tabla_md(res, origen):
    r = res["modos"]
    L = [f"Origen: {origen}", "",
         "| Modo | n | Tensión (V) | Corriente (mA) | Potencia (mW) |",
         "|---|---:|---|---|---|"]
    for modo, nombre in (("REPOSO", "Reposo (CPU en idle)"), ("INFER", "Inferencia continua")):
        x = r[modo]
        L.append(f"| {nombre} | {x['n']} | {f(x['V'][0], 3)} ± {f(x['V'][1], 3)} | "
                 f"{f(x['mA'][0])} ± {f(x['mA'][1])} | {f(x['mW'][0])} ± {f(x['mW'][1])} |")
    us = res["us_inferencia"]
    L += ["", "| Métrica | Valor |", "|---|---|",
          f"| Tiempo por inferencia (MLP 8-8-1 int8) | {f(us[0], 1)} ± {f(us[1], 1)} µs |",
          f"| Inferencias por segundo | {f(res['inferencias_por_s'], 0)} |",
          f"| Potencia dinámica neta (INFER − REPOSO) | {f(res['potencia_neta_mW'])} ± "
          f"{f(res['potencia_neta_ee_mW'])} mW |",
          f"| Energía por inferencia (potencia total) | {f(res['energia_total_uJ'])} µJ |",
          f"| Energía neta por inferencia | {f(res['energia_neta_uJ'])} µJ |",
          "", "Valores: media ± desviación estándar (la potencia neta lleva su error estándar). "
          "Energía = potencia × tiempo por inferencia; mW × µs / 1000 = µJ. "
          "La potencia total incluye el regulador del Uno, el puente USB (ATmega16U2), el LED de encendido y el propio INA219."]
    return "\n".join(L)


def guardar(muestras, res, md, base):
    os.makedirs(os.path.dirname(base) or ".", exist_ok=True)
    with open(base + ".csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["t", "modo", "mV", "mA", "mW", "us"])
        w.writeheader()
        for m in muestras:
            w.writerow({k: m[k] for k in ("t", "modo", "mV", "mA", "mW", "us")})
    with open(base + ".md", "w", encoding="utf-8") as fh:
        fh.write("# Energía por inferencia (Hito 5)\n\n" + md + "\n")
    with open(base + ".json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)


def preparar_sketch():
    src = os.path.join(ROOT, "firmware", "hoopsense")
    dst = os.path.join(ROOT, "firmware", "energia")
    for n in ("hoopsense_core.c", "hoopsense_core.h", "model_weights.h", "hs_atan_lut.h"):
        shutil.copy2(os.path.join(src, n), os.path.join(dst, n))
        print(f"copiado {n} -> firmware/energia/")


# ---------------------------------------------------------------- principal

def main(argv=None):
    ap = argparse.ArgumentParser(description="Energía por inferencia con el INA219")
    ap.add_argument("--port", default="auto")
    ap.add_argument("--segundos", type=float, default=None, help="duración (por defecto 60 s)")
    ap.add_argument("--muestras", type=int, default=None, help="o parar tras M muestras válidas")
    ap.add_argument("--descartar", type=int, default=1, help="lecturas a saltar tras cada cambio de fase")
    ap.add_argument("--simular", action="store_true", help="sin hardware: datos sintéticos")
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--salida", default=None, help="ruta base sin extensión (por defecto dataset/energia/...)")
    ap.add_argument("--preparar-sketch", action="store_true")
    a = ap.parse_args(argv)

    if a.preparar_sketch:
        preparar_sketch()
        return 0

    if a.segundos is None and a.muestras is None:
        a.segundos = 60.0
    if a.simular:
        fuente = lineas_simuladas(a.semilla)
        origen = "simulado (no son mediciones reales)"
        seg = None                                       # en simulación manda la cantidad
        n = a.muestras or 300
    else:
        sys.path.insert(0, HERE)
        import ports
        puerto = ports.resolver(a.port)
        fuente = lineas_serial(puerto)
        origen = f"INA219 en {puerto}, {datetime.datetime.now():%Y-%m-%d %H:%M}"
        seg, n = a.segundos, a.muestras
        print(f"Midiendo {'%g s' % seg if seg else ''}{' / ' if seg and n else ''}{'%d muestras' % n if n else ''}"
              f" ... (cada fase dura 5 s)")

    muestras = recolectar(fuente, segundos=seg, muestras=n, descartar=a.descartar)
    if not muestras:
        raise SystemExit("No llegó ninguna línea P,... (¿sketch firmware/energia cargado? ¿INA219 conectado?)")
    res = resumir(muestras)
    md = tabla_md(res, origen)
    print()
    print(md)
    for x in avisos(res):
        print("  AVISO:", x)

    sello = "simulado" if a.simular else datetime.datetime.now().strftime("%Y%m%d_%H%M")
    base = a.salida or os.path.join(ROOT, "dataset", "energia", f"energia_{sello}")
    guardar(muestras, res, md, base)
    print(f"\nGuardado: {base}.csv, {base}.md y {base}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
