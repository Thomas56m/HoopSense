"""Latencia de procesamiento en el Arduino, a partir de las respuestas de send_file.py.

    python pc/analizar_latencia.py                              # busca dataset/logs/resp*.csv, resp*.csv
    python pc/analizar_latencia.py resp01.csv resp02.csv
    python pc/analizar_latencia.py --simular                    # vista previa sin hardware

Entrada: cada línea de send_file.py es  R,prob,f0,...,f7,us  (sin encabezado); la última
columna es el tiempo en microsegundos que midió el Arduino con micros() alrededor de
hs_feed_byte() en el cuadro que cierra el tiro (máquina de estados + 8 características +
inferencia int8). También acepta CSV con encabezado y una columna us / microsegundos /
latencia_us / dt / dt_us / us_inferencia.

Salida (por defecto en dataset/logs/):
  latencia_inferencia.png   histograma con media y p95
  latencia_inferencia.md    tabla por serie y global
  latencia_inferencia.json
El presupuesto de tiempo real es un cuadro a 30 fps: 33 333 us.
Nota: micros() del ATmega328P a 16 MHz avanza de 4 en 4 us.
"""
import argparse
import csv
import glob
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PRESUPUESTO_US = 1e6 / 30
COLUMNAS_US = ("us", "microsegundos", "latencia_us", "dt", "dt_us", "us_inferencia")
PATRONES = (os.path.join(ROOT, "dataset", "logs", "resp*.csv"), os.path.join(ROOT, "resp*.csv"))


# ---------------------------------------------------------------- lectura

def leer_latencias(ruta):
    """Lista de latencias (us) de un archivo de send_file.py o de un CSV con encabezado."""
    with open(ruta, newline="", encoding="utf-8-sig") as f:
        filas = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
    if not filas:
        return []
    if filas[0][0].strip() == "R":                       # formato de send_file.py
        out = []
        for r in filas:
            if r[0].strip() == "R" and len(r) >= 3:
                try:
                    out.append(float(r[-1]))
                except ValueError:
                    pass
        return out
    cab = [c.strip().lower() for c in filas[0]]
    col = next((cab.index(c) for c in COLUMNAS_US if c in cab), None)
    if col is None:
        raise ValueError(f"{ruta}: no encontré una columna de latencia ({', '.join(COLUMNAS_US)})")
    out = []
    for r in filas[1:]:
        try:
            out.append(float(r[col]))
        except (ValueError, IndexError):
            pass
    return out


def buscar_archivos(argumentos):
    rutas = []
    for a in (argumentos or PATRONES):
        encontrados = sorted(glob.glob(a))
        rutas += encontrados if encontrados else ([a] if argumentos and os.path.exists(a) else [])
    vistos, out = set(), []
    for r in rutas:
        k = os.path.abspath(r)
        if k not in vistos:
            vistos.add(k)
            out.append(r)
    return out


def simular(n_series=3, n=200, semilla=1):
    """Latencias con forma realista: base ~900 us, cuantizadas a 4 us, con cola corta."""
    rng = random.Random(semilla)
    series = []
    for s in range(n_series):
        base = 905 + 6 * s
        xs = []
        for _ in range(n):
            v = base + rng.gauss(0, 9)
            if rng.random() < 0.03:                      # interrupción del serial o de Timer0
                v += rng.uniform(15, 60)
            xs.append(4 * round(v / 4))
        series.append((f"sim_serie{s + 1:02d}", xs))
    return series


# ---------------------------------------------------------------- estadística

def percentil(xs, p):
    """Interpolación lineal entre rangos (igual que numpy.percentile por defecto)."""
    if not xs:
        return float("nan")
    s = sorted(xs)
    pos = (len(s) - 1) * p / 100
    i = int(math.floor(pos))
    j = min(i + 1, len(s) - 1)
    return s[i] + (s[j] - s[i]) * (pos - i)


def estadisticas(xs, presupuesto=PRESUPUESTO_US):
    n = len(xs)
    if n == 0:
        return {"n": 0}
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    e = {"n": n, "media": m, "desv": sd, "p50": percentil(xs, 50), "p95": percentil(xs, 95),
         "p99": percentil(xs, 99), "min": min(xs), "max": max(xs)}
    e["ms"] = {k: e[k] / 1000 for k in ("media", "desv", "p50", "p95", "p99", "min", "max")}
    e["presupuesto_us"] = presupuesto
    e["margen_us_p99"] = presupuesto - e["p99"]
    e["margen_us_max"] = presupuesto - e["max"]
    e["uso_presupuesto_max"] = e["max"] / presupuesto
    e["sobre_presupuesto"] = sum(1 for x in xs if x > presupuesto)
    return e


def analizar(series, presupuesto=PRESUPUESTO_US):
    por_serie = [(nombre, estadisticas(xs, presupuesto)) for nombre, xs in series if xs]
    todos = [x for _, xs in series for x in xs]
    return {"series": dict(por_serie), "global": estadisticas(todos, presupuesto),
            "presupuesto_us": presupuesto, "fps": 1e6 / presupuesto}


# ---------------------------------------------------------------- salida

def _f(x, d=1):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:,.{d}f}".replace(",", " ")


def tabla_md(res, origen):
    filas = list(res["series"].items()) + [("**Global**", res["global"])]
    L = [f"Origen: {origen}", "",
         "| Serie | n | Media (µs) | Desv. (µs) | p50 | p95 | p99 | Mín | Máx | Máx (ms) |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for nombre, e in filas:
        if not e.get("n"):
            continue
        L.append(f"| {nombre} | {e['n']} | {_f(e['media'])} | {_f(e['desv'])} | {_f(e['p50'])} | "
                 f"{_f(e['p95'])} | {_f(e['p99'])} | {_f(e['min'], 0)} | {_f(e['max'], 0)} | "
                 f"{_f(e['ms']['max'], 3)} |")
    g = res["global"]
    L += ["", f"Presupuesto de tiempo real: un cuadro a {res['fps']:.0f} fps = {_f(res['presupuesto_us'], 0)} µs.",
          f"Peor caso medido: {_f(g['max'], 0)} µs = {100 * g['uso_presupuesto_max']:.2f} % del cuadro; "
          f"margen frente al p99: {_f(g['margen_us_p99'], 0)} µs; tiros sobre el presupuesto: "
          f"{g['sobre_presupuesto']} de {g['n']}.",
          "", "Tiempo medido por el Arduino con micros() (resolución 4 µs) alrededor de hs_feed_byte() en el "
          "cuadro que cierra cada tiro: máquina de estados, 8 características e inferencia int8. "
          "No incluye la visión en el computador ni la transmisión serial."]
    return "\n".join(L)


def grafica(series, res, ruta, titulo="Latencia en el Arduino por tiro"):
    """Histograma global con media y p95; si hay varias series, un panel con p50–p95 por serie."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib no está instalado (pip install matplotlib); no se generó la gráfica.")
        return None

    SUP, TXT, TXT2, GRID, AZUL = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1", "#2a78d6"
    todos = [x for _, xs in series for x in xs]
    g = res["global"]
    varias = len(res["series"]) > 1
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TXT2,
                         "xtick.color": TXT2, "ytick.color": TXT2, "text.color": TXT})
    fig, ejes = plt.subplots(1, 2 if varias else 1, figsize=(10 if varias else 7, 4.2),
                             gridspec_kw={"width_ratios": [3, 2]} if varias else None,
                             facecolor=SUP)
    ax = ejes[0] if varias else ejes
    ax.set_facecolor(SUP)

    lo, hi = min(todos), max(todos)
    ancho = 4.0                                           # resolución de micros()
    nb = max(1, int(math.ceil((hi - lo) / ancho)) + 1)
    if nb > 60:
        ancho = (hi - lo) / 60
        nb = 61
    bordes = [lo - ancho / 2 + i * ancho for i in range(nb + 1)]
    ax.hist(todos, bins=bordes, color=AZUL, edgecolor=SUP, linewidth=1.0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ytop = ax.get_ylim()[1]
    ax.axvline(g["media"], color=TXT, linewidth=1.6)
    ax.axvline(g["p95"], color=TXT2, linewidth=1.6, linestyle=(0, (4, 3)))
    ax.text(g["media"], ytop * 0.98, f" media {g['media']:.0f} µs", ha="left", va="top", fontsize=9, color=TXT)
    ax.text(g["p95"], ytop * 0.86, f" p95 {g['p95']:.0f} µs", ha="left", va="top", fontsize=9, color=TXT2)
    ax.set_xlabel("Latencia por tiro (µs)")
    ax.set_ylabel("Tiros")
    ax.set_title(f"{titulo}  (n = {g['n']})", loc="left", fontsize=11, color=TXT)
    ax.annotate(f"Peor caso {g['max']:.0f} µs = {100 * g['uso_presupuesto_max']:.1f} % del cuadro a 30 fps "
                f"({PRESUPUESTO_US:,.0f} µs)".replace(",", " "),
                xy=(0, -0.24), xycoords="axes fraction", fontsize=9, color=TXT2)

    if varias:
        ax2 = ejes[1]
        ax2.set_facecolor(SUP)
        nombres = list(res["series"].keys())
        for i, n in enumerate(nombres):
            e = res["series"][n]
            ax2.plot([e["p50"], e["p95"]], [i, i], color=AZUL, linewidth=2, solid_capstyle="round")
            ax2.plot([e["p50"]], [i], "o", color=AZUL, markersize=8, markeredgecolor=SUP, markeredgewidth=2)
            ax2.text(e["p95"], i, f"  {e['p95']:.0f}", va="center", fontsize=8, color=TXT2)
        ax2.set_yticks(range(len(nombres)))
        ax2.set_yticklabels(nombres)
        ax2.invert_yaxis()
        ax2.grid(axis="x", color=GRID, linewidth=0.8)
        ax2.set_axisbelow(True)
        for lado in ("top", "right", "left"):
            ax2.spines[lado].set_visible(False)
        ax2.tick_params(axis="y", length=0)
        ax2.set_xlabel("µs (punto = p50, línea hasta p95)")
        ax2.set_title("Por serie", loc="left", fontsize=11, color=TXT)
        x0, x1 = ax2.get_xlim()
        ax2.set_xlim(x0, x1 + (x1 - x0) * 0.15)

    fig.tight_layout()
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    fig.savefig(ruta, dpi=200, facecolor=SUP)
    plt.close(fig)
    return ruta


def main(argv=None):
    ap = argparse.ArgumentParser(description="Estadísticas de latencia del Arduino (respuestas de send_file.py)")
    ap.add_argument("archivos", nargs="*", help="CSV o patrones; por defecto dataset/logs/resp*.csv y resp*.csv")
    ap.add_argument("--simular", action="store_true", help="datos sintéticos (vista previa sin hardware)")
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--salida", default=os.path.join(ROOT, "dataset", "logs", "latencia_inferencia"),
                    help="ruta base sin extensión")
    ap.add_argument("--sin-grafica", action="store_true")
    a = ap.parse_args(argv)

    presupuesto = 1e6 / a.fps
    if a.simular:
        series = simular(semilla=a.semilla)
        origen = "simulado (no son mediciones reales)"
        if a.salida == ap.get_default("salida"):
            a.salida += "_simulado"
    else:
        rutas = buscar_archivos(a.archivos)
        if not rutas:
            raise SystemExit("No encontré archivos de respuesta (dataset/logs/resp*.csv o resp*.csv). "
                             "Pásalos como argumentos o usa --simular.")
        series = []
        for r in rutas:
            xs = leer_latencias(r)
            print(f"  {r}: {len(xs)} tiros")
            if xs:
                series.append((os.path.splitext(os.path.basename(r))[0], xs))
        if not series:
            raise SystemExit("Los archivos no tienen latencias.")
        origen = ", ".join(n for n, _ in series)

    res = analizar(series, presupuesto)
    md = tabla_md(res, origen)
    print()
    print(md)
    os.makedirs(os.path.dirname(a.salida) or ".", exist_ok=True)
    with open(a.salida + ".md", "w", encoding="utf-8") as f:
        f.write("# Latencia en el Arduino\n\n" + md + "\n")
    with open(a.salida + ".json", "w", encoding="utf-8") as f:
        json.dump({"origen": origen, **res}, f, indent=2, ensure_ascii=False)
    hechos = [a.salida + ".md", a.salida + ".json"]
    if not a.sin_grafica:
        p = grafica(series, res, a.salida + ".png",
                    "Latencia por tiro (SIMULADO)" if a.simular else "Latencia en el Arduino por tiro")
        if p:
            hechos.append(p)
    print("\nGuardado: " + ", ".join(hechos))
    return 0


if __name__ == "__main__":
    sys.exit(main())
