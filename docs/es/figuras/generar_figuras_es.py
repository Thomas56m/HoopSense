"""Figuras de la versión en español del paper IEEE de HoopSense (fig1 a fig4) en PDF vectorial y PNG a 300 DPI.
Mismo dibujo y mismos datos que docs/figuras/generar_figuras.py; solo cambian los textos y la coma decimal.

    python docs/es/figuras/generar_figuras_es.py      # escribe en docs/es/figuras/

Tipografía: Times New Roman o Liberation Serif (TrueType, métrica de Times, como IEEEtran) si está instalada; si no, la serif
por defecto. Las fuentes se incrustan como TrueType en el PDF (pdf.fonttype 42).
Todo el contenido refleja el código del repo: si cambia el firmware, se regenera aquí.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                        # noqa: E402
from matplotlib import font_manager                    # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Circle  # noqa: E402

SALIDA = os.path.dirname(os.path.abspath(__file__))

FAMILIAS = [f.name for f in font_manager.fontManager.ttflist]
SERIF = next((f for f in ("Times New Roman", "Liberation Serif", "TeX Gyre Termes", "DejaVu Serif")
              if f in FAMILIAS), "serif")
plt.rcParams.update({
    "font.family": SERIF, "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "stix", "axes.linewidth": 0.6, "savefig.facecolor": "white",
})

TINTA, TINTA2, GRIS, LINEA = "#111111", "#4a4a4a", "#8c8c8c", "#333333"
AZUL, AZUL_F, AZUL_B = "#2a78d6", "#eef4fc", "#9ec5f4"
NARANJA, NARANJA_F, NARANJA_B = "#eb6834", "#fdf1eb", "#f3b394"
VERDE_F, VERDE_B = "#eef7f2", "#93cdb3"


def coma(x, d):
    return f"{x:.{d}f}".replace(".", ",")


def mil(n):
    return f"{n:,}".replace(",", ".") if n >= 10000 else str(n)


def guardar(fig, nombre):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(os.path.join(SALIDA, f"{nombre}.{ext}"), bbox_inches="tight", pad_inches=0.03, **kw)
    plt.close(fig)


def lienzo(ancho, alto):
    fig = plt.figure(figsize=(ancho, alto))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, ancho)
    ax.set_ylim(0, alto)
    ax.axis("off")
    return fig, ax


def caja(ax, x, y, w, h, titulo, lineas=(), borde=LINEA, relleno="white", fs=7.0, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                linewidth=lw, edgecolor=borde, facecolor=relleno, zorder=2))
    n = 1 + len(lineas)
    paso = 0.13
    y0 = y + h / 2 + (n - 1) * paso / 2
    ax.text(x + w / 2, y0, titulo, ha="center", va="center", fontsize=fs, weight="bold",
            color=TINTA, zorder=3)
    for i, l in enumerate(lineas):
        ax.text(x + w / 2, y0 - (i + 1) * paso, l, ha="center", va="center", fontsize=fs - 0.6,
                color=TINTA2, zorder=3)


def flecha(ax, p0, p1, color=LINEA, lw=0.9, estilo="-|>", ls="-", rad=0.0, z=4):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=estilo, mutation_scale=7, color=color, lw=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=z,
                                 shrinkA=0, shrinkB=0))


def poli(ax, pts, color=LINEA, lw=0.9, flecha_final=True, ls="-"):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=4, solid_capstyle="butt")
    if flecha_final:
        flecha(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls)
    else:
        ax.plot([pts[-2][0], pts[-1][0]], [pts[-2][1], pts[-1][1]], color=color, lw=lw, ls=ls, zorder=4)


# ============================================================ fig1: arquitectura

def fig1():
    W, H = 7.16, 4.05
    fig, ax = lienzo(W, H)

    # --- Etapa 1
    s1 = (0.05, 1.98, W - 0.10, 2.02)
    ax.add_patch(FancyBboxPatch(s1[:2], s1[2], s1[3], boxstyle="round,pad=0,rounding_size=0.08",
                                lw=0.8, ec=AZUL_B, fc=AZUL_F, zorder=1))
    ax.text(0.16, 3.86, "Etapa 1  |  PC anfitrión: adquisición, extracción de características y contexto para el entrenador",
            fontsize=8.2, weight="bold", color=AZUL, va="center")

    bw, bh, gap, x0 = 1.24, 0.66, 0.17, 0.18
    ya = 2.98
    fila_a = [
        ("Cámara lateral", ["1080p, remuestreada", "a 30 fps (33,3 ms)"]),
        ("Estimación de pose", ["MediaPipe Pose", "codo, rodilla, tronco, muñeca"]),
        ("Detección del balón", ["YOLOv8 (COCO, clase 32)", "+ seguidor con filtro: x, y"]),
        ("Unidades corporales", ["1/64 de la estatura", "(calibración quieto, 2 s)"]),
        ("Empaquetador", ["8 B/fotograma, 0xFF + XOR", "UART 115 200 baudios"]),
    ]
    xs_a = [x0 + i * (bw + gap) for i in range(5)]
    for x, (t, l) in zip(xs_a, fila_a):
        caja(ax, x, ya, bw, bh, t, l, borde=AZUL, relleno="white")
    for i in range(4):
        flecha(ax, (xs_a[i] + bw, ya + bh / 2), (xs_a[i + 1], ya + bh / 2))

    yb = 2.12
    fila_b = [
        ("Web scraper", ["promedios NBA de FG% y FT%", "robots.txt, 1 solicitud/día", "caché JSON, TTL de 24 h"]),
        ("Tabla hash", ["FNV-1a, encadenamiento", "búsqueda O(1) promedio"]),
        ("Montículo mín., K = 3", ["3 mayores desviaciones |z|", "inserción O(log K)"]),
        ("Panel del entrenador", ["http.server, puerto 8080", "puntajes z vs. FT% NBA"]),
    ]
    xs_b = [x0 + i * (bw + gap) for i in range(4)]
    for x, (t, l) in zip(xs_b, fila_b):
        caja(ax, x, yb, bw, bh, t, l, borde=AZUL, relleno="white")
    for i in range(3):
        flecha(ax, (xs_b[i] + bw, yb + bh / 2), (xs_b[i + 1], yb + bh / 2))

    # --- Etapa 2
    s2 = (0.05, 0.05, W - 0.10, 1.48)
    ax.add_patch(FancyBboxPatch(s2[:2], s2[2], s2[3], boxstyle="round,pad=0,rounding_size=0.08",
                                lw=0.8, ec=NARANJA_B, fc=NARANJA_F, zorder=1))
    ax.text(0.16, 0.19, "Etapa 2  |  Nodo de borde: ATmega328P a 16 MHz (Arduino Uno), solo enteros",
            fontsize=8.2, weight="bold", color=NARANJA, va="center")

    cw, cg, yc, ch = 1.02, 0.148, 0.42, 0.78
    fila_c = [
        ("Analizador UART", ["sincronía con 0xFF", "XOR, descarta errores"]),
        ("Búfer circular", ["W = 40 (1,33 s)", "+ deque monótona de mín."]),
        ("Salida del balón", ["balón–muñeca > 10 u", "y 5 fotogramas (167 ms)"]),
        ("8 características", ["aritmética entera", "tabla atan, sin flotantes"]),
        ("MLP 8-8-1, int8", ["81 parám. en PROGMEM", "recuant. en punto fijo"]),
        ("Salidas", ["R,prob,f0..f7,us", "LCD 16x2 (HD44780)"]),
    ]
    xs_c = [x0 + i * (cw + cg) for i in range(6)]
    for x, (t, l) in zip(xs_c, fila_c):
        caja(ax, x, yc, cw, ch, t, l, borde=NARANJA, relleno="white", fs=6.9)
    for i in range(5):
        flecha(ax, (xs_c[i] + cw, yc + ch / 2), (xs_c[i + 1], yc + ch / 2))

    # --- enlaces entre etapas
    # paquetes: Packet framer -> UART parser (línea continua)
    xf = xs_a[4] + bw / 2 - 0.25
    xu = xs_c[0] + cw / 2
    poli(ax, [(xf, ya), (xf, 1.80), (xu, 1.80), (xu, yc + ch)], color=TINTA, lw=1.0)
    ax.text(3.2, 1.84, "paquetes de 8 bytes por fotograma, 30 fotogramas/s (USB–UART, 115 200 baudios)",
            fontsize=6.6, ha="center", va="bottom", color=TINTA)
    # respuestas: Outputs -> dashboard (línea discontinua, entra por la derecha)
    xo = xs_c[5] + cw - 0.15
    yd = yb + bh / 2
    poli(ax, [(xo, yc + ch), (xo, yd), (xs_b[3] + bw, yd)], color=TINTA, lw=1.0, ls=(0, (3, 2)))
    ax.text(xo - 0.07, 1.64, "respuesta por tiro: R,prob,f0..f7,us", fontsize=6.6, ha="right", va="center",
            color=TINTA)

    guardar(fig, "fig1_arquitectura_sistema")


# ============================================================ fig2: hardware

def pin(ax, x, y, nombre, lado, fs=6.6, color=TINTA):
    """Pin en el borde de un bloque. lado="izq": borde izquierdo (texto hacia dentro, a la derecha);
    lado="der": borde derecho (texto hacia dentro, a la izquierda)."""
    ha = "left" if lado == "izq" else "right"
    ax.text(x + (0.05 if lado == "izq" else -0.05), y, nombre, ha=ha, va="center", fontsize=fs, color=color,
            family="DejaVu Sans Mono" if "DejaVu Sans Mono" in FAMILIAS else None)
    ax.plot([x], [y], marker="o", ms=2.2, color=LINEA, zorder=5)


def tierra(ax, x, y):
    ax.plot([x, x], [y, y - 0.07], color=LINEA, lw=0.8)
    for i, w in enumerate((0.10, 0.065, 0.03)):
        ax.plot([x - w / 2, x + w / 2], [y - 0.07 - i * 0.03] * 2, color=LINEA, lw=0.8)


def etiqueta_red(ax, x, y, texto, lado="der"):
    ha = "left" if lado == "der" else "right"
    ax.text(x + (0.03 if lado == "der" else -0.03), y, texto, ha=ha, va="center", fontsize=6.4,
            weight="bold", color=TINTA,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=GRIS, lw=0.5))


def resistencia(ax, x0, x1, y, texto):
    xm = (x0 + x1) / 2
    ax.plot([x0, xm - 0.14], [y, y], color=LINEA, lw=0.8)
    ax.plot([xm + 0.14, x1], [y, y], color=LINEA, lw=0.8)
    ax.add_patch(Rectangle((xm - 0.14, y - 0.035), 0.28, 0.07, fc="white", ec=LINEA, lw=0.8, zorder=5))
    ax.text(xm, y + 0.07, texto, ha="center", va="bottom", fontsize=6.0, color=TINTA2)


def fig2():
    W, H = 7.16, 4.25
    fig, ax = lienzo(W, H)

    # ---------- LCD (izquierda)
    lx, lw_, ly0, ly1 = 0.30, 0.95, 0.55, 3.95
    ax.add_patch(Rectangle((lx, ly0), lw_, ly1 - ly0, fc=VERDE_F, ec=VERDE_B, lw=0.9))
    ax.text(lx + lw_ / 2, ly1 + 0.13, "LCD 16x2 (HD44780)", ha="center", fontsize=7.4, weight="bold")
    ax.text(lx + lw_ / 2, ly1 + 0.0, "modo de 4 bits", ha="center", fontsize=6.4, color=TINTA2, va="top")
    lcd = ["VSS", "VDD", "V0", "RS", "RW", "E", "D4", "D5", "D6", "D7", "A", "K"]
    ys = {n: 3.62 - i * 0.26 for i, n in enumerate(lcd)}
    xr = lx + lw_
    for n in lcd:
        pin(ax, xr, ys[n], n, "der")
    ax.text(lx + 0.08, ly0 + 0.12, "D0–D3 libres", fontsize=5.9, color=GRIS)

    # ---------- Uno (centro)
    nx0, nx1, ny0, ny1 = 3.05, 4.25, 0.55, 3.95
    ax.add_patch(Rectangle((nx0, ny0), nx1 - nx0, ny1 - ny0, fc=AZUL_F, ec=AZUL, lw=1.0))
    ax.text((nx0 + nx1) / 2, ny1 + 0.13, "Arduino Uno", ha="center", fontsize=7.4, weight="bold")
    ax.text((nx0 + nx1) / 2, ny1 + 0.0, "ATmega328P, 16 MHz, 5 V", ha="center", fontsize=6.4,
            color=TINTA2, va="top")
    uno_izq = {"RS": "D12", "E": "D11", "D4": "D5", "D5": "D4", "D6": "D3", "D7": "D2"}
    for lcdpin, npin in uno_izq.items():
        pin(ax, nx0, ys[lcdpin], npin, "izq")
        ax.plot([xr, nx0], [ys[lcdpin]] * 2, color=LINEA, lw=0.8, zorder=3)
    # pines de la derecha del Uno
    pn = {"+5V": 2.58, "GND": 2.32, "VIN": 1.30}
    for n, y in pn.items():
        pin(ax, nx1, y, n, "der")
    ax.text((nx0 + nx1) / 2, ny0 + 0.30, "USB", ha="center", fontsize=6.4, color=TINTA2)

    # ---------- conexiones locales del LCD
    # VSS, RW, K -> GND ; VDD -> +5V ; A -> 220 ohm -> +5V ; V0 -> potenciómetro
    gx = xr + 0.55
    for n in ("VSS", "RW", "K"):
        ax.plot([xr, gx], [ys[n]] * 2, color=LINEA, lw=0.8)
        tierra(ax, gx, ys[n])
    ax.plot([xr, gx - 0.05], [ys["VDD"]] * 2, color=LINEA, lw=0.8)
    etiqueta_red(ax, gx - 0.05, ys["VDD"], "+5V")
    resistencia(ax, xr, xr + 0.75, ys["A"], "220 Ω")
    etiqueta_red(ax, xr + 0.75, ys["A"], "+5V")
    # potenciómetro en V0 (extremos con etiquetas de red, sin cruzar la fila de RS)
    px = xr + 1.05
    ax.plot([xr, px - 0.10], [ys["V0"]] * 2, color=LINEA, lw=0.8)
    ax.add_patch(Rectangle((px - 0.035, ys["V0"] - 0.09), 0.07, 0.18, fc="white", ec=LINEA, lw=0.8, zorder=5))
    flecha(ax, (px - 0.12, ys["V0"]), (px - 0.04, ys["V0"]), lw=0.8)
    ax.plot([px, px, px + 0.08], [ys["V0"] + 0.09, ys["V0"] + 0.12, ys["V0"] + 0.12], color=LINEA, lw=0.8)
    etiqueta_red(ax, px + 0.08, ys["V0"] + 0.12, "+5V")
    ax.plot([px, px, px + 0.08], [ys["V0"] - 0.09, ys["V0"] - 0.12, ys["V0"] - 0.12], color=LINEA, lw=0.8)
    etiqueta_red(ax, px + 0.08, ys["V0"] - 0.12, "GND")
    ax.text(px - 0.14, ys["V0"] + 0.05, "pot. 10 kΩ", fontsize=5.9, color=TINTA2, va="bottom", ha="right")

    # ---------- Multímetro en serie (derecha): así se midió la corriente
    ix0, ix1, iy0, iy1 = 5.35, 6.55, 1.72, 2.80
    ax.add_patch(Rectangle((ix0, iy0), ix1 - ix0, iy1 - iy0, fc=NARANJA_F, ec=NARANJA, lw=1.0))
    ax.text((ix0 + ix1) / 2, iy1 + 0.13, "Multímetro digital", ha="center", fontsize=7.4, weight="bold")
    ax.text((ix0 + ix1) / 2, iy1 + 0.0, "corriente CC, rango 200 mA", ha="center", fontsize=6.4,
            color=TINTA2, va="top")
    # terminales abajo: COM a la izquierda (va al VIN del Uno), mA a la derecha (viene de la batería)
    xvm, xvp = 5.62, 6.28
    for n, x in (("mA", xvp), ("COM", xvm)):
        ax.plot([x], [iy0], marker="o", ms=2.2, color=LINEA, zorder=5)
        ax.text(x, iy0 + 0.08, n, ha="center", va="bottom", fontsize=6.6,
                family="DejaVu Sans Mono" if "DejaVu Sans Mono" in FAMILIAS else None)
    xm_, ysh = (xvp + xvm) / 2, iy0 + 0.55
    ax.add_patch(Circle((xm_, ysh), 0.16, fc="white", ec=LINEA, lw=0.8, zorder=5))
    ax.text(xm_, ysh, "A", ha="center", va="center", fontsize=7.4, weight="bold", zorder=6)
    ax.plot([xvm, xvm, xm_ - 0.16], [iy0 + 0.22, ysh, ysh], color=GRIS, lw=0.7)
    ax.plot([xm_ + 0.16, xvp, xvp], [ysh, ysh, iy0 + 0.22], color=GRIS, lw=0.7)

    # ---------- Batería
    fx0, fx1, fy0, fy1 = 5.30, 6.60, 0.50, 1.05
    ax.add_patch(Rectangle((fx0, fy0), fx1 - fx0, fy1 - fy0, fc="white", ec=LINEA, lw=0.9))
    ax.text((fx0 + fx1) / 2, (fy0 + fy1) / 2 + 0.05, "Batería de 9 V", ha="center", fontsize=7.0, weight="bold")
    ax.text((fx0 + fx1) / 2, (fy0 + fy1) / 2 - 0.12, "8,7 V en VIN", ha="center", fontsize=6.5, color=TINTA2)
    # + -> mA
    ax.plot([xvp, xvp], [fy1, iy0], color=NARANJA, lw=1.1)
    ax.text(xvp - 0.05, fy1 + 0.08, "+", ha="right", fontsize=7.5, weight="bold", color=NARANJA)
    # COM -> VIN del Uno
    ax.plot([xvm, xvm, 4.95], [iy0, 1.30, 1.30], color=NARANJA, lw=1.1)
    flecha(ax, (4.95, 1.30), (nx1, 1.30), color=NARANJA, lw=1.1)
    ax.text(4.70, 1.36, "corriente de carga", fontsize=6.0, color=NARANJA, ha="center", va="bottom")
    # - -> GND común
    ax.plot([fx1, fx1 + 0.22], [fy0 + 0.15] * 2, color=LINEA, lw=0.8)
    ax.text(fx1 - 0.05, fy0 + 0.15, "−", ha="right", va="center", fontsize=8, weight="bold")
    tierra(ax, fx1 + 0.22, fy0 + 0.15)
    ax.text(fx1 + 0.22, fy0 - 0.03, "GND\ncomún", ha="center", va="top", fontsize=5.9, color=TINTA2)

    # ---------- USB al PC
    ux = (nx0 + nx1) / 2
    ax.plot([ux, ux], [ny0, 0.30], color=LINEA, lw=1.0)
    ax.add_patch(Rectangle((ux - 0.95, 0.02), 1.9, 0.28, fc="white", ec=LINEA, lw=0.9))
    ax.text(ux, 0.16, "PC anfitrión: USB–UART a 115 200 baudios", ha="center", va="center", fontsize=6.6)

    # ---------- nota de pines libres
    ax.text((xr + nx0) / 2 - 0.05, 0.86,
            "La LCD usa solo D2–D5, D11 y D12;\nUSB desconectado al medir la corriente.",
            ha="center", va="center", fontsize=6.2, color=TINTA2, style="italic")

    guardar(fig, "fig2_esquema_hardware")


# ============================================================ fig3: recursos

def fig3():
    datos = [  # (recurso, firmware, usado, total)
        ("Flash", "hoopsense.ino", 6884, 32256),
        ("Flash", "energia.ino", 6386, 32256),
        ("SRAM", "hoopsense.ino", 699, 2048),
        ("SRAM", "energia.ino", 426, 2048),
    ]
    fig, ax = plt.subplots(figsize=(3.5, 2.05))
    ax.axvspan(30, 80, color="#ececea", zorder=0, lw=0)
    ax.text(55, 3.62, "franja de uso del 30–80 %", ha="center", va="bottom", fontsize=6.6, color=TINTA2)
    ys = [3.0, 2.55, 1.15, 0.70]
    colores = {"hoopsense.ino": AZUL, "energia.ino": NARANJA}
    for y, (rec, fw, u, t) in zip(ys, datos):
        p = 100 * u / t
        ax.barh(y, p, height=0.36, color=colores[fw], zorder=2, lw=0)
        ax.text(p + 1.2, y, f"{mil(u)} / {mil(t)} B ({coma(p,1)} %)",
                va="center", fontsize=6.5, color=TINTA, zorder=3)
    ax.set_yticks([2.775, 0.925])
    ax.set_yticklabels(["Flash\n(.text + .data)", "SRAM\n(.data + .bss)"], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100)
    ax.set_ylim(0.3, 3.95)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels([f"{v} %" for v in (0, 20, 40, 60, 80, 100)], fontsize=6.8)
    ax.xaxis.grid(True, color="#dddddb", lw=0.5, zorder=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Uso de recursos del ATmega328P (Uno: 32.256 B de Flash, 2048 B de SRAM)", fontsize=6.8)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=AZUL, label="hoopsense.ino (inferencia + LCD)"),
                       Patch(color=NARANJA, label="energia.ino (prueba de energía)")],
              loc="lower right", fontsize=6.2, frameon=False, bbox_to_anchor=(1.0, 1.06), ncol=1)
    fig.tight_layout(pad=0.2)
    guardar(fig, "fig3_jerarquia_recursos")

# ============================================================ fig4: latencia medida en la placa

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(SALIDA)))  # docs/es/figuras -> raíz del repo
PRESUPUESTO_US = 1e6 / 30          # un cuadro a 30 fps


def leer_latencias(patron=os.path.join("dataset", "logs", "resp_S0[23]_tiro*.csv")):
    """Microsegundos de cada respuesta R,... del Arduino (última columna). Son los mismos
    archivos que resume pc/analizar_latencia.py en dataset/logs/latencia_inferencia.md."""
    import glob
    v = []
    for ruta in sorted(glob.glob(os.path.join(RAIZ, patron))):
        with open(ruta) as f:
            for linea in f:
                t = linea.strip().split(",")
                if t and t[0] == "R":
                    v.append(int(t[-1]))
    return v


def fig4():
    import numpy as np
    v = np.array(leer_latencias())
    if v.size == 0:
        print("fig4: no hay dataset/logs/resp_S0[23]_*.csv; se omite.", file=sys.stderr)
        return
    media, p95, p99, mx = v.mean(), np.percentile(v, 95), np.percentile(v, 99), v.max()
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    bordes = np.arange(v.min() - 2, v.max() + 6, 4)      # micros() avanza de 4 en 4 us
    cuenta, _, _ = ax.hist(v, bins=bordes, color=AZUL, edgecolor="white", linewidth=0.35, zorder=2)
    alto = cuenta.max()
    ax.set_ylim(0, alto * 1.32)
    ax.axvline(media, color=TINTA, lw=0.9, zorder=3)
    ax.text(media - 2.5, alto * 1.22, f"media {coma(media,1)}", ha="right", va="center", fontsize=6.4, color=TINTA)
    for x, nombre, y in ((p95, "p95", 1.22), (p99, "p99", 1.06)):
        ax.axvline(x, color=TINTA2, lw=0.7, ls=(0, (3, 2)), zorder=3)
        ax.text(x + 2.5, alto * y, f"{nombre} {x:.0f}" if x == int(x) else f"{nombre} {coma(x,1)}",
                ha="left", va="center", fontsize=6.4, color=TINTA2)
    ax.annotate(f"máx. {mx}", xy=(mx, 1.0), xytext=(mx, alto * 0.42), ha="center", va="bottom",
                fontsize=6.4, color=TINTA2,
                arrowprops=dict(arrowstyle="-", color=GRIS, lw=0.5, shrinkA=0, shrinkB=1))
    ax.text(0.02, 0.66, f"n = {v.size} tiros\npeor caso = {coma(100 * mx / PRESUPUESTO_US,2)} %\n"
            f"de un fotograma de {coma(PRESUPUESTO_US / 1000,1)} ms", transform=ax.transAxes, ha="left", va="top",
            fontsize=6.3, color=TINTA2, linespacing=1.3)
    ax.set_xlim(v.min() - 10, v.max() + 12)
    ax.set_xlabel("Tiempo para cerrar un tiro en el ATmega328P (\u00b5s, micros(), pasos de 4 \u00b5s)", fontsize=6.8)
    ax.set_ylabel("Tiros", fontsize=6.8)
    ax.tick_params(labelsize=6.6, length=2, width=0.5)
    ax.yaxis.grid(True, color="#dddddb", lw=0.5, zorder=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.2)
    guardar(fig, "fig4_latencia")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    print("Figuras escritas en", SALIDA, "con", SERIF, file=sys.stderr)
