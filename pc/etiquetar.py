"""Etiquetado a ciegas de los tiros detectados, sobre el video de control.

    python pc/etiquetar.py dataset/control/S01_serie01_control.mp4 dataset/raw/S01_serie01.csv --anotador thomas

Lee el cuadro de salida de cada tiro detectado en dataset/features/<serie>_tiros.csv
(lo escribe vision_extract.py) y muestra los cuadros alrededor de esa salida.
Por cada tiro se responde:
  1) ¿Entró?                    1 = sí   0 = no   x = no era un tiro (falsa detección)
  2) ¿Cuadro de salida correcto? Enter = sí (el del sistema)
                                 m     = usar el cuadro que se está viendo
                                 dígitos + Enter = escribir el número de cuadro

Controles del visor:
  espacio  reproducir / pausar        a / d  un cuadro atrás / adelante
  j / l    5 cuadros atrás / adelante r      repetir el tiro desde el inicio
  b        volver al tiro anterior    q      guardar y salir (se retoma después)

Guarda en dataset/raw/<serie>_<anotador>.csv después de cada tiro. Nunca toca
el CSV original. Para etiquetar a ciegas tapa la franja del video de control donde
vision_extract.py escribe la probabilidad y la etiqueta anterior (--sin-tapar para verla).
"""
import argparse
import csv
import os
import sys
from pathlib import Path

ANTES, DESPUES = 45, 20          # cuadros que se muestran alrededor de la salida
FPS_REPRO = 15                   # reproducción a media velocidad
COLUMNAS = ["tiro", "resultado", "posicion", "cuadro_salida_sistema", "cuadro_salida_ojo",
            "anotador", "nota"]


# ---------------------------------------------------------------- archivos (sin GUI, probados)

def serie_de(ruta_video):
    s = Path(ruta_video).stem
    return s[:-len("_control")] if s.endswith("_control") else s


def leer_salidas(ruta_tiros):
    """[(tiro, cuadro_salida), ...] desde el *_tiros.csv de vision_extract.py."""
    with open(ruta_tiros, newline="", encoding="utf-8-sig") as f:
        filas = list(csv.DictReader(f))
    if filas and "cuadro_salida" not in filas[0]:
        raise ValueError(f"{ruta_tiros} no tiene la columna cuadro_salida")
    return [(int(r["tiro"]), int(r["cuadro_salida"])) for r in filas]


def leer_posiciones(ruta_etiquetas):
    """Posición de cada tiro en el CSV original (tiro_libre, etc.). Solo se usa la posición,
    no el resultado, para no sesgar al anotador."""
    if not ruta_etiquetas or not os.path.exists(ruta_etiquetas):
        return []
    with open(ruta_etiquetas, newline="", encoding="utf-8-sig") as f:
        return [(r.get("posicion") or "").strip() for r in csv.DictReader(f)]


def ruta_salida(ruta_etiquetas, serie, anotador):
    carpeta = os.path.dirname(ruta_etiquetas) if ruta_etiquetas else os.path.join("dataset", "raw")
    return os.path.join(carpeta, f"{serie}_{anotador}.csv")


def plantilla(salidas, posiciones, anotador, posicion_def="tiro_libre"):
    filas = []
    for k, (tiro, cuadro) in enumerate(salidas):
        filas.append({"tiro": str(tiro), "resultado": "", "posicion":
                      (posiciones[k] if k < len(posiciones) and posiciones[k] else posicion_def),
                      "cuadro_salida_sistema": str(cuadro), "cuadro_salida_ojo": "",
                      "anotador": anotador, "nota": ""})
    return filas


def cargar_o_crear(ruta, salidas, posiciones, anotador):
    """Retoma un archivo a medias si coincide con los tiros detectados; si no, empieza de cero."""
    nuevas = plantilla(salidas, posiciones, anotador)
    if not os.path.exists(ruta):
        return nuevas
    with open(ruta, newline="", encoding="utf-8-sig") as f:
        viejas = [dict(r) for r in csv.DictReader(f)]
    if [(r["tiro"], r.get("cuadro_salida_sistema")) for r in viejas] != \
       [(r["tiro"], r["cuadro_salida_sistema"]) for r in nuevas]:
        raise ValueError(f"{ruta} es de otra corrida de vision_extract.py (los tiros no coinciden). "
                         f"Renómbralo o bórralo para empezar de nuevo.")
    return viejas


def guardar(filas, ruta):
    tmp = ruta + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        w.writeheader()
        for r in filas:
            w.writerow({c: r.get(c, "") for c in COLUMNAS})
    os.replace(tmp, ruta)


def primer_pendiente(filas):
    for i, r in enumerate(filas):
        if r["resultado"] == "" and r.get("posicion") != "falsa_deteccion":
            return i
    return len(filas)


def aplicar(fila, resultado, cuadro_ojo):
    """resultado: '1', '0' o 'x'. cuadro_ojo: int o None (para 'x')."""
    if resultado == "x":
        fila["resultado"], fila["posicion"], fila["cuadro_salida_ojo"] = "x", "falsa_deteccion", ""
    else:
        fila["resultado"], fila["cuadro_salida_ojo"] = resultado, str(cuadro_ojo)
        if fila.get("posicion") == "falsa_deteccion":
            fila["posicion"] = "tiro_libre"


def franja_a_tapar(alto_video, alto_original=1080):
    """Filas del video de control donde vision_extract.py escribe 'tiro N: prob ... real: ...'
    (cubre desde la parte superior hasta y=200 escalado en coordenadas del video original)."""
    f = alto_video / alto_original
    return 0, int(200 * f)

# ---------------------------------------------------------------- visor (OpenCV)

def leer_ventana(cap, ini, fin):
    import cv2
    cap.set(cv2.CAP_PROP_POS_FRAMES, ini)
    cuadros = []
    for _ in range(ini, fin + 1):
        ok, fr = cap.read()
        if not ok:
            break
        cuadros.append(fr)
    return cuadros


def dibujar(fr, n, sistema, ojo, tiro, i, total, paso, tecleo, tapar):
    import cv2
    img = fr.copy()
    h, w = img.shape[:2]
    if tapar:
        y0, y1 = tapar
        cv2.rectangle(img, (0, y0), (w, y1), (40, 40, 40), -1)
    color = (0, 0, 255) if n == sistema else ((0, 255, 255) if n == ojo else (255, 255, 255))
    if n == sistema:
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)
    lineas = [f"tiro {tiro}  ({i + 1}/{total})   cuadro {n}   salida del sistema: {sistema}",
              "PASO 1: Entro?  1 = si   0 = no   x = no era tiro" if paso == 1 else
              f"PASO 2: Cuadro de salida? Enter = {sistema}   m = este ({n})   numero: {tecleo or '_'}",
              "espacio play/pausa  a/d +-1  j/l +-5  r repetir  b anterior  q salir"]
    y = h - 75
    for j, s in enumerate(lineas):
        cv2.putText(img, s, (12, y + 25 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(img, s, (12, y + 25 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    color if j == 0 else (255, 255, 255), 1)
    return img


def etiquetar_tiro(cap, fila, i, total, tapar_px):
    """Devuelve ('ok', resultado, cuadro) | ('atras',) | ('salir',)."""
    import cv2
    sistema = int(fila["cuadro_salida_sistema"])
    ini, fin = max(0, sistema - ANTES), sistema + DESPUES
    cuadros = leer_ventana(cap, ini, fin)
    if not cuadros:
        print(f"  no pude leer los cuadros {ini}-{fin} del video")
        return ("salir",)
    pos, jugando, paso, resultado, tecleo = 0, True, 1, None, ""
    while True:
        n = ini + pos
        cv2.imshow("HoopSense - etiquetar", dibujar(cuadros[pos], n, sistema, None, fila["tiro"],
                                                    i, total, paso, tecleo, tapar_px))
        tecla = cv2.waitKey(int(1000 / FPS_REPRO) if jugando else 0) & 0xFF
        if jugando and tecla == 255:
            if pos < len(cuadros) - 1:
                pos += 1
            else:
                jugando = False
            continue
        c = chr(tecla) if tecla < 128 else ""
        if c == " ":
            jugando = not jugando
        elif c == "a":
            pos, jugando = max(0, pos - 1), False
        elif c == "d":
            pos, jugando = min(len(cuadros) - 1, pos + 1), False
        elif c == "j":
            pos, jugando = max(0, pos - 5), False
        elif c == "l":
            pos, jugando = min(len(cuadros) - 1, pos + 5), False
        elif c == "r":
            pos, jugando = 0, True
        elif c == "b":
            return ("atras",)
        elif c == "q":
            return ("salir",)
        elif paso == 1 and c in ("1", "0", "x"):
            resultado = c
            if c == "x":
                return ("ok", "x", None)
            paso, jugando, tecleo = 2, False, ""
        elif paso == 2:
            if tecla in (13, 10):                       # Enter
                return ("ok", resultado, int(tecleo) if tecleo else sistema)
            if c == "m":
                return ("ok", resultado, n)
            if c.isdigit():
                tecleo += c
            elif tecla in (8, 127):                     # borrar
                tecleo = tecleo[:-1]
            elif tecla == 27:                           # Esc: volver al paso 1
                paso, tecleo = 1, ""


def main(argv=None):
    ap = argparse.ArgumentParser(description="Etiquetado a ciegas de tiros sobre el video de control")
    ap.add_argument("video", help="dataset/control/<serie>_control.mp4")
    ap.add_argument("etiquetas", nargs="?", default=None,
                    help="CSV original de la serie (dataset/raw/<serie>.csv); solo se lee la posición")
    ap.add_argument("--anotador", required=True, help="thomas, angel, ...")
    ap.add_argument("--tiros", default=None, help="por defecto dataset/features/<serie>_tiros.csv")
    ap.add_argument("--desde", type=int, default=None, help="empezar en este tiro (re-etiquetar)")
    ap.add_argument("--sin-tapar", action="store_true", help="no tapar la franja de probabilidad/etiqueta")
    a = ap.parse_args(argv)

    anot = a.anotador.strip().lower()
    if not anot.isidentifier():
        raise SystemExit("--anotador debe ser una palabra simple (p. ej. thomas)")
    serie = serie_de(a.video)
    raiz = Path(a.video).resolve().parent.parent           # dataset/
    ruta_tiros = a.tiros or str(raiz / "features" / f"{serie}_tiros.csv")
    ruta_etq = a.etiquetas or str(raiz / "raw" / f"{serie}.csv")
    salida = ruta_salida(ruta_etq, serie, anot)
    if os.path.abspath(salida) == os.path.abspath(ruta_etq):
        raise SystemExit("la salida coincidiría con el CSV original; usa otro nombre de anotador")

    salidas = leer_salidas(ruta_tiros)
    if not salidas:
        raise SystemExit(f"{ruta_tiros} no tiene tiros detectados")
    filas = cargar_o_crear(salida, salidas, leer_posiciones(ruta_etq), anot)
    i = (a.desde - 1) if a.desde else primer_pendiente(filas)
    i = max(0, min(i, len(filas) - 1)) if i < len(filas) else i
    print(f"Serie {serie}: {len(filas)} tiros detectados. Anotador: {anot}. Archivo: {salida}")
    if i >= len(filas):
        print("Ya estaba todo etiquetado. Usa --desde N para revisar un tiro.")
        return 0

    import cv2
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit(f"no pude abrir {a.video}")
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tapar = None if a.sin_tapar else franja_a_tapar(alto)
    try:
        while i < len(filas):
            r = etiquetar_tiro(cap, filas[i], i, len(filas), tapar)
            if r[0] == "salir":
                break
            if r[0] == "atras":
                i = max(0, i - 1)
                continue
            aplicar(filas[i], r[1], r[2])
            guardar(filas, salida)
            print(f"  tiro {filas[i]['tiro']}: {r[1]}"
                  + ("" if r[1] == "x" else f", salida en {r[2]} (sistema {filas[i]['cuadro_salida_sistema']})"))
            i += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
    hechos = len(filas) - sum(1 for r in filas if r["resultado"] == "")
    print(f"Guardado {salida}: {hechos}/{len(filas)} tiros etiquetados.")
    if hechos == len(filas):
        print(f"Cuando el otro anotador termine: python pc/kappa.py {salida} <archivo del otro>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
