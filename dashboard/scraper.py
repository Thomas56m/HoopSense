"""Scraper de referencias de la NBA (promedios de la liga: FG% y FT%) con caché de 24 h.

    python dashboard/scraper.py               # usa la caché si tiene menos de 24 h
    python dashboard/scraper.py --actualizar  # descarga aunque la caché esté vigente y
                                              # reescribe dataset/contexto_scraping.json
    python dashboard/scraper.py --resumen     # muestra los benchmarks por zona (sin red)

Fuente: tabla "League Averages - Per Game" de Basketball-Reference.
Buenas prácticas (propuesta, sección del scraper):
  - Lee robots.txt antes de pedir la página y no sigue si la ruta está prohibida.
  - Hace UNA petición, con User-Agent identificado y pausa previa; la caché evita repetirla.
  - Si la red falla: usa la última caché aunque esté vencida y, si no hay ninguna,
    un respaldo offline marcado como aproximado.

Solo usa la biblioteca estándar (urllib + re). Si BeautifulSoup está instalado
no hace falta; el análisis con expresiones regulares cubre la tabla.

Además de la caché, cada descarga exitosa se guarda en dataset/contexto_scraping.json:
un JSON versionado (número de versión, fecha ISO, URL, estado) con la huella SHA-256 de
los datos. Si la huella no coincide al leerlo, el archivo se descarta. Ese JSON es el
último respaldo antes de los valores aproximados, para que el tablero funcione sin Wi-Fi.

Los porcentajes se cargan por zona de tiro en la TablaHash (tabla_benchmarks):
    tiro_libre -> FT%   media_distancia -> 2P% (aprox.)   triple -> 3P%   campo -> FG%
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import urllib.robotparser

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CACHE = os.path.join(HERE, "cache_referencias.json")
CONTEXTO = os.path.join(ROOT, "dataset", "contexto_scraping.json")
ESQUEMA = 1
HISTORIAL_MAX = 10
URL = "https://www.basketball-reference.com/leagues/NBA_stats_per_game.html"
ROBOTS = "https://www.basketball-reference.com/robots.txt"
USER_AGENT = "HoopSense/1.0 (proyecto universitario USTA Tunja; 1 peticion/dia)"
TTL = 24 * 3600
PAUSA = 3.0

# Respaldo SOLO para cuando nunca se ha podido descargar. Valores aproximados de la
# NBA reciente (FG% ~ 47 %, FT% ~ 78 %); el tablero los muestra marcados como tales.
RESPALDO = {"temporada": "(respaldo aproximado)", "fg_pct": 0.470, "ft_pct": 0.780, "fg3_pct": 0.360,
            "fg2_pct": 0.540}


class ErrorScraper(Exception):
    pass


# ---------------------------------------------------------------- análisis del HTML

_FILA = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
_CELDA = re.compile(r"<t[hd][^>]*data-stat=\"([a-z0-9_]+)\"[^>]*>(.*?)</t[hd]>", re.S | re.I)
_ETIQ = re.compile(r"<[^>]+>")


def _limpiar(s):
    return _ETIQ.sub("", s).strip()


def _pct(s):
    s = s.strip()
    if not s:
        return None
    v = float(s)
    return v / 100 if v > 1 else v          # acepta ".784" y "78.4"


def _pct_dobles(c):
    """2P% = (FG − 3P) / (FGA − 3PA) con los promedios por partido de la misma fila.
    Devuelve None si la tabla no trae esas columnas."""
    try:
        intentos = float(c["fga"]) - float(c["fg3a"])
        if intentos <= 0:
            return None
        return round((float(c["fg"]) - float(c["fg3"])) / intentos, 3)
    except (KeyError, ValueError):
        return None


def analizar_promedios(html):
    """Devuelve la primera temporada con FG% y FT% de la tabla de promedios de la liga.
    Basketball-Reference a veces mete tablas dentro de comentarios HTML; el regex las ve igual."""
    for fila in _FILA.findall(html):
        celdas = [(k.lower(), _limpiar(v)) for k, v in _CELDA.findall(fila)]
        if not celdas:
            continue
        temporada = fg = ft = fg3 = None
        conteos = {}
        for k, v in celdas:
            if k == "season":
                temporada = v
            elif k == "fg_pct":
                fg = v
            elif k == "ft_pct":
                ft = v
            elif k == "fg3_pct":
                fg3 = v
            elif k in ("fg", "fga", "fg3", "fg3a"):
                conteos[k] = v
        if temporada and re.match(r"^\d{4}-\d{2}$", temporada) and fg and ft:
            try:
                datos = {"temporada": temporada, "fg_pct": _pct(fg), "ft_pct": _pct(ft),
                         "fg3_pct": _pct(fg3) if fg3 else None, "fg2_pct": _pct_dobles(conteos)}
            except ValueError:
                continue
            if 0.2 < datos["fg_pct"] < 0.7 and 0.5 < datos["ft_pct"] < 0.95:
                return datos
    raise ErrorScraper("no encontré una fila de temporada con FG% y FT% en la página")


# ---------------------------------------------------------------- red

def permitido_por_robots(url, leer_robots=None):
    rp = urllib.robotparser.RobotFileParser()
    if leer_robots is None:
        rp.set_url(ROBOTS)
        rp.read()
    else:
        rp.parse(leer_robots().splitlines())
    return rp.can_fetch(USER_AGENT, url)


def descargar(url=URL, abrir=urllib.request.urlopen, leer_robots=None, pausa=PAUSA, timeout=15):
    """Descarga la página respetando robots.txt. Lanza ErrorScraper si no se puede."""
    try:
        if not permitido_por_robots(url, leer_robots):
            raise ErrorScraper(f"robots.txt no permite {url}")
        if pausa:
            time.sleep(pausa)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with abrir(req, timeout=timeout) as r:
            return r.read().decode("utf-8", errors="replace")
    except ErrorScraper:
        raise
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise ErrorScraper(f"no se pudo descargar ({e})")


# ---------------------------------------------------------------- caché

def leer_cache(ruta=CACHE):
    try:
        with open(ruta, encoding="utf-8") as f:
            c = json.load(f)
        if not isinstance(c.get("obtenido"), (int, float)) or "datos" not in c:
            return None
        return c
    except (OSError, ValueError, AttributeError):
        return None


def guardar_cache(datos, ruta=CACHE, ahora=None):
    c = {"obtenido": ahora if ahora is not None else time.time(),
         "fuente": "Basketball-Reference, League Averages - Per Game", "url": URL, "datos": datos}
    tmp = ruta + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(c, f, indent=2, ensure_ascii=False)
    os.replace(tmp, ruta)        # escritura atómica: nunca queda un JSON a medias
    return c


def obtener_referencias(ruta=CACHE, ttl=TTL, forzar=False, ahora=None, descargar_fn=None,
                        ruta_contexto=None):
    """Devuelve {"datos": {...}, "estado": ..., "obtenido": ts, "edad_h": h}.

    estado: "cache"          caché vigente (no se hizo ninguna petición)
            "red"            se descargó y se guardó en la caché
            "cache_vencida"  falló la red; se usa la última caché aunque pasó el TTL
            "contexto"       sin red ni caché; datos de dataset/contexto_scraping.json
                             (solo si se pasa ruta_contexto y su huella SHA-256 es válida)
            "offline"        nunca se descargó; respaldo aproximado
    """
    ahora = time.time() if ahora is None else ahora
    descargar_fn = descargar_fn or descargar
    c = leer_cache(ruta)
    if c and not forzar and 0 <= ahora - c["obtenido"] < ttl:
        return _resultado(c, "cache", ahora)
    try:
        datos = analizar_promedios(descargar_fn())
        return _resultado(guardar_cache(datos, ruta, ahora), "red", ahora)
    except ErrorScraper as e:
        ctx = cargar_contexto(ruta_contexto) if (not c and ruta_contexto) else None
        if c:
            r = _resultado(c, "cache_vencida", ahora)
        elif ctx:
            r = {"datos": ctx["datos"], "estado": "contexto", "obtenido": None, "edad_h": None,
                 "fuente": ctx.get("fuente", ""), "url": ctx.get("url", URL)}
        else:
            r = {"datos": dict(RESPALDO), "estado": "offline", "obtenido": None, "edad_h": None}
        r["error"] = str(e)
        return r


def _resultado(c, estado, ahora):
    return {"datos": c["datos"], "estado": estado, "obtenido": c["obtenido"],
            "edad_h": round((ahora - c["obtenido"]) / 3600, 1), "fuente": c.get("fuente", ""),
            "url": c.get("url", URL)}


# ---------------------------------------------------------------- JSON versionado

def huella(datos):
    """SHA-256 de los datos en forma canónica (claves ordenadas, sin espacios)."""
    texto = json.dumps(datos, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def _iso(ts):
    if ts is None:
        return None
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).isoformat(timespec="seconds")


def cargar_contexto(ruta=CONTEXTO):
    """Lee el JSON versionado. Devuelve None si no existe, está dañado o la huella no coincide."""
    try:
        with open(ruta, encoding="utf-8") as f:
            c = json.load(f)
        if c.get("esquema") != ESQUEMA or not isinstance(c.get("datos"), dict):
            return None
        if huella(c["datos"]) != c.get("sha256"):
            return None
        return c
    except (OSError, ValueError, AttributeError, TypeError):
        return None


def exportar_contexto(refs, ruta=CONTEXTO, ahora=None):
    """Escribe dataset/contexto_scraping.json a partir de lo que devolvió obtener_referencias.

    La versión sube solo si cambian los datos (otra huella); el historial guarda las
    últimas HISTORIAL_MAX versiones. Los valores de respaldo nunca se exportan."""
    if refs.get("estado") == "offline":
        raise ErrorScraper("no se exportan los valores de respaldo aproximados")
    ahora = time.time() if ahora is None else ahora
    datos = refs["datos"]
    h = huella(datos)
    previo = cargar_contexto(ruta)
    if previo and previo["sha256"] == h:
        version, historial = previo["version"], previo.get("historial", [])
    else:
        version = (previo["version"] + 1) if previo else 1
        historial = ((previo.get("historial", []) if previo else [])
                     + [{"version": version, "generado": _iso(ahora), "sha256": h}])[-HISTORIAL_MAX:]
    c = {"esquema": ESQUEMA, "version": version, "generado": _iso(ahora),
         "obtenido": _iso(refs.get("obtenido")), "estado_origen": refs.get("estado"),
         "fuente": refs.get("fuente") or "Basketball-Reference, League Averages - Per Game",
         "url": refs.get("url", URL), "datos": datos, "sha256": h, "historial": historial}
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    tmp = ruta + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(c, f, indent=2, ensure_ascii=False)
    os.replace(tmp, ruta)
    return c


# ---------------------------------------------------------------- benchmarks por zona

# zona del tiro (columna "posicion" de los CSV) -> (campo de los datos, etiqueta, campo de respaldo)
ZONAS = (("tiro_libre", "ft_pct", "FT% (tiro libre)", None),
         ("media_distancia", "fg2_pct", "2P% (aprox. media distancia)", "fg_pct"),
         ("triple", "fg3_pct", "3P% (triple)", None),
         ("campo", "fg_pct", "FG% (todos los tiros de campo)", None))


def tabla_benchmarks(refs, tabla=None):
    """Carga los porcentajes por zona en una TablaHash para consultarlos en O(1) promedio.

    Valores: {"pct": float o None, "campo": str, "etiqueta": str, "aprox": bool}.
    Metadatos con prefijo "meta:" (temporada, estado, fuente, url)."""
    from tabla_hash import TablaHash
    t = tabla if tabla is not None else TablaHash()
    d = refs.get("datos", {})
    for zona, campo, etiqueta, alterno in ZONAS:
        v, aprox = d.get(campo), False
        if v is None and alterno:
            v, aprox, campo = d.get(alterno), True, alterno
        t.insertar(zona, {"pct": v, "campo": campo, "etiqueta": etiqueta, "aprox": aprox})
    for k, v in (("temporada", d.get("temporada")), ("estado", refs.get("estado")),
                 ("fuente", refs.get("fuente")), ("url", refs.get("url"))):
        t.insertar("meta:" + k, v)
    return t


# ---------------------------------------------------------------- línea de comandos

def resumen_texto(refs, ruta_contexto=CONTEXTO):
    b = tabla_benchmarks(refs)
    lineas = [f"estado: {refs['estado']}  temporada {b.buscar('meta:temporada')}"]
    for zona, _, etiqueta, _ in ZONAS:
        v = b.buscar(zona)
        txt = "—" if v["pct"] is None else f"{100 * v['pct']:.1f} %"
        lineas.append(f"  {zona:16s} {txt:>8s}  {etiqueta}{' (respaldo FG%)' if v['aprox'] else ''}")
    ctx = cargar_contexto(ruta_contexto)
    if ctx:
        lineas.append(f"contexto: versión {ctx['version']}, {ctx['generado']}, sha256 {ctx['sha256'][:12]}…")
    else:
        lineas.append("contexto: no hay dataset/contexto_scraping.json válido")
    if refs.get("error"):
        lineas.append("aviso: " + refs["error"])
    return "\n".join(lineas)


def main(argv=None, ruta=CACHE, ruta_contexto=CONTEXTO, descargar_fn=None, salida=None):
    ap = argparse.ArgumentParser(description="Referencias de la NBA para el tablero HoopSense")
    ap.add_argument("--actualizar", "--forzar", dest="actualizar", action="store_true",
                    help="descarga aunque la caché esté vigente y reescribe el JSON versionado")
    ap.add_argument("--resumen", action="store_true", help="solo muestra lo guardado, sin red")
    a = ap.parse_args(argv)
    salida = salida or sys.stdout
    if a.resumen:
        sin_red = lambda: (_ for _ in ()).throw(ErrorScraper("--resumen no usa la red"))  # noqa: E731
        refs = obtener_referencias(ruta, ttl=float("inf"), descargar_fn=sin_red, ruta_contexto=ruta_contexto)
    else:
        refs = obtener_referencias(ruta, forzar=a.actualizar, descargar_fn=descargar_fn,
                                   ruta_contexto=ruta_contexto)
        if refs["estado"] in ("red", "cache", "cache_vencida"):
            ctx = exportar_contexto(refs, ruta_contexto)
            print(f"guardado {os.path.relpath(ruta_contexto, ROOT)} (versión {ctx['version']})", file=salida)
    print(resumen_texto(refs, ruta_contexto), file=salida)
    return refs


if __name__ == "__main__":
    main()
