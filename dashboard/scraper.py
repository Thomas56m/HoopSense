"""Scraper de referencias de la NBA (promedios de la liga: FG% y FT%) con caché de 24 h.

    python dashboard/scraper.py            # usa la caché si tiene menos de 24 h
    python dashboard/scraper.py --forzar   # descarga aunque la caché esté vigente

Fuente: tabla "League Averages - Per Game" de Basketball-Reference.
Buenas prácticas (propuesta, sección del scraper):
  - Lee robots.txt antes de pedir la página y no sigue si la ruta está prohibida.
  - Hace UNA petición, con User-Agent identificado y pausa previa; la caché evita repetirla.
  - Si la red falla: usa la última caché aunque esté vencida y, si no hay ninguna,
    un respaldo offline marcado como aproximado.

Solo usa la biblioteca estándar (urllib + re). Si BeautifulSoup está instalado
no hace falta; el análisis con expresiones regulares cubre la tabla.
"""
import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
import urllib.robotparser

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache_referencias.json")
URL = "https://www.basketball-reference.com/leagues/NBA_stats_per_game.html"
ROBOTS = "https://www.basketball-reference.com/robots.txt"
USER_AGENT = "HoopSense/1.0 (proyecto universitario USTA Tunja; 1 peticion/dia)"
TTL = 24 * 3600
PAUSA = 3.0

# Respaldo SOLO para cuando nunca se ha podido descargar. Valores aproximados de la
# NBA reciente (FG% ~ 47 %, FT% ~ 78 %); el tablero los muestra marcados como tales.
RESPALDO = {"temporada": "(respaldo aproximado)", "fg_pct": 0.470, "ft_pct": 0.780, "fg3_pct": 0.360}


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


def analizar_promedios(html):
    """Devuelve la primera temporada con FG% y FT% de la tabla de promedios de la liga.
    Basketball-Reference a veces mete tablas dentro de comentarios HTML; el regex las ve igual."""
    for fila in _FILA.findall(html):
        celdas = [(k.lower(), _limpiar(v)) for k, v in _CELDA.findall(fila)]
        if not celdas:
            continue
        temporada = fg = ft = fg3 = None
        for k, v in celdas:
            if k == "season":
                temporada = v
            elif k == "fg_pct":
                fg = v
            elif k == "ft_pct":
                ft = v
            elif k == "fg3_pct":
                fg3 = v
        if temporada and re.match(r"^\d{4}-\d{2}$", temporada) and fg and ft:
            try:
                datos = {"temporada": temporada, "fg_pct": _pct(fg), "ft_pct": _pct(ft),
                         "fg3_pct": _pct(fg3) if fg3 else None}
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


def obtener_referencias(ruta=CACHE, ttl=TTL, forzar=False, ahora=None, descargar_fn=None):
    """Devuelve {"datos": {...}, "estado": ..., "obtenido": ts, "edad_h": h}.

    estado: "cache"          caché vigente (no se hizo ninguna petición)
            "red"            se descargó y se guardó en la caché
            "cache_vencida"  falló la red; se usa la última caché aunque pasó el TTL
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
        if c:
            r = _resultado(c, "cache_vencida", ahora)
        else:
            r = {"datos": dict(RESPALDO), "estado": "offline", "obtenido": None, "edad_h": None}
        r["error"] = str(e)
        return r


def _resultado(c, estado, ahora):
    return {"datos": c["datos"], "estado": estado, "obtenido": c["obtenido"],
            "edad_h": round((ahora - c["obtenido"]) / 3600, 1), "fuente": c.get("fuente", ""),
            "url": c.get("url", URL)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--forzar", action="store_true")
    a = ap.parse_args()
    r = obtener_referencias(forzar=a.forzar)
    d = r["datos"]
    print(f"estado: {r['estado']}  temporada {d['temporada']}  "
          f"FG% {100 * d['fg_pct']:.1f}  FT% {100 * d['ft_pct']:.1f}")
    if r.get("error"):
        print("aviso:", r["error"])
