"""Tablero del entrenador (web local, solo biblioteca estándar).

    python dashboard/app.py                 # http://127.0.0.1:8080
    python dashboard/app.py --puerto 8081 --sin-red

Carga dataset/features/*_tiros.csv en la TablaHash, calcula el top 3 de |z| de cada tiro
con MonticuloMinTopK contra la referencia del tirador (sus tiros anotados) y compara el
porcentaje de acierto con los promedios de la NBA de la caché del scraper.
Los CSV se releen en cada petición, así aparecen series nuevas sin reiniciar.

Dos bloques usan las estructuras hechas a mano:
  - Comparativa por zona: los benchmarks del scraping (FT%, 2P%, 3P%) se cargan en una
    TablaHash por zona de tiro y cada fila los consulta en O(1) promedio.
  - Top 5 de la sesión: MonticuloK(5) recorre los tiros visibles en O(n log 5) y deja los
    cinco de mayor puntaje (0,6 × probabilidad del modelo + 0,4 × estabilidad angular).
"""
import argparse
import glob
import html
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlencode, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import scraper                                       # noqa: E402
import tiros as T                                    # noqa: E402
from monticulo3 import MonticuloMinTopK              # noqa: E402
from tabla_hash import TablaHash                     # noqa: E402

PATRON_CSV = os.path.join(ROOT, "dataset", "features", "*_tiros.csv")

NOMBRES = TablaHash()
for _k, _v in (("codo_carga", "codo al cargar"), ("codo_salida", "codo al soltar"),
               ("rodilla_min", "flexión de rodilla"), ("tronco", "inclinación del tronco"),
               ("muneca", "altura de muñeca"), ("angulo_salida", "ángulo de salida"),
               ("vel_x", "velocidad X del balón"), ("vel_y", "velocidad Y del balón")):
    NOMBRES.insertar(_k, _v)


# ---------------------------------------------------------------- modelo de datos

class Resumen:
    __slots__ = ("tirador", "n", "anotados", "etiquetados", "suma_prob", "n_prob", "ref")

    def __init__(self, tirador):
        self.tirador = tirador
        self.n = self.anotados = self.etiquetados = self.suma_prob = self.n_prob = 0
        self.ref = None

    @property
    def pct_real(self):
        return self.anotados / self.etiquetados if self.etiquetados else None

    @property
    def prob_media(self):
        return self.suma_prob / self.n_prob / 100 if self.n_prob else None


def cargar(patron=PATRON_CSV):
    """TablaHash de tiros, TablaHash tirador -> Resumen, y la lista ordenada de tiros."""
    tabla = T.indexar(sorted(glob.glob(patron)))
    refs = T.referencias_por_tirador(tabla)
    resumen = TablaHash()
    for _, t in tabla.pares():
        r = resumen.buscar(t.tirador)
        if r is None:
            r = Resumen(t.tirador)
            r.ref = refs.buscar(t.tirador)
            resumen.insertar(t.tirador, r)
        r.n += 1
        if t.resultado in (0, 1):
            r.etiquetados += 1
            r.anotados += t.resultado
        if t.prob is not None:
            r.suma_prob += t.prob
            r.n_prob += 1
    lista = sorted((t for _, t in tabla.pares()), key=lambda t: (t.serie, t.numero))
    return tabla, resumen, lista


def top3(t, ref):
    if ref is None:
        return []
    h = MonticuloMinTopK(3)
    for j, (nombre, z) in enumerate(T.puntajes_z(t, ref)):
        h.insertar(abs(z), (nombre, z, t.feat[j], ref.media[j]))
    return [item for _, item in h.top()]


# ---------------------------------------------------------------- HTML

CSS = """
:root{--fg:#1d2433;--mute:#667085;--bg:#f7f8fa;--card:#fff;--line:#e4e7ec;--ok:#12805c;--bad:#b42318;--acc:#c2410c}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;color:var(--fg);background:var(--bg)}
header{background:#111827;color:#fff;padding:18px 28px}header h1{margin:0;font-size:20px}header p{margin:4px 0 0;color:#cbd5e1;font-size:13px}
main{max-width:1180px;margin:0 auto;padding:22px 28px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px;margin-bottom:22px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.card h3{margin:0 0 6px;font-size:13px;color:var(--mute);font-weight:600;text-transform:uppercase;letter-spacing:.04em}
.big{font-size:26px;font-weight:700}.mute{color:var(--mute);font-size:13px}
form{display:flex;gap:10px;align-items:center;margin:0 0 14px}select,button{font:inherit;padding:6px 10px;border:1px solid var(--line);border-radius:8px;background:#fff}
button{cursor:pointer}a{color:var(--acc)}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{text-align:left;padding:9px 12px;border-bottom:1px solid var(--line);vertical-align:top}th{background:#f2f4f7;font-size:13px;color:var(--mute)}
.ok{color:var(--ok);font-weight:600}.bad{color:var(--bad);font-weight:600}
.bar{display:inline-block;height:8px;border-radius:4px;background:var(--acc);vertical-align:middle;margin-right:6px}
.z{display:block;font-size:13px}.z b{font-variant-numeric:tabular-nums}
.tag{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px;background:#fef3c7;color:#92400e}
h2{font-size:16px;margin:22px 0 8px}table.zona,table.top{margin-bottom:6px}
"""


def pct(x):
    return "—" if x is None else f"{100 * x:.1f} %"


def etiqueta_estado(r):
    e = r["estado"]
    if e == "cache":
        return f"caché vigente ({r['edad_h']} h)"
    if e == "red":
        return "recién descargado"
    if e == "cache_vencida":
        return f'<span class="tag">caché vencida ({r["edad_h"]} h), sin red</span>'
    if e == "contexto":
        return '<span class="tag">sin red: JSON versionado del scraping</span>'
    return '<span class="tag">sin datos de red: valores aproximados</span>'


def tabla_por_zona(tiros):
    """TablaHash zona -> [anotados, etiquetados] de los tiros dados."""
    conteo = TablaHash()
    for t in tiros:
        if t.resultado not in (0, 1):
            continue
        c = conteo.buscar(t.posicion or "sin_zona")
        if c is None:
            c = [0, 0]
            conteo.insertar(t.posicion or "sin_zona", c)
        c[0] += t.resultado
        c[1] += 1
    return conteo


def bloque_comparativa(visibles, bench, quien):
    """Filas zona por zona: benchmark del scraping (O(1) en la TablaHash) frente al jugador."""
    e = html.escape
    conteo = tabla_por_zona(visibles)
    filas = []
    for zona, _, _, _ in scraper.ZONAS[:3]:
        b = bench.buscar(zona)                      # consulta O(1) promedio
        c = conteo.buscar(zona)
        real = c[0] / c[1] if c else None
        ref = b["pct"] if b else None
        if real is None or ref is None:
            dif = '<span class="mute">sin tiros en esta zona</span>' if real is None else "—"
        else:
            dif = (f'<span class="{"ok" if real >= ref else "bad"}">'
                   f'{100 * (real - ref):+.1f} pts</span>')
        etiqueta = e(b["etiqueta"]) + (" <span class=\"mute\">(con FG%)</span>" if b and b["aprox"] else "")
        filas.append(f"<tr><td>{e(zona.replace('_', ' '))}</td><td>{etiqueta}</td><td>{pct(ref)}</td>"
                     f"<td>{pct(real)}</td><td>{f'{c[0]}/{c[1]}' if c else '0/0'}</td><td>{dif}</td></tr>")
    return (f'<h2>Comparativa por zona · {e(quien)}</h2>'
            '<table class="zona"><thead><tr><th>Zona</th><th>Benchmark</th><th>NBA</th>'
            f'<th>{e(quien)}</th><th>Anotados</th><th>Diferencia</th></tr></thead>'
            f'<tbody>{"".join(filas)}</tbody></table>'
            '<p class="mute">Benchmarks del scraping cargados en la tabla hash por zona; '
            'cada fila los consulta en O(1) promedio.</p>')


def bloque_top5(visibles, resumen, k=5):
    """Top k tiros por puntaje combinado, con el montículo mínimo de tamaño k."""
    e = html.escape
    refs_t = TablaHash()
    for nombre, r in resumen.pares():
        if r.ref is not None:
            refs_t.insertar(nombre, r.ref)
    top = T.top_k_tiros(visibles, refs_t, k)
    filas = []
    for i, (p, t, est) in enumerate(top, 1):
        res = {1: '<span class="ok">entró</span>', 0: '<span class="bad">falló</span>'}.get(
            t.resultado, '<span class="mute">—</span>')
        est_txt = "—" if est is None else f"{est:.2f}"
        filas.append(f"<tr><td>{i}</td><td>{e(t.clave)}</td><td>{e(t.tirador)}</td><td>{t.prob} %</td>"
                     f"<td>{est_txt}</td><td><b>{p:.3f}</b></td><td>{res}</td></tr>")
    if not filas:
        filas.append(f'<tr><td colspan="7" class="mute">No hay tiros con probabilidad del modelo.</td></tr>')
    return (f'<h2>Top {k} tiros de la sesión</h2>'
            '<table class="top"><thead><tr><th>#</th><th>Tiro</th><th>Jugador</th><th>Probabilidad</th>'
            '<th>Estabilidad angular</th><th>Puntaje</th><th>Resultado</th></tr></thead>'
            f'<tbody>{"".join(filas)}</tbody></table>'
            f'<p class="mute">Puntaje = 0,6 × probabilidad + 0,4 × estabilidad angular '
            f'(1 / (1 + media de |z| de los cinco ángulos)). Montículo mínimo de tamaño {k}: '
            f'O(n log {k}) para recorrer los tiros y O({k} log {k}) para ordenar el resultado.</p>')


def pagina(lista, resumen, refs_nba, jugador=None, auto=None, contexto=None):
    e = html.escape
    d = refs_nba["datos"]
    bench = scraper.tabla_benchmarks(refs_nba)
    tiradores = sorted(k for k in resumen.claves())
    sel = jugador if jugador in tiradores else None
    visibles = [t for t in lista if sel is None or t.tirador == sel]

    opciones = ['<option value="">Todos los jugadores</option>'] + [
        f'<option value="{e(k)}"{" selected" if k == sel else ""}>{e(k)}</option>' for k in tiradores]

    tarjetas = [
        f'<div class="card"><h3>NBA {e(str(d["temporada"]))}</h3>'
        f'<div class="big">FT {pct(d["ft_pct"])}</div>'
        f'<div class="mute">FG {pct(d["fg_pct"])} · 3P {pct(d.get("fg3_pct"))} · '
        f'{etiqueta_estado(refs_nba)}</div></div>']
    for k in ([sel] if sel else tiradores):
        r = resumen[k]
        real = r.pct_real
        dif = "" if real is None else (
            f' · <span class="{"ok" if real >= d["ft_pct"] else "bad"}">'
            f'{100 * (real - d["ft_pct"]):+.1f} pts vs FT% NBA</span>')
        ref_txt = (f"referencia: {r.ref.n} tiros anotados" if r.ref
                   else "sin referencia (necesita 2 tiros anotados)")
        tarjetas.append(
            f'<div class="card"><h3>Jugador {e(k)}</h3><div class="big">{pct(real)}</div>'
            f'<div class="mute">{r.anotados}/{r.etiquetados} anotados{dif}<br>'
            f'prob. media del modelo {pct(r.prob_media)} · {ref_txt}</div></div>')

    filas = []
    for t in visibles:
        ref = resumen[t.tirador].ref
        tops = top3(t, ref)
        if tops:
            celda = "".join(
                f'<span class="z">{e(NOMBRES.buscar(n, n))}: <b>z = {z:+.2f}</b> '
                f'<span class="mute">({v} vs {m:.0f})</span></span>' for n, z, v, m in tops)
        else:
            celda = '<span class="mute">sin referencia</span>'
        if t.resultado == 1:
            res = '<span class="ok">entró</span>'
        elif t.resultado == 0:
            res = '<span class="bad">falló</span>'
        else:
            res = '<span class="mute">—</span>'
        p = t.prob
        barra = "" if p is None else f'<span class="bar" style="width:{max(2, int(p * 0.8))}px"></span>{p} %'
        filas.append(f"<tr><td>{e(t.clave)}</td><td>{e(t.tirador)}</td><td>{res}</td>"
                     f"<td>{barra or '—'}</td><td>{celda}</td></tr>")
    if not filas:
        filas.append('<tr><td colspan="5" class="mute">No hay tiros. Corre pc/vision_extract.py '
                     'para generar dataset/features/*_tiros.csv.</td></tr>')

    quien = f"Jugador {sel}" if sel else "Todos los jugadores"
    extra = bloque_comparativa(visibles, bench, quien) + bloque_top5(visibles, resumen)
    ctx_txt = (f" JSON versionado: dataset/contexto_scraping.json, versión {contexto['version']}, "
               f"sha256 {e(contexto['sha256'][:12])}…" if contexto else "")

    refrescar = "/?" + urlencode({"jugador": sel or "", "refrescar": "1"})
    recarga = f'<meta http-equiv="refresh" content="{int(auto)}">' if auto else ""
    oculto = f'<input type="hidden" name="auto" value="{int(auto)}">' if auto else ""
    return f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>HoopSense · tablero</title>{recarga}
<style>{CSS}</style></head><body>
<header><h1>HoopSense · tablero del entrenador</h1>
<p>{len(lista)} tiros · {len(tiradores)} jugadores · desviaciones z contra los tiros anotados de cada jugador</p></header>
<main><div class="cards">{''.join(tarjetas)}</div>
<form method="get" action="/"><label for="j">Jugador</label>
<select id="j" name="jugador" onchange="this.form.submit()">{''.join(opciones)}</select>
{oculto}<noscript><button>Filtrar</button></noscript>
<a href="{e(refrescar)}">Actualizar referencias NBA</a></form>
{extra}
<h2>Tiros</h2>
<table><thead><tr><th>Tiro</th><th>Jugador</th><th>Resultado</th><th>Probabilidad</th>
<th>Top 3 desviaciones |z|</th></tr></thead><tbody>{''.join(filas)}</tbody></table>
<p class="mute">Fuente NBA: {e(refs_nba.get("fuente") or "respaldo offline")}.{ctx_txt}
z = (valor − media) / desviación, con la media de los tiros anotados del mismo jugador.</p>
</main></body></html>"""


# ---------------------------------------------------------------- servidor

def crear_manejador(patron, sin_red):
    class Manejador(BaseHTTPRequestHandler):
        def do_GET(self):
            u = urlparse(self.path)
            if u.path != "/":
                self.send_error(404)
                return
            q = parse_qs(u.query)
            jugador = (q.get("jugador") or [""])[0] or None
            auto = (q.get("auto") or [""])[0]
            auto = int(auto) if auto.isdigit() and 1 <= int(auto) <= 600 else None
            forzar = (q.get("refrescar") or ["0"])[0] == "1" and not sin_red
            if sin_red:
                refs = scraper.obtener_referencias(
                    descargar_fn=lambda: (_ for _ in ()).throw(scraper.ErrorScraper("--sin-red")),
                    ruta_contexto=scraper.CONTEXTO)
            else:
                refs = scraper.obtener_referencias(forzar=forzar, ruta_contexto=scraper.CONTEXTO)
                if refs["estado"] == "red":
                    try:
                        scraper.exportar_contexto(refs)
                    except (OSError, scraper.ErrorScraper) as err:
                        sys.stderr.write(f"  aviso: no se pudo guardar el contexto ({err})\n")
            _, resumen, lista = cargar(patron)
            ctx = scraper.cargar_contexto()
            cuerpo = pagina(lista, resumen, refs, jugador, auto, ctx).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(cuerpo)))
            self.end_headers()
            self.wfile.write(cuerpo)

        def log_message(self, fmt, *args):
            sys.stderr.write("  " + fmt % args + "\n")

    return Manejador


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--puerto", type=int, default=8080)
    ap.add_argument("--csv", default=PATRON_CSV)
    ap.add_argument("--sin-red", action="store_true", help="no descarga; usa caché o respaldo")
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.puerto), crear_manejador(a.csv, a.sin_red))
    print(f"Tablero en http://127.0.0.1:{a.puerto}  (Ctrl+C para salir)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
