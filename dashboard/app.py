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

La interfaz (tema oscuro con superficies translúcidas) lleva todo el CSS, SVG y JS en línea:
no usa CDN ni fuentes externas, así el tablero funciona igual sin internet.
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
#
# Interfaz oscura con superficies translúcidas (estilo macOS). Todo va dentro de este archivo
# (CSS, SVG y JS), sin CDN ni fuentes externas, para que el tablero funcione sin internet.
# Sin JavaScript la página sigue siendo usable: el selector de jugador es un formulario GET,
# los enlaces llevan ?auto= y ?refrescar=1, y la tabla de historial se ve completa.

CSS = """
:root{
  color-scheme:dark;
  --bg:#090B10;--ink:#F5F5F7;--ink-2:rgba(235,235,245,.70);--ink-3:rgba(235,235,245,.56);
  --line:rgba(255,255,255,.11);--line-2:rgba(255,255,255,.065);
  --glass:rgba(24,27,36,.56);--glass-bar:rgba(20,23,31,.70);--fill:rgba(118,118,128,.24);
  --azul:#0A84FF;--naranja:#FF6B00;
  --s-jug:#EB6200;--s-nba:#0A84FF;--s-prob:#A35BE0;--s-est:#1F9CAD;
  --ok:#30D158;--ok-ink:#7BE39C;--bad:#FF453A;--bad-ink:#FF9A93;--warn-ink:#FFC56B;
  --ease:cubic-bezier(.22,1,.36,1);--r:22px;
  --font:-apple-system,BlinkMacSystemFont,"SF Pro Text","SF Pro Display","Helvetica Neue",system-ui,sans-serif;
  --font-d:-apple-system,BlinkMacSystemFont,"SF Pro Display","SF Pro Text","Helvetica Neue",system-ui,sans-serif;
}
*{box-sizing:border-box}
[hidden]{display:none!important}
html{-webkit-text-size-adjust:100%;text-size-adjust:100%}
body{margin:0;min-height:100vh;background:var(--bg);color:var(--ink);font:15px/1.47 var(--font);
  font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased;letter-spacing:-.005em;caret-color:var(--azul)}
body::before{content:"";position:fixed;inset:0;z-index:-1;pointer-events:none;background:
  radial-gradient(60vmax 42vmax at 8% -8%,rgba(10,132,255,.20),transparent 62%),
  radial-gradient(52vmax 40vmax at 100% 12%,rgba(255,107,0,.14),transparent 60%),
  radial-gradient(60vmax 40vmax at 45% 115%,rgba(10,132,255,.09),transparent 62%)}
::selection{background:rgba(255,107,0,.38);color:#fff}
a{color:inherit;text-decoration:none}
:focus-visible{outline:2px solid var(--azul);outline-offset:2px;border-radius:8px}
*{scrollbar-width:thin;scrollbar-color:rgba(255,255,255,.18) transparent}
::-webkit-scrollbar{width:10px;height:10px}::-webkit-scrollbar-thumb{background:rgba(255,255,255,.16);border-radius:10px;border:3px solid transparent;background-clip:padding-box}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
.wrap{max-width:1200px;margin:0 auto;padding:0 clamp(14px,3.4vw,32px)}
svg{display:block}

/* --- superficies --- */
.glass{position:relative;background:linear-gradient(180deg,rgba(255,255,255,.055),rgba(255,255,255,.012) 40%),var(--glass);
  -webkit-backdrop-filter:blur(22px) saturate(160%);backdrop-filter:blur(22px) saturate(160%);
  border:1px solid var(--line);border-radius:var(--r);
  box-shadow:inset 0 1px 0 rgba(255,255,255,.07),0 18px 40px -22px rgba(0,0,0,.75)}

/* --- barra superior --- */
.barra{position:sticky;top:12px;z-index:20;margin-top:12px;display:flex;align-items:center;gap:14px;flex-wrap:wrap;
  padding:9px 10px 9px 14px;border-radius:20px;background:linear-gradient(180deg,rgba(255,255,255,.06),rgba(255,255,255,0)),var(--glass-bar);
  -webkit-backdrop-filter:blur(22px) saturate(160%);backdrop-filter:blur(22px) saturate(160%);
  border:1px solid var(--line);box-shadow:inset 0 1px 0 rgba(255,255,255,.08),0 14px 34px -16px rgba(0,0,0,.8)}
.marca{display:flex;align-items:center;gap:10px;flex:1 1 0;min-width:max-content}
.marca h1{margin:0;font:650 17px/1.15 var(--font-d);letter-spacing:-.015em}
.marca h1 span{display:block;font:500 12px/1.3 var(--font);color:var(--ink-3);letter-spacing:0}
.acciones{display:flex;align-items:center;gap:8px;flex:1 1 0;justify-content:flex-end;min-width:max-content}

/* --- control segmentado --- */
.seg{position:relative;display:inline-flex;margin:0;padding:3px;border:0;border-radius:11px;background:var(--fill);
  max-width:100%;overflow-x:auto;scrollbar-width:none;isolation:isolate}
.seg::-webkit-scrollbar{display:none}
.seg legend{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)}
.seg input{position:absolute;opacity:0;pointer-events:none}
.seg label,.seg button{position:relative;z-index:1;display:inline-flex;align-items:center;gap:6px;min-height:30px;padding:0 14px;
  border:0;border-radius:8px;background:transparent;color:var(--ink-2);font:600 13px/1 var(--font);white-space:nowrap;cursor:pointer;
  transition:color .2s var(--ease),transform .16s var(--ease)}
.seg label:active,.seg button:active{transform:scale(.96)}
.seg input:checked+label,.seg button[aria-pressed=true]{color:var(--ink)}
.seg input:checked+label{background:rgba(99,99,104,.82);box-shadow:0 3px 8px rgba(0,0,0,.18)}
.seg input:focus-visible+label{outline:2px solid var(--azul);outline-offset:1px}
.seg .n{font-weight:500;color:var(--ink-3)}
.seg .thumb{position:absolute;z-index:0;top:3px;bottom:3px;left:0;width:0;border-radius:8px;background:rgba(99,99,104,.82);
  box-shadow:0 3px 8px rgba(0,0,0,.18),inset 0 .5px 0 rgba(255,255,255,.12);transition:transform .38s var(--ease),width .38s var(--ease);display:none}
.js .seg .thumb{display:block}
.js .seg input:checked+label{background:transparent;box-shadow:none}
@media (hover:hover){.seg label:hover,.seg button:hover{color:var(--ink)}}

/* --- botones y estado en vivo --- */
.btn,.vivo{display:inline-flex;align-items:center;gap:7px;min-height:34px;padding:0 13px;border-radius:999px;font:600 13px/1 var(--font);
  border:1px solid var(--line);background:rgba(255,255,255,.06);color:var(--ink);white-space:nowrap;
  transition:background .2s var(--ease),transform .16s var(--ease),border-color .2s var(--ease)}
.btn svg{width:15px;height:15px;transition:transform .5s var(--ease)}
.btn:active,.vivo:active{transform:scale(.96)}
.btn:active svg{transform:rotate(-120deg)}
@media (hover:hover){.btn:hover,.vivo:hover{background:rgba(255,255,255,.11);border-color:rgba(255,255,255,.18)}}
.vivo{color:var(--ink-2)}
.punto{position:relative;width:8px;height:8px;border-radius:50%;background:rgba(235,235,245,.4)}
.vivo.on{color:var(--ok-ink);border-color:rgba(48,209,88,.32);background:rgba(48,209,88,.10)}
.vivo.on .punto{background:var(--ok);box-shadow:0 0 0 3px rgba(48,209,88,.18)}
.vivo.on .punto::after{content:"";position:absolute;inset:0;border-radius:50%;background:var(--ok);animation:pulso 1.6s var(--ease) infinite}
@keyframes pulso{0%{transform:scale(1);opacity:.7}80%,100%{transform:scale(3);opacity:0}}

.sub{margin:18px 2px 14px;color:var(--ink-3);font-size:13px}

/* --- tarjetas KPI --- */
.kpis{display:grid;gap:14px;grid-template-columns:5fr 3.5fr 3.5fr;grid-template-areas:"ef ti ti" "ef nba edge"}
.k-ef{grid-area:ef}.k-ti{grid-area:ti}.k-nba{grid-area:nba}.k-edge{grid-area:edge}
.card{padding:18px 20px}
.card h2,.sec h2{margin:0;font:600 16px/1.25 var(--font-d);letter-spacing:-.012em;color:var(--ink);text-wrap:balance}
.sec h2{font-size:19px;letter-spacing:-.018em}
.card .quien{font-size:12px;color:var(--ink-3);margin-top:2px}
.cab{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}
.big{font:700 34px/1.05 var(--font-d);letter-spacing:-.025em;margin-top:12px}
.mid{font:700 26px/1.1 var(--font-d);letter-spacing:-.02em;margin-top:10px}
.mute{color:var(--ink-3);font-size:13px}
.ok{color:var(--ok-ink);font-weight:600}.bad{color:var(--bad-ink);font-weight:600}
.tag{display:inline-block;padding:2px 9px;border-radius:999px;font-size:12px;font-weight:600;background:rgba(255,159,10,.14);color:var(--warn-ink);border:1px solid rgba(255,159,10,.25)}

.ef-cuerpo{display:flex;gap:20px;align-items:center;margin-top:14px}
.anillo{position:relative;flex:none;width:160px;height:160px}
.anillo svg{width:160px;height:160px;transform:rotate(-90deg)}
.anillo .pista-a{fill:none;stroke:rgba(255,255,255,.08);stroke-width:12}
.anillo .arco{fill:none;stroke:url(#gradAnillo);stroke-width:12;stroke-linecap:round;animation:barrido 1.15s var(--ease) .08s both}
@keyframes barrido{from{stroke-dashoffset:var(--c)}}
.anillo .centro{position:absolute;inset:0;display:grid;place-content:center;text-align:center}
.anillo b{font:700 29px/1 var(--font-d);letter-spacing:-.03em}.anillo.largo b{font-size:25px}
.anillo small{display:block;margin-top:5px;font-size:11px;font-weight:600;color:var(--ink-3);text-transform:uppercase;letter-spacing:.06em}
.ef-datos{min-width:0;flex:1;display:grid;gap:10px}
.ef-datos .fila{display:flex;justify-content:space-between;gap:10px;font-size:13px;color:var(--ink-2);border-bottom:1px solid var(--line-2);padding-bottom:8px}
.ef-datos .fila:last-child{border:0;padding:0}
.ef-datos .fila span{white-space:nowrap}.ef-datos .fila b{color:var(--ink);font-weight:600;text-align:right}
.jugadores{list-style:none;margin:16px 0 0;padding:14px 0 0;border-top:1px solid var(--line-2);display:grid;gap:6px}
.jugadores a{display:grid;grid-template-columns:44px 1fr auto;gap:4px 12px;align-items:center;padding:8px 10px;margin:0 -10px;border-radius:12px;transition:background .2s var(--ease)}
@media (hover:hover){.jugadores a:hover{background:rgba(255,255,255,.05)}}
.jugadores .nom{font-weight:700}
.jugadores .det{grid-column:2/4;font-size:12px;color:var(--ink-3)}
.mini{height:6px;border-radius:3px;background:rgba(255,255,255,.08);overflow:hidden}
.mini i{display:block;height:100%;border-radius:0 3px 3px 0;background:linear-gradient(90deg,#FF6B00,#FF9F0A)}

.apilada{display:flex;gap:2px;height:12px;margin-top:16px;border-radius:6px;overflow:hidden;background:rgba(255,255,255,.06)}
.apilada i{display:block;height:100%}
.leyenda{display:flex;flex-wrap:wrap;gap:6px 16px;margin:12px 0 0;padding:0;list-style:none;font-size:13px;color:var(--ink-2)}
.leyenda li{display:inline-flex;align-items:center;gap:7px}
.leyenda b{color:var(--ink);font-weight:600}
.sw{width:10px;height:10px;border-radius:3px;flex:none}
.c-ok{background:var(--ok)}.c-bad{background:var(--bad)}.c-nd{background:rgba(235,235,245,.28)}
.c-jug{background:var(--s-jug)}.c-nba{background:var(--s-nba)}.c-prob{background:var(--s-prob)}.c-est{background:var(--s-est)}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:12px}
.chip{display:inline-flex;align-items:center;gap:5px;padding:3px 9px;border-radius:999px;font-size:12px;font-weight:600;color:var(--ink-2);background:rgba(255,255,255,.06);border:1px solid var(--line-2)}
.chip svg{width:12px;height:12px}
.edge-t{display:flex;align-items:center;gap:10px;margin-top:10px}
.edge-t svg{width:30px;height:30px;flex:none;color:var(--azul)}
.edge-t b{display:block;font:700 18px/1.15 var(--font-d);letter-spacing:-.015em}
.edge-t span{font-size:12px;color:var(--ink-3)}

/* --- secciones --- */
.sec{margin-top:14px;padding:20px 22px 18px}
.sec .cab{margin-bottom:14px}
.nota{margin:12px 0 0;font-size:12px;color:var(--ink-3);max-width:64ch;text-wrap:pretty}

/* comparativa por zona: barras horizontales dobles */
.zonas{display:grid;gap:4px}
.zfila,.zeje{display:grid;grid-template-columns:minmax(150px,200px) minmax(0,1fr) 70px 120px;gap:8px 18px;align-items:center}
.zfila{padding:12px 0;border-top:1px solid var(--line-2)}
.zfila:first-child{border-top:0}
.znom{display:block;font-weight:600}
.zref{display:block;font-size:12px;color:var(--ink-3)}
.zbarras{display:grid;gap:5px}
.zb{display:grid;grid-template-columns:minmax(0,1fr) 58px;gap:10px;align-items:center}
.pista{position:relative;height:12px;border-radius:0 4px 4px 0;
  background:linear-gradient(90deg,rgba(255,255,255,.08) 1px,transparent 1px) 0 0/25% 100%,rgba(255,255,255,.025);box-shadow:inset -1px 0 0 rgba(255,255,255,.08)}
.pista i{position:absolute;left:0;top:0;bottom:0;border-radius:0 4px 4px 0;transform-origin:left center;animation:crece .9s var(--ease) both;animation-delay:calc(var(--i,0) * 70ms + 120ms)}
.pista i.s-jug{background:var(--s-jug)}.pista i.s-nba{background:var(--s-nba)}
@keyframes crece{from{transform:scaleX(0)}}
.zval{font-size:13px;font-weight:600;text-align:right}
.zval.m{color:var(--ink-3);font-weight:500}
.zn{font-weight:600;text-align:right}.zn small{display:block;font-size:11px;font-weight:500;color:var(--ink-3)}
.zgap{text-align:right}
.gap{display:inline-flex;align-items:center;gap:4px;padding:4px 10px;border-radius:999px;font-size:13px;font-weight:700;white-space:nowrap}
.gap svg{width:12px;height:12px}
.gap.ok{color:var(--ok-ink);background:rgba(48,209,88,.12);border:1px solid rgba(48,209,88,.26)}
.gap.bad{color:var(--bad-ink);background:rgba(255,69,58,.12);border:1px solid rgba(255,69,58,.26)}
.zeje{margin-top:2px;font-size:11px;color:var(--ink-3)}
.zeje .ticks{display:grid;grid-template-columns:minmax(0,1fr) 58px;gap:10px}
.zeje .ticks span{display:flex;justify-content:space-between}

details.datos{margin-top:12px}
details.datos summary{cursor:pointer;width:max-content;font-size:13px;font-weight:600;color:var(--ink-2);padding:4px 0;list-style:none}
details.datos summary::-webkit-details-marker{display:none}
details.datos summary::before{content:"";display:inline-block;width:6px;height:6px;margin:0 9px 2px 2px;border:solid currentColor;border-width:0 1.6px 1.6px 0;transform:rotate(-45deg);transition:transform .25s var(--ease)}
details.datos[open] summary::before{transform:rotate(45deg)}

/* tablas */
.scroll{overflow-x:auto;margin:0 -6px;padding:0 6px;-webkit-overflow-scrolling:touch}
table{width:100%;border-collapse:collapse;font-size:14px}
th{font-size:12px;font-weight:600;color:var(--ink-3);text-align:left;padding:8px 12px;white-space:nowrap}
td{padding:11px 12px;vertical-align:middle}
table.zona{margin-top:8px}
table.zona td,table.zona th,table.hist td,table.hist th{border-bottom:1px solid var(--line-2)}
table.hist thead th{position:sticky;top:0;background:rgba(22,25,33,.96)}
table.hist tbody tr{transition:background .2s var(--ease)}
@media (hover:hover){table.hist tbody tr:hover{background:rgba(255,255,255,.035)}}
table.hist td:first-child,table.hist td:nth-child(2),table.hist td:nth-child(3){font-weight:600;white-space:nowrap}
table.hist td:nth-child(2),table.hist td:nth-child(3){font-weight:400;color:var(--ink-2)}
.clave{font-weight:600;white-space:nowrap}

/* top 5: tabla con filas en forma de tarjeta */
table.top{border-collapse:separate;border-spacing:0 6px;margin-top:-6px;min-width:720px}
table.top tbody td{background:rgba(255,255,255,.04);border-top:1px solid var(--line-2);border-bottom:1px solid var(--line-2);transition:background .2s var(--ease)}
table.top tbody td:first-child{border-left:1px solid var(--line-2);border-radius:14px 0 0 14px;width:58px}
table.top tbody td:last-child{border-right:1px solid var(--line-2);border-radius:0 14px 14px 0}
@media (hover:hover){table.top tbody tr:hover td{background:rgba(255,255,255,.07)}}
.medalla{display:grid;place-items:center;width:30px;height:30px;border-radius:50%;font:700 13px/1 var(--font-d);color:var(--ink-2);background:rgba(255,255,255,.07);border:1px solid var(--line)}
.m1{color:#2B2000;background:linear-gradient(160deg,#FFE58A,#E5B53A);border-color:rgba(255,229,138,.6)}
.m2{color:#1C1D22;background:linear-gradient(160deg,#F2F3F7,#A9ADB8);border-color:rgba(242,243,247,.55)}
.m3{color:#2A1406;background:linear-gradient(160deg,#F2B783,#B9733F);border-color:rgba(242,183,131,.55)}
.puntaje{display:flex;align-items:center;gap:10px}
.comp{display:flex;gap:2px;width:132px;height:10px;border-radius:0 4px 4px 0;background:rgba(255,255,255,.06);overflow:hidden;flex:none}
.comp i{display:block;height:100%}.comp i+i{border-radius:0 4px 4px 0}
.comp .p{background:var(--s-prob)}.comp .e{background:var(--s-est)}
td .nw{white-space:nowrap}
.int8{display:inline-block;margin-left:6px;padding:1px 6px;border-radius:6px;font-size:11px;font-weight:700;letter-spacing:.03em;color:var(--ink-3);border:1px solid var(--line)}

/* pills de resultado y chips z */
.pill{display:inline-flex;align-items:center;gap:5px;padding:3px 10px 3px 8px;border-radius:999px;font-size:12px;font-weight:700;white-space:nowrap}
.pill svg{width:12px;height:12px}
.pill.ok{color:var(--ok-ink);background:rgba(48,209,88,.12);border:1px solid rgba(48,209,88,.26)}
.pill.bad{color:var(--bad-ink);background:rgba(255,69,58,.12);border:1px solid rgba(255,69,58,.26)}
.pill.nd{color:var(--ink-3);background:rgba(255,255,255,.05);border:1px solid var(--line-2)}
.prob{display:flex;align-items:center;gap:9px;white-space:nowrap}
.prob .mini{width:56px}.prob .mini i{background:var(--s-prob)}
.zs{display:flex;flex-wrap:wrap;gap:5px}
.z{display:inline-flex;align-items:baseline;gap:5px;padding:3px 9px;border-radius:8px;font-size:12px;color:var(--ink-2);background:rgba(255,255,255,.05);border:1px solid var(--line-2);white-space:nowrap}
.z b{color:var(--ink);font-weight:700}
.z .v{color:var(--ink-3)}
.z.alto{border-color:rgba(255,107,0,.45);background:rgba(255,107,0,.09)}
.vacio{padding:28px 12px;text-align:center;color:var(--ink-3)}

/* tooltip */
.tip{position:fixed;left:0;top:0;z-index:50;max-width:280px;padding:7px 10px;border-radius:10px;font-size:12px;font-weight:500;line-height:1.35;
  color:var(--ink);background:rgba(30,33,43,.94);border:1px solid var(--line);box-shadow:0 10px 28px -8px rgba(0,0,0,.7);
  pointer-events:none;opacity:0;transition:opacity .12s ease}
.tip.ver{opacity:1}

footer{margin:22px 2px 40px;font-size:12px;color:var(--ink-3);line-height:1.6}
footer p{margin:0 0 4px;max-width:64ch;text-wrap:pretty}

/* responsive */
@media (max-width:1080px){
  .kpis{grid-template-columns:1fr 1fr;grid-template-areas:"ef ef" "ti ti" "nba edge"}
}
@media (max-width:760px){
  .barra{gap:10px}
  .barra .seg-form{order:3;flex:1 1 100%;display:flex}
  .barra .seg-jug{flex:1 1 auto}
  .barra .seg-jug label{flex:1 0 auto;justify-content:center}
  .acciones .btn span{display:none}
  .kpis{grid-template-columns:1fr;grid-template-areas:"ef" "ti" "nba" "edge"}
  .ef-cuerpo{flex-direction:column;align-items:stretch}.anillo{align-self:center}
  .zfila{grid-template-columns:1fr auto;gap:10px 12px}
  .zfila .zbarras{grid-column:1/-1;grid-row:2}
  .zfila .zn{grid-row:1;grid-column:2;display:none}
  .zfila .zgap{grid-row:1;grid-column:2}
  .zeje{grid-template-columns:1fr}.zeje>span:not(.ticks){display:none}
  .sec{padding:18px 16px 16px}.card{padding:16px}
  table.hist thead{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)}
  table.hist,table.hist tbody{display:block}
  table.hist tbody tr{display:grid;grid-template-columns:1fr auto;gap:6px 10px;padding:14px 2px;border-bottom:1px solid var(--line-2)}
  table.hist tbody td{display:block;padding:0;border:0}
  table.hist td:nth-child(1){grid-column:1;grid-row:1}
  table.hist td:nth-child(4){grid-column:2;grid-row:1;text-align:right}
  table.hist td:nth-child(2),table.hist td:nth-child(3),table.hist td:nth-child(5){display:flex;gap:6px;font-size:13px}
  table.hist td:nth-child(2){grid-column:1;grid-row:2}
  table.hist td:nth-child(3){grid-column:2;grid-row:2;justify-content:flex-end}
  table.hist td:nth-child(5){grid-column:1/-1}
  table.hist td:nth-child(2)::before{content:"Jugador";color:var(--ink-3)}
  table.hist td:nth-child(3)::before{content:"Zona";color:var(--ink-3)}
  table.hist td:nth-child(5)::before{content:"Probabilidad";color:var(--ink-3)}
  table.hist td:nth-child(6){grid-column:1/-1}
  table.hist td[colspan]{grid-column:1/-1}
}
@media (pointer:coarse){.seg label,.seg button{min-height:38px}.btn,.vivo{min-height:40px}}

/* preferencias del sistema */
.sin-intro .anim{animation:none!important}
@media (prefers-reduced-motion:reduce){
  .anim,.vivo.on .punto::after{animation:none!important}
  .seg .thumb{transition:none!important}
  *{transition-duration:.01s!important}
  .btn:active svg{transform:none}
}
@media (prefers-reduced-transparency:reduce){
  .glass,.barra{background:#171A22;-webkit-backdrop-filter:none;backdrop-filter:none}
}
@media (prefers-contrast:more){
  :root{--line:rgba(255,255,255,.32);--line-2:rgba(255,255,255,.2);--ink-2:#E8E8EE;--ink-3:#C9C9D1}
  .glass,.barra{background:#12141A;-webkit-backdrop-filter:none;backdrop-filter:none}
}
@media print{body::before,.barra .acciones,.tip{display:none}.glass,.barra{background:#111;backdrop-filter:none;box-shadow:none}}
"""

# Antes del primer pintado: marca que hay JS y evita repetir las animaciones de entrada
# cuando la página se recarga sola con ?auto= (cada 3 s volver a barrer el anillo cansa).
JS_CABEZA = """(function(){var r=document.documentElement;r.className+=' js';
try{var k='hs-visto:'+location.pathname+location.search;if(sessionStorage.getItem(k))r.className+=' sin-intro';sessionStorage.setItem(k,'1')}catch(e){}})();"""

JS = r"""
(function(){
var d=document,ss;try{ss=window.sessionStorage}catch(e){ss=null}
function get(k){try{return ss&&ss.getItem(k)}catch(e){return null}}
function put(k,v){try{ss&&ss.setItem(k,v)}catch(e){}}
var quieto=window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches;

/* control segmentado: la píldora se desliza desde la opción anterior */
function ubicar(seg,el,animar){var t=seg.querySelector('.thumb');if(!t||!el)return;
  if(!animar)t.style.transition='none';
  t.style.width=el.offsetWidth+'px';t.style.transform='translateX('+el.offsetLeft+'px)';
  if(!animar){void t.offsetWidth;t.style.transition=''}}
var sj=d.querySelector('.seg-jug');
if(sj){var marcado=sj.querySelector('input:checked'),lab=marcado&&sj.querySelector('label[for="'+marcado.id+'"]');
  var prev=get('hs-jugador'),labPrev=prev!==null&&sj.querySelector('label[data-v="'+prev+'"]');
  if(labPrev&&labPrev!==lab&&!quieto){ubicar(sj,labPrev,false);requestAnimationFrame(function(){requestAnimationFrame(function(){ubicar(sj,lab,true)})})}
  else ubicar(sj,lab,false);
  if(lab&&lab.scrollIntoView&&sj.scrollWidth>sj.clientWidth)sj.scrollLeft=Math.max(0,lab.offsetLeft-24);
  put('hs-jugador',marcado?marcado.value:'');
  sj.addEventListener('change',function(e){var l=sj.querySelector('label[for="'+e.target.id+'"]');ubicar(sj,l,true);put('hs-jugador',get('hs-jugador')||'');e.target.form.submit()});
  addEventListener('resize',function(){ubicar(sj,sj.querySelector('label[for="'+(sj.querySelector('input:checked')||{}).id+'"]'),false)})}

/* filtro del historial (solo en el navegador, sin recargar) */
var sf=d.querySelector('.seg-filtro');
if(sf){sf.hidden=false;
  var filas=[].slice.call(d.querySelectorAll('table.hist tbody tr[data-res]')),vacio=d.getElementById('hist-vacio');
  var bs=[].slice.call(sf.querySelectorAll('button'));
  function aplicar(v,animar){var n=0,b0=null;
    filas.forEach(function(f){var ver=v==='todos'||f.getAttribute('data-res')===v;f.hidden=!ver;if(ver)n++});
    if(vacio)vacio.hidden=n>0||!filas.length;
    bs.forEach(function(b){var on=b.getAttribute('data-f')===v;b.setAttribute('aria-pressed',on?'true':'false');if(on)b0=b});
    ubicar(sf,b0,animar);put('hs-filtro',v)}
  bs.forEach(function(b){b.addEventListener('click',function(){aplicar(b.getAttribute('data-f'),true)})});
  var inicial=get('hs-filtro');aplicar(inicial&&sf.querySelector('[data-f="'+inicial+'"]')?inicial:'todos',false);
  addEventListener('resize',function(){ubicar(sf,sf.querySelector('[aria-pressed=true]'),false)})}

/* conservar el scroll entre recargas automáticas */
var kS='hs-scroll:'+location.search;
if(d.documentElement.className.indexOf('sin-intro')>-1){var y=+get(kS);if(y)scrollTo(0,y)}
addEventListener('pagehide',function(){put(kS,String(window.scrollY||0))});

/* tooltip único para barras y puntajes (solo con puntero fino) */
var tip=d.getElementById('tip'),act=null;
function mover(e){var w=tip.offsetWidth,h=tip.offsetHeight,x=Math.min(innerWidth-w-10,Math.max(10,e.clientX-w/2)),y=e.clientY-h-14;if(y<10)y=e.clientY+20;
  tip.style.transform='translate('+Math.round(x)+'px,'+Math.round(y)+'px)'}
d.addEventListener('pointerover',function(e){if(e.pointerType==='touch')return;var el=e.target.closest&&e.target.closest('[data-tip]');
  if(!el){return}act=el;tip.textContent=el.getAttribute('data-tip');tip.classList.add('ver');mover(e)});
d.addEventListener('pointermove',function(e){if(act)mover(e)});
d.addEventListener('pointerout',function(e){if(act&&!act.contains(e.relatedTarget)){act=null;tip.classList.remove('ver')}});
addEventListener('scroll',function(){if(act){act=null;tip.classList.remove('ver')}},{passive:true});
})();
"""

# Iconos dibujados como SVG en línea (trazo 2 px, mismo estilo en todo el tablero).
_ICO = {
    "ok": '<path d="M4 12.5l5 5L20 6.5"/>',
    "bad": '<path d="M6 6l12 12M18 6L6 18"/>',
    "sube": '<path d="M12 19V5M5.5 11.5L12 5l6.5 6.5"/>',
    "baja": '<path d="M12 5v14M5.5 12.5L12 19l6.5-6.5"/>',
    "recargar": '<path d="M20 11a8 8 0 1 0-2.3 5.7"/><path d="M20 4v7h-7"/>',
    "chip": ('<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9.5 2.5v3M14.5 2.5v3M9.5 18.5v3M14.5 18.5v3'
             'M2.5 9.5h3M2.5 14.5h3M18.5 9.5h3M18.5 14.5h3"/><rect x="9.5" y="9.5" width="5" height="5" rx=".6"/>'),
    "pulso": '<path d="M3 12h4l2.5-6 4 12 2.5-6H21"/>',
}


def ico(nombre, extra=""):
    return (f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
            f'stroke-linejoin="round" aria-hidden="true"{extra}>{_ICO[nombre]}</svg>')


LOGO = ('<svg width="30" height="30" viewBox="0 0 32 32" aria-hidden="true"><defs><linearGradient id="gradLogo" x1="0" y1="0" '
        'x2="1" y2="1"><stop offset="0" stop-color="#FF9F0A"/><stop offset="1" stop-color="#FF6B00"/></linearGradient></defs>'
        '<circle cx="16" cy="16" r="14" fill="url(#gradLogo)"/><g fill="none" stroke="#2A1200" stroke-width="1.6" '
        'stroke-linecap="round" opacity=".75"><path d="M2 16h28M16 2v28"/><path d="M6.2 6.2c3.2 2.6 5 6 5 9.8s-1.8 7.2-5 9.8"/>'
        '<path d="M25.8 6.2c-3.2 2.6-5 6-5 9.8s1.8 7.2 5 9.8"/></g></svg>')


FAVICON = ("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Ccircle cx='16' cy='16' "
           "r='14' fill='%23FF6B00'/%3E%3Cpath d='M2 16h28M16 2v28' stroke='%232A1200' stroke-width='1.6' opacity='.7'/%3E%3C/svg%3E")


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


def pill_resultado(resultado):
    if resultado == 1:
        return f'<span class="pill ok">{ico("ok")}Anotado</span>'
    if resultado == 0:
        return f'<span class="pill bad">{ico("bad")}Fallado</span>'
    return '<span class="pill nd">Sin etiqueta</span>'


def anillo(p, etiqueta="efectividad"):
    """Anillo de progreso SVG; el arco se barre una vez al cargar (keyframe desde --c)."""
    r = 64
    c = 2 * 3.141592653589793 * r
    arco = ""
    if p is not None and p > 0:
        off = c * (1 - min(1.0, p))
        arco = (f'<circle class="arco anim" cx="80" cy="80" r="{r}" stroke-dasharray="{c:.2f}" '
                f'stroke-dashoffset="{off:.2f}" style="--c:{c:.2f}"/>')
    largo = " largo" if p is not None and p >= 0.9995 else ""
    return (f'<div class="anillo{largo}" role="img" aria-label="{etiqueta}: {pct(p)}">'
            '<svg viewBox="0 0 160 160" aria-hidden="true"><defs><linearGradient id="gradAnillo" x1="0" y1="0" x2="1" y2="1">'
            '<stop offset="0" stop-color="#FF6B00"/><stop offset="1" stop-color="#FFB340"/></linearGradient></defs>'
            f'<circle class="pista-a" cx="80" cy="80" r="{r}"/>{arco}</svg>'
            f'<div class="centro"><b>{pct(p)}</b><small>{html.escape(etiqueta)}</small></div></div>')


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


def _barra(valor, clase, i, tip):
    if valor is None:
        return '<span class="pista"></span><span class="zval m">—</span>'
    return (f'<span class="pista"><i class="{clase} anim" style="width:{100 * min(1.0, valor):.1f}%;--i:{i}" '
            f'data-tip="{html.escape(tip)}"></i></span><span class="zval">{pct(valor)}</span>')


def bloque_comparativa(visibles, bench, quien):
    """Filas zona por zona: benchmark del scraping (O(1) en la TablaHash) frente al jugador."""
    e = html.escape
    conteo = tabla_por_zona(visibles)
    temporada = bench.buscar("meta:temporada") or ""
    nba = f"NBA {temporada}".strip()
    filas, filas_tabla = [], []
    for i, (zona, _, _, _) in enumerate(scraper.ZONAS[:3]):
        b = bench.buscar(zona)                      # consulta O(1) promedio
        c = conteo.buscar(zona)
        real = c[0] / c[1] if c else None
        ref = b["pct"] if b else None
        nombre = zona.replace("_", " ")
        if real is None or ref is None:
            dif = '<span class="mute">sin tiros en esta zona</span>' if real is None else "—"
        else:
            sube = real >= ref
            dif = (f'<span class="gap {"ok" if sube else "bad"}">{ico("sube" if sube else "baja")}'
                   f'{100 * (real - ref):+.1f} pts</span>')
        aprox = b and b["aprox"]
        etiqueta = e(b["etiqueta"]) + (' <span class="mute">(con FG%)</span>' if aprox else "")
        n_txt = f"{c[0]}/{c[1]}" if c else "0/0"
        tip_nba = f"{nba} · {b['etiqueta'] if b else nombre}: {pct(ref)}"
        filas.append(
            f'<div class="zfila"><div><span class="znom">{e(nombre.capitalize())}</span>'
            f'<span class="zref">{etiqueta}</span></div>'
            f'<div class="zbarras">'
            f'<div class="zb">{_barra(real, "s-jug", i, f"{quien} · {nombre}: {pct(real)} ({n_txt})")}</div>'
            f'<div class="zb">{_barra(ref, "s-nba", i, tip_nba)}</div>'
            f'</div><div class="zn">{n_txt}<small>anotados</small></div><div class="zgap">{dif}</div></div>')
        filas_tabla.append(f"<tr><td>{e(nombre)}</td><td>{etiqueta}</td><td>{pct(ref)}</td>"
                           f"<td>{pct(real)}</td><td>{n_txt}</td><td>{dif}</td></tr>")
    eje = ('<div class="zeje" aria-hidden="true"><span></span><span class="ticks"><span><span>0 %</span><span>25 %</span>'
           '<span>50 %</span><span>75 %</span><span>100 %</span></span><span></span></span><span></span><span></span></div>')
    return (f'<section class="sec glass" aria-labelledby="t-zona"><div class="cab">'
            f'<h2 id="t-zona">Comparativa por zona · {e(quien)}</h2>'
            f'<ul class="leyenda" style="margin:0"><li><span class="sw c-jug"></span>{e(quien)}</li>'
            f'<li><span class="sw c-nba"></span>{e(nba)}</li></ul></div>'
            f'<div class="zonas">{"".join(filas)}</div>{eje}'
            '<details class="datos"><summary>Ver como tabla</summary><div class="scroll">'
            '<table class="zona"><thead><tr><th>Zona</th><th>Benchmark</th><th>NBA</th>'
            f'<th>{e(quien)}</th><th>Anotados</th><th>Diferencia</th></tr></thead>'
            f'<tbody>{"".join(filas_tabla)}</tbody></table></div></details>'
            '<p class="nota">Benchmarks del scraping cargados en la tabla hash por zona; '
            'cada fila los consulta en O(1) promedio. La diferencia está en puntos porcentuales.</p></section>')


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
        est_txt = "—" if est is None else f"{est:.2f}"
        est_ef = T.ESTABILIDAD_NEUTRA if est is None else est
        parte_p, parte_e = T.PESO_PROB * t.prob / 100, T.PESO_ESTABILIDAD * est_ef
        tip = (f"{T.PESO_PROB} × {t.prob / 100:.2f} + {T.PESO_ESTABILIDAD} × {est_ef:.2f}"
               f"{' (neutra)' if est is None else ''} = {p:.3f}")
        medalla = f'<span class="medalla{" m" + str(i) if i <= 3 else ""}" aria-label="Puesto {i}">{i}</span>'
        filas.append(
            f"<tr><td>{medalla}</td><td><span class=\"clave\">{e(t.clave)}</span></td><td>{e(t.tirador)}</td>"
            f"<td><span class=\"nw\">{t.prob} %<span class=\"int8\">int8</span></span></td><td>{est_txt}</td>"
            f'<td><div class="puntaje"><span class="comp" data-tip="{e(tip)}">'
            f'<i class="p" style="width:{100 * parte_p:.1f}%"></i><i class="e" style="width:{100 * parte_e:.1f}%"></i></span>'
            f"<b>{p:.3f}</b></div></td><td>{pill_resultado(t.resultado)}</td></tr>")
    if not filas:
        filas.append(f'<tr><td colspan="7" class="vacio">No hay tiros con probabilidad del modelo.</td></tr>')
    return (f'<section class="sec glass" aria-labelledby="t-top"><div class="cab">'
            f'<h2 id="t-top">Top {k} tiros de la sesión</h2>'
            '<ul class="leyenda" style="margin:0"><li><span class="sw c-prob"></span>0,6 × probabilidad</li>'
            '<li><span class="sw c-est"></span>0,4 × estabilidad angular</li></ul></div>'
            '<div class="scroll"><table class="top"><thead><tr><th>#</th><th>Tiro</th><th>Jugador</th><th>Probabilidad</th>'
            '<th>Estabilidad angular</th><th>Puntaje</th><th>Resultado</th></tr></thead>'
            f'<tbody>{"".join(filas)}</tbody></table></div>'
            f'<p class="nota">Puntaje = 0,6 × probabilidad + 0,4 × estabilidad angular '
            f'(1 / (1 + media de |z| de los cinco ángulos)). Montículo mínimo de tamaño {k}: '
            f'O(n log {k}) para recorrer los tiros y O({k} log {k}) para ordenar el resultado.</p></section>')


def _url(**q):
    return "/?" + urlencode({k: v for k, v in q.items() if v is not None})


def pagina(lista, resumen, refs_nba, jugador=None, auto=None, contexto=None):
    e = html.escape
    d = refs_nba["datos"]
    bench = scraper.tabla_benchmarks(refs_nba)
    tiradores = sorted(k for k in resumen.claves())
    sel = jugador if jugador in tiradores else None
    visibles = [t for t in lista if sel is None or t.tirador == sel]
    auto_q = int(auto) if auto else None
    quien = f"Jugador {sel}" if sel else "Todos los jugadores"

    # --- selector segmentado (formulario GET: funciona sin JS)
    segs = ['<span class="thumb" aria-hidden="true"></span>']
    for i, (valor, texto) in enumerate([("", "Todos")] + [(k, k) for k in tiradores]):
        marcado = " checked" if (valor or None) == sel else ""
        segs.append(f'<input type="radio" id="j{i}" name="jugador" value="{e(valor)}"{marcado}>'
                    f'<label for="j{i}" data-v="{e(valor)}">{e(texto)}</label>')
    oculto = f'<input type="hidden" name="auto" value="{auto_q}">' if auto_q else ""
    selector = (f'<form method="get" action="/" class="seg-form"><fieldset class="seg seg-jug" id="j">'
                f'<legend>Jugador</legend>{"".join(segs)}</fieldset>{oculto}'
                '<noscript><button class="btn">Filtrar</button></noscript></form>')

    refrescar = "/?" + urlencode({"jugador": sel or "", "refrescar": "1"})
    if auto_q:
        vivo = (f'<a class="vivo on" href="{e(_url(jugador=sel or ""))}" '
                f'aria-label="En vivo: se actualiza cada {auto_q} s. Pulsa para pausar">'
                f'<span class="punto" aria-hidden="true"></span>En vivo · {auto_q} s</a>')
    else:
        vivo = (f'<a class="vivo" href="{e(_url(jugador=sel or "", auto=3))}" aria-label="Activar actualización cada 3 s">'
                '<span class="punto" aria-hidden="true"></span>Activar en vivo</a>')

    # --- KPI: efectividad
    anotados = sum(1 for t in visibles if t.resultado == 1)
    fallados = sum(1 for t in visibles if t.resultado == 0)
    sin_et = len(visibles) - anotados - fallados
    etiquetados = anotados + fallados
    efectividad = anotados / etiquetados if etiquetados else None
    con_prob = [t.prob for t in visibles if t.prob is not None]

    def dif_ft(real):
        if real is None:
            return ""
        return (f'<span class="{"ok" if real >= d["ft_pct"] else "bad"}">'
                f'{100 * (real - d["ft_pct"]):+.1f} pts vs FT% NBA</span>')

    def ref_txt(r):
        return (f"referencia: {r.ref.n} tiros anotados" if r.ref
                else "sin referencia (necesita 2 tiros anotados)")

    if sel:
        r = resumen[sel]
        datos_ef = (f'<div class="fila"><span>Anotados</span><b>{r.anotados}/{r.etiquetados}</b></div>'
                    f'<div class="fila"><span>Frente a la NBA</span><b>{dif_ft(r.pct_real) or "—"}</b></div>'
                    f'<div class="fila"><span>Prob. media del modelo</span><b>{pct(r.prob_media)}</b></div>'
                    f'<div class="fila"><span>Referencia z</span><b>{r.ref.n if r.ref else "sin"} tiros anotados</b></div>')
        lista_j = ""
    else:
        media_prob = sum(con_prob) / len(con_prob) / 100 if con_prob else None
        datos_ef = (f'<div class="fila"><span>Anotados</span><b>{anotados}/{etiquetados}</b></div>'
                    f'<div class="fila"><span>Frente a la NBA</span><b>{dif_ft(efectividad) or "—"}</b></div>'
                    f'<div class="fila"><span>Prob. media del modelo</span><b>{pct(media_prob)}</b></div>'
                    f'<div class="fila"><span>Jugadores</span><b>{len(tiradores)}</b></div>')
        items = []
        for k in tiradores:
            r = resumen[k]
            real = r.pct_real
            ancho = 0 if real is None else 100 * real
            sep = " · " if real is not None else ""
            items.append(
                f'<li><a href="{e(_url(jugador=k, auto=auto_q))}"><span class="nom">{e(k)}</span>'
                f'<span class="mini" aria-hidden="true"><i style="width:{ancho:.1f}%"></i></span>'
                f'<b>{pct(real)}</b><span class="det">{r.anotados}/{r.etiquetados} anotados{sep}{dif_ft(real)}<br>'
                f'prob. media del modelo {pct(r.prob_media)} · {ref_txt(r)}</span></a></li>')
        lista_j = f'<ul class="jugadores" aria-label="Efectividad por jugador">{"".join(items)}</ul>' if items else ""

    k_ef = (f'<article class="card glass k-ef"><div class="cab"><div><h2>Efectividad</h2>'
            f'<div class="quien">{e(quien)}</div></div></div>'
            f'<div class="ef-cuerpo">{anillo(efectividad)}<div class="ef-datos">{datos_ef}</div></div>{lista_j}</article>')

    # --- KPI: tiros detectados
    n = len(visibles)
    seg_a = [(anotados, "c-ok", "Anotados"), (fallados, "c-bad", "Fallados"), (sin_et, "c-nd", "Sin etiqueta")]
    barra_ap = "".join(f'<i class="{c}" style="flex:{v}" data-tip="{t}: {v} de {n}"></i>' for v, c, t in seg_a if v)
    k_ti = (f'<article class="card glass k-ti"><h2>Tiros detectados</h2><div class="quien">{e(quien)}</div>'
            f'<div class="big">{n}</div>'
            f'<div class="apilada" role="img" aria-label="{anotados} anotados, {fallados} fallados, {sin_et} sin etiqueta">'
            f'{barra_ap}</div>'
            '<ul class="leyenda">' + "".join(f'<li><span class="sw {c}"></span>{t} <b>{v}</b></li>' for v, c, t in seg_a) +
            f'</ul><p class="nota">{len(con_prob)} de {n} con probabilidad del modelo · '
            f'{len(lista)} tiros en total · {len(tiradores)} {"jugador" if len(tiradores) == 1 else "jugadores"}</p></article>')

    # --- KPI: NBA y nodo edge
    k_nba = (f'<article class="card glass k-nba"><h2>NBA {e(str(d["temporada"]))}</h2>'
             f'<div class="mid">FT {pct(d["ft_pct"])}</div>'
             f'<div class="mute" style="margin-top:6px">FG {pct(d["fg_pct"])} · 3P {pct(d.get("fg3_pct"))}</div>'
             f'<div class="mute" style="margin-top:6px">{etiqueta_estado(refs_nba)}</div></article>')
    k_edge = (f'<article class="card glass k-edge"><h2>Nodo edge</h2>'
              f'<div class="edge-t">{ico("chip")}<div><b>ATmega328P</b><span>@ 16 MHz • int8</span></div></div>'
              f'<div class="chips"><span class="chip">MLP 8-8-1</span><span class="chip">0 float</span>'
              f'<span class="chip">UART 115 200</span></div></article>')

    # --- historial de tiros
    filas = []
    for t in visibles:
        ref = resumen[t.tirador].ref
        tops = top3(t, ref)
        if tops:
            celda = '<div class="zs">' + "".join(
                f'<span class="z{" alto" if abs(z) >= 2 else ""}">{e(NOMBRES.buscar(n_, n_))} <b>z = {z:+.2f}</b> '
                f'<span class="v">{v} vs {m:.0f}</span></span>' for n_, z, v, m in tops) + "</div>"
        else:
            celda = '<span class="mute">sin referencia</span>'
        p = t.prob
        prob = ("—" if p is None else
                f'<div class="prob"><span class="mini" aria-hidden="true"><i style="width:{max(0, min(100, p))}%"></i>'
                f'</span>{p} %</div>')
        res_attr = "" if t.resultado not in (0, 1) else str(t.resultado)
        zona = e((t.posicion or "—").replace("_", " "))
        filas.append(f'<tr data-res="{res_attr}"><td>{e(t.clave)}</td><td>{e(t.tirador)}</td><td>{zona}</td>'
                     f"<td>{pill_resultado(t.resultado)}</td><td>{prob}</td><td>{celda}</td></tr>")
    if not filas:
        filas.append('<tr><td colspan="6" class="vacio">No hay tiros. Corre pc/vision_extract.py '
                     'para generar dataset/features/*_tiros.csv.</td></tr>')
    filtro = ('<div class="seg seg-filtro" role="group" aria-label="Filtrar por resultado" hidden>'
              '<span class="thumb" aria-hidden="true"></span>'
              f'<button type="button" data-f="todos" aria-pressed="true">Todos <span class="n">{n}</span></button>'
              f'<button type="button" data-f="1" aria-pressed="false">Anotados <span class="n">{anotados}</span></button>'
              f'<button type="button" data-f="0" aria-pressed="false">Fallados <span class="n">{fallados}</span></button></div>')
    historial = (f'<section class="sec glass" aria-labelledby="t-hist"><div class="cab"><h2 id="t-hist">Historial de tiros</h2>'
                 f'{filtro}</div><div class="scroll"><table class="hist"><thead><tr><th>Tiro</th><th>Jugador</th>'
                 '<th>Zona</th><th>Resultado</th><th>Probabilidad</th><th>Top 3 desviaciones |z|</th></tr></thead>'
                 f'<tbody>{"".join(filas)}</tbody></table></div>'
                 '<p class="vacio" id="hist-vacio" hidden>No hay tiros con ese resultado en esta vista.</p>'
                 '<p class="nota">Resaltados los rasgos con |z| ≥ 2. Cada chip muestra el valor del tiro frente a la '
                 'media de los tiros anotados del mismo jugador.</p></section>')

    extra = bloque_comparativa(visibles, bench, quien) + bloque_top5(visibles, resumen)
    ctx_txt = (f" JSON versionado: dataset/contexto_scraping.json, versión {contexto['version']}, "
               f"sha256 {e(contexto['sha256'][:12])}…" if contexto else "")
    recarga = f'<meta http-equiv="refresh" content="{int(auto)}">' if auto else ""
    return f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><meta name="theme-color" content="#090B10">
<title>HoopSense · tablero</title>{recarga}
<link rel="icon" href="{FAVICON}">
<script>{JS_CABEZA}</script><style>{CSS}</style></head><body>
<div class="wrap">
<header class="barra"><div class="marca">{LOGO}<h1>HoopSense <span>tablero del entrenador</span></h1></div>
{selector}
<div class="acciones">{vivo}<a class="btn" href="{e(refrescar)}" aria-label="Actualizar referencias NBA" title="Actualizar referencias NBA">{ico("recargar")}<span>Actualizar NBA</span></a></div>
</header>
<p class="sub">{len(lista)} tiros · {len(tiradores)} {"jugador" if len(tiradores) == 1 else "jugadores"} · desviaciones z contra los tiros anotados de cada jugador</p>
<main>
<div class="kpis">{k_ef}{k_ti}{k_nba}{k_edge}</div>
{extra}
{historial}
</main>
<footer><p>Fuente NBA: {e(refs_nba.get("fuente") or "respaldo offline")}.{ctx_txt}</p>
<p>z = (valor − media) / desviación, con la media de los tiros anotados del mismo jugador.</p></footer>
</div>
<div class="tip" id="tip" role="tooltip"></div>
<script>{JS}</script>
</body></html>"""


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
