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

La interfaz es una página editorial en cuatro bloques (hero 3D con scroll, duelo contra la NBA,
Top 5 y cierre con el nodo y el historial). Todo el CSS, SVG y JS va en línea: no usa CDN ni
fuentes externas, así el tablero funciona igual sin internet.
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
sys.path.insert(1, os.path.join(ROOT, "pc"))
import scraper                                       # noqa: E402
from hoopsense_ref import UNIDAD, CENTRO             # noqa: E402  escala de los paquetes (1/64)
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
# Página editorial en cuatro bloques, todo en línea (CSS, SVG y JS), sin CDN ni fuentes externas:
#   1. Hero fijo de 320vh: el balón en 3D (costuras proyectadas en JS) gira con el scroll
#      y detrás pasan tres actos: PURE PRECISION, EDGE INFERENCE y COURT TELEMETRY.
#   2. Duelo contra la NBA: comparativa por zona (TablaHash) y la trayectoria media del tiro.
#   3. Top 5 de la sesión (MonticuloK), con la fórmula del puntaje a la vista.
#   4. Cierre: ficha del nodo ATmega328P e historial completo con filtros.
# Sin JavaScript (o con movimiento reducido) los tres actos se ven uno debajo del otro y la
# página sigue siendo usable: el selector es un formulario GET y los enlaces llevan ?auto= y ?refrescar=1.

# Medidas reales del firmware (arduino-cli + avr-size, Arduino Uno). Se actualizan a mano
# si cambia el firmware; firmware/medir_memoria.py las vuelve a medir.
FLASH_USADA, FLASH_TOTAL = 6884, 32256
SRAM_USADA, SRAM_TOTAL = 699, 2048

CSS = r"""
:root{--naranja:#E35309;--naranja-2:#FF6A1A;--carbon:#0E0D0D;--ambar:#F5B800;--tinta:#111111;--final:#121316;
  --blanco:#F6F1EA;--gris:#A7A29B;--gris-2:#6E6A64;--linea:rgba(246,241,234,.14);--ok:#3DDC84;--bad:#FF5A4E;
  --display:"Helvetica Neue","Helvetica","Arial Nova","Arial",system-ui,sans-serif;
  --texto:-apple-system,BlinkMacSystemFont,"SF Pro Text","Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
  --mono:ui-monospace,"SF Mono",Menlo,Consolas,monospace;
  --ease:cubic-bezier(.22,1,.36,1);--borde:clamp(18px,4vw,56px);
  --lado:max(var(--borde),calc((100vw - 1320px) / 2 + var(--borde)))}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%;scroll-padding-top:96px}
body{margin:0;background:var(--carbon);color:var(--blanco);font:16px/1.5 var(--texto);
  -webkit-font-smoothing:antialiased;font-variant-numeric:tabular-nums;overflow-x:hidden}
a{color:inherit}
h1,h2,h3,p{margin:0}
.sr{position:absolute!important;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
.wrap{width:100%;max-width:1320px;margin:0 auto;padding:0 var(--borde)}
:focus-visible{outline:2px solid var(--ambar);outline-offset:3px;border-radius:6px}
.salto{position:fixed;left:12px;top:-60px;z-index:60;background:var(--ambar);color:var(--tinta);padding:10px 14px;border-radius:10px;font-weight:700}
.salto:focus{top:12px}

/* ---------- barra flotante */
.nav{position:fixed;z-index:40;top:14px;left:50%;transform:translateX(-50%);width:min(1240px,calc(100% - 24px));
  display:flex;align-items:center;gap:14px;padding:8px 8px 8px 18px;border-radius:999px;
  background:rgba(14,13,13,.78);border:1px solid rgba(255,255,255,.1);
  -webkit-backdrop-filter:blur(18px) saturate(1.4);backdrop-filter:blur(18px) saturate(1.4);
  box-shadow:0 10px 40px -12px rgba(0,0,0,.55)}
.logo{display:flex;align-items:center;gap:10px;font:800 13px/1 var(--display);letter-spacing:.12em;white-space:nowrap;text-decoration:none}
.logo svg{width:24px;height:24px;flex:none}
.logo b span{color:var(--naranja-2)}
.nav form{margin:0 auto 0 8px;min-width:0}
.seg{position:relative;display:flex;border:0;margin:0;padding:3px;border-radius:999px;background:rgba(255,255,255,.07);
  overflow-x:auto;scrollbar-width:none;isolation:isolate;min-width:0}
.seg::-webkit-scrollbar{display:none}
.seg legend{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)}
.seg input{position:absolute;opacity:0;pointer-events:none}
.seg label,.seg button{position:relative;z-index:1;display:inline-flex;align-items:center;gap:6px;min-height:36px;
  padding:0 15px;border:0;border-radius:999px;background:none;color:var(--gris);font:600 13px/1 var(--texto);
  cursor:pointer;white-space:nowrap;transition:color .2s var(--ease)}
.seg input:checked+label,.seg button[aria-pressed=true]{color:var(--tinta)}
.seg input:focus-visible+label{outline:2px solid var(--ambar);outline-offset:-2px}
.thumb{position:absolute;z-index:0;top:3px;left:0;height:calc(100% - 6px);border-radius:999px;background:var(--blanco);
  transition:transform .42s var(--ease),width .42s var(--ease)}
html:not(.js) .thumb{display:none}
html:not(.js) .seg input:checked+label{background:var(--blanco);color:var(--tinta)}
@media (hover:hover){.seg label:hover,.seg button:hover{color:var(--blanco)}
  .seg input:checked+label:hover,.seg button[aria-pressed=true]:hover{color:var(--tinta)}}
.acciones{display:flex;gap:8px;flex:none}
.btn{display:inline-flex;align-items:center;gap:8px;min-height:40px;padding:0 16px;border-radius:999px;border:1px solid rgba(255,255,255,.16);
  background:transparent;color:var(--blanco);font:600 13px/1 var(--texto);text-decoration:none;white-space:nowrap;
  transition:transform .2s var(--ease),background .2s var(--ease),border-color .2s var(--ease)}
.btn svg{width:15px;height:15px}
@media (hover:hover){.btn:hover{background:rgba(255,255,255,.08);transform:translateY(-1px)}}
.btn:active{transform:scale(.97)}
.btn.vivo .punto{width:8px;height:8px;border-radius:50%;background:var(--gris-2)}
.btn.vivo.on{background:var(--naranja);border-color:var(--naranja)}
.btn.vivo.on .punto{background:#fff;animation:latido 1.6s ease-in-out infinite}
@keyframes latido{50%{opacity:.35;transform:scale(.7)}}

/* ---------- 1. hero fijo */
.hero{position:relative;height:320vh;background:var(--naranja)}
.escena{position:sticky;top:0;height:100vh;height:100svh;overflow:hidden;
  background:rgb(var(--fondo,227 83 9));transition:background-color .2s linear}
.cancha{position:absolute;inset:0;width:100%;height:100%;opacity:calc(.22 * var(--a1,1));pointer-events:none}
.acto{position:absolute;inset:0;display:flex;flex-direction:column;justify-content:center;
  padding:110px 0 64px;pointer-events:none;will-change:opacity,transform}
.acto.a1{opacity:var(--a1,1);transform:translateY(calc((1 - var(--a1,1)) * -6vh))}
.acto.a2{opacity:var(--a2,0);transform:translateY(calc((1 - var(--a2,0)) * 6vh))}
.acto.a3{opacity:var(--a3,0);transform:translateY(calc((1 - var(--a3,0)) * 6vh));justify-content:flex-end}
.acto [data-activo]{pointer-events:auto}
.titular{font:900 clamp(56px,13.2vw,212px)/.84 var(--display);letter-spacing:-.055em;text-transform:uppercase;color:#FFF4EA}
.titular .l2{display:block;padding-left:8vw}
.bajada{margin-top:22px;font:800 clamp(13px,1.35vw,18px)/1.2 var(--display);letter-spacing:.32em;text-transform:uppercase;color:rgba(255,244,234,.86)}
.fila-cta{display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin-top:34px}
.pildora{display:inline-flex;align-items:center;gap:10px;min-height:44px;padding:0 18px;border-radius:999px;
  background:var(--carbon);color:var(--blanco);font:700 14px/1 var(--texto)}
.pildora b{font:800 18px/1 var(--display);color:var(--naranja-2)}
.cta{display:inline-flex;align-items:center;gap:10px;min-height:44px;padding:0 20px;border-radius:999px;background:#FFF4EA;
  color:var(--tinta);font:700 14px/1 var(--texto);text-decoration:none;white-space:nowrap;transition:transform .2s var(--ease)}
.cta svg{width:16px;height:16px}
@media (hover:hover){.cta:hover{transform:translateY(-2px)}}
.cta:active{transform:scale(.97)}
.insignia{display:inline-block;margin-top:26px;padding:12px 18px;border:1px solid rgba(255,244,234,.35);border-radius:12px;
  font:700 clamp(12px,1.2vw,15px)/1.2 var(--mono);letter-spacing:.14em;color:#FFF4EA;background:rgba(0,0,0,.18)}
.insignia small{display:block;margin-top:6px;font:500 11px/1.3 var(--texto);letter-spacing:.02em;color:rgba(255,244,234,.7)}
.a3 .titular{font-size:clamp(48px,9.6vw,152px)}
.kpis{display:grid;grid-template-columns:repeat(3,minmax(0,280px));gap:14px;margin-top:28px}
.kpi{position:relative;padding:18px 20px;border-radius:20px;background:rgba(14,13,13,.72);border:1px solid rgba(255,255,255,.1);
  -webkit-backdrop-filter:blur(14px);backdrop-filter:blur(14px)}
.kpi h3{font:700 11px/1 var(--texto);letter-spacing:.16em;text-transform:uppercase;color:var(--gris)}
.kpi .v{margin-top:10px;font:800 34px/1 var(--display);letter-spacing:-.02em}
.kpi .s{margin-top:8px;font-size:13px;color:var(--gris)}
.kpi-ef{display:flex;align-items:center;gap:16px}
.anillo{position:relative;width:84px;height:84px;flex:none}
.anillo svg{width:100%;height:100%;transform:rotate(-90deg)}
.anillo .pista-a{fill:none;stroke:rgba(255,255,255,.12);stroke-width:9}
.anillo .arco{fill:none;stroke:var(--naranja-2);stroke-width:9;stroke-linecap:round}
.anillo b{position:absolute;inset:0;display:grid;place-items:center;font:800 17px/1 var(--display)}
.apilada{display:flex;gap:2px;height:10px;margin-top:14px;border-radius:6px;overflow:hidden;background:rgba(255,255,255,.08)}
.apilada i{display:block;min-width:4px}
.c-ok{background:var(--ok)}.c-bad{background:var(--bad)}.c-nd{background:var(--gris-2)}

.balon-cont{position:absolute;left:50%;top:52%;width:min(54vh,40vw);aspect-ratio:1;
  transform:translate(-50%,-50%) translate(var(--bx,0px),var(--by,0px)) scale(var(--bs,1));will-change:transform;pointer-events:none}
.balon-cont svg{width:100%;height:100%;overflow:visible}
.sombra{position:absolute;left:50%;top:52%;width:min(46vh,36vw);height:min(7vh,5vw);border-radius:50%;
  transform:translate(-50%,0) translate(var(--bx,0px),calc(min(31vh,24vw) + var(--by,0px))) scale(var(--bs,1));
  background:radial-gradient(closest-side,rgba(0,0,0,.42),transparent);pointer-events:none}
.pista-scroll{position:absolute;left:50%;bottom:22px;transform:translateX(-50%);font:600 11px/1 var(--texto);
  letter-spacing:.24em;text-transform:uppercase;color:rgba(255,244,234,.7);opacity:var(--a1,1)}

/* entrada única del hero (no se repite en las recargas automáticas) */
html.js:not(.sin-intro) .balon-cont svg{animation:entra-balon 1.1s var(--ease) both}
html.js:not(.sin-intro) .a1 .titular,html.js:not(.sin-intro) .a1 .bajada,html.js:not(.sin-intro) .a1 .fila-cta{animation:entra-txt .9s var(--ease) both}
html.js:not(.sin-intro) .a1 .bajada{animation-delay:.12s}
html.js:not(.sin-intro) .a1 .fila-cta{animation-delay:.22s}
@keyframes entra-balon{from{opacity:0;transform:scale(.82) rotate(-18deg)}}
@keyframes entra-txt{from{opacity:0;transform:translateY(26px)}}

/* sin JS o con movimiento reducido: los actos uno debajo del otro, sin escena fija */
html:not(.js) .hero,.quieto .hero{height:auto}
html:not(.js) .escena,.quieto .escena{position:relative;height:auto;overflow:visible;background:var(--naranja)}
html:not(.js) .acto,.quieto .acto{position:relative;inset:auto;opacity:1;transform:none;min-height:auto;padding-top:120px;padding-bottom:40px}
html:not(.js) .acto.a2,.quieto .acto.a2{background:#1B0F0A}
html:not(.js) .acto.a3,.quieto .acto.a3{background:var(--carbon);padding-bottom:80px}
html:not(.js) .balon-cont,.quieto .balon-cont{position:relative;left:auto;top:auto;transform:none;margin:0 auto 20px;width:min(300px,70vw)}
html:not(.js) .sombra,.quieto .sombra,html:not(.js) .pista-scroll,.quieto .pista-scroll{display:none}
html:not(.js) .cancha,.quieto .cancha{opacity:.18}

/* ---------- bloques editoriales */
.bloque{position:relative;padding:clamp(72px,10vw,140px) 0}
.ojo{font:700 12px/1 var(--texto);letter-spacing:.2em;text-transform:uppercase}
.nota{margin-top:18px;font-size:13px;line-height:1.55;max-width:70ch}

/* 2. duelo: split carbón / naranja */
.duelo{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,.85fr);min-height:100vh}
.duelo .izq{background:var(--carbon);padding:clamp(104px,9vw,128px) clamp(20px,4vw,64px) clamp(56px,7vw,96px) var(--lado)}
.duelo .der{background:var(--naranja);color:#FFF4EA;padding:clamp(104px,9vw,128px) var(--lado) clamp(56px,7vw,96px) clamp(20px,4vw,64px);
  display:flex;flex-direction:column}
.eco{font:900 clamp(40px,5.4vw,84px)/.86 var(--display);letter-spacing:-.05em;text-transform:uppercase}
.eco span{display:block}
.eco .r1{opacity:.42}.eco .r2{opacity:.2}.eco .r3{opacity:.08}
.duelo h2{margin-top:40px;font:800 clamp(20px,2.2vw,28px)/1.15 var(--display);letter-spacing:-.01em}
.duelo .izq .nota{color:var(--gris)}
.leyenda{display:flex;flex-wrap:wrap;gap:8px 18px;margin:14px 0 0;padding:0;list-style:none;font-size:13px;color:var(--gris)}
.leyenda li{display:flex;align-items:center;gap:8px}
.sw{width:12px;height:12px;border-radius:3px}
.s-jug{background:var(--naranja-2)}.s-nba{background:var(--blanco)}
.zonas{margin-top:26px;display:grid;gap:22px}
.zfila{display:grid;grid-template-columns:170px minmax(0,1fr) 108px;gap:8px 18px;align-items:center}
.znom{display:block;font:800 17px/1.1 var(--display)}
.zref{display:block;margin-top:4px;font-size:12px;color:var(--gris)}
.zbarras{display:grid;gap:7px}
.zb{display:grid;grid-template-columns:minmax(0,1fr) 62px;gap:10px;align-items:center}
.pista{position:relative;height:12px;border-radius:0 6px 6px 0;background:rgba(255,255,255,.06)}
.pista i{position:absolute;inset:0 auto 0 0;border-radius:0 6px 6px 0;transform-origin:left}
.pista i.s-jug{background:var(--naranja-2)}.pista i.s-nba{background:var(--blanco)}
html.js:not(.sin-intro) .pista i.anim{animation:crece .9s var(--ease) both;animation-delay:calc(var(--i,0) * 90ms + .1s);animation-play-state:paused}
html.js .en-vista .pista i.anim{animation-play-state:running}
@keyframes crece{from{transform:scaleX(0)}}
.zval{font:700 13px/1 var(--texto);text-align:right}
.zval.m{color:var(--gris-2)}
.zgap{text-align:right;font-size:12px;line-height:1.3}
.gap{display:inline-flex;align-items:center;gap:4px;padding:6px 10px;border-radius:999px;font:700 12px/1 var(--texto);white-space:nowrap}
.gap svg{width:13px;height:13px}
.gap.ok{background:rgba(61,220,132,.14);color:var(--ok)}.gap.bad{background:rgba(255,90,78,.14);color:var(--bad)}
.mute{color:var(--gris-2)}
.zn{display:none}
.datos{margin-top:22px}
.datos summary{display:inline-flex;align-items:center;min-height:40px;padding:0 16px;border-radius:999px;border:1px solid var(--linea);
  cursor:pointer;font:600 13px/1 var(--texto);list-style:none;transition:background .2s var(--ease)}
.datos summary::-webkit-details-marker{display:none}
@media (hover:hover){.datos summary:hover{background:rgba(255,255,255,.06)}}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
table{width:100%;border-collapse:collapse;font-size:14px}
th{font:700 11px/1.2 var(--texto);letter-spacing:.12em;text-transform:uppercase;text-align:left;padding:10px 12px;color:var(--gris)}
td{padding:12px;border-top:1px solid var(--linea);vertical-align:top}
table.zona{margin-top:14px}
.tray{position:relative;margin-top:26px}
.tray svg{width:100%;height:auto;display:block}
.der .ojo{color:rgba(255,244,234,.82)}
.der h3{margin-top:14px;font:900 clamp(30px,3.6vw,52px)/.92 var(--display);letter-spacing:-.04em;text-transform:uppercase}
.metricas{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-top:22px}
.metrica{padding:16px;border-radius:16px;background:rgba(14,13,13,.16);border:1px solid rgba(255,244,234,.22)}
.metrica b{display:block;font:800 30px/1 var(--display);letter-spacing:-.02em}
.metrica span{display:block;margin-top:8px;font-size:12px;line-height:1.35;color:rgba(255,244,234,.85)}

/* 3. top 5 ámbar */
.top{background:var(--ambar);color:var(--tinta)}
.top .gigante{font:900 clamp(64px,15vw,236px)/.8 var(--display);letter-spacing:-.06em;text-transform:uppercase}
.top-cab{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,420px);gap:24px 48px;align-items:end}
.top h2{margin-top:22px;font:800 clamp(20px,2.2vw,28px)/1.15 var(--display)}
.formula{display:flex;flex-wrap:wrap;align-items:center;gap:8px;font:700 15px/1 var(--mono)}
.formula .t{display:inline-flex;align-items:center;gap:8px;padding:10px 12px;border-radius:10px;background:var(--tinta);color:var(--ambar)}
.formula .t.e{background:#FFF8E1;color:var(--tinta);border:1px solid rgba(17,17,17,.2)}
.formula .op{font-size:20px}
.top .nota{color:rgba(17,17,17,.78)}
table.ranking{margin-top:40px;font-size:15px}
table.ranking thead{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)}
table.ranking tbody{display:grid;gap:10px}
table.ranking tbody tr{display:grid;grid-template-columns:64px minmax(0,1.3fr) 70px 110px 100px minmax(0,1.6fr) 130px;
  align-items:center;gap:6px 14px;padding:14px 18px;border-radius:18px;background:#FFF8E1;
  box-shadow:0 1px 0 rgba(17,17,17,.12);transition:transform .22s var(--ease),box-shadow .22s var(--ease)}
@media (hover:hover){table.ranking tbody tr:hover{transform:translateY(-2px);box-shadow:0 10px 26px -14px rgba(17,17,17,.55)}}
table.ranking td{padding:0;border:0;vertical-align:middle}
.lbl{display:none;font:700 10px/1 var(--texto);letter-spacing:.12em;text-transform:uppercase;color:rgba(17,17,17,.55);margin-bottom:6px}
.medalla{display:grid;place-items:center;width:44px;height:44px;border-radius:50%;background:var(--tinta);color:var(--ambar);font:900 18px/1 var(--display)}
.medalla.m1{background:radial-gradient(circle at 30% 30%,#FFE58A,#C99200);color:var(--tinta)}
.medalla.m2{background:radial-gradient(circle at 30% 30%,#F2F2F2,#9C9C9C);color:var(--tinta)}
.medalla.m3{background:radial-gradient(circle at 30% 30%,#F0B27A,#9A5520);color:var(--tinta)}
.clave{font:700 14px/1.2 var(--mono);word-break:break-all}
.int8{margin-left:6px;padding:2px 6px;border-radius:6px;background:var(--tinta);color:var(--ambar);font:700 10px/1.4 var(--mono)}
.puntaje{display:flex;align-items:center;gap:10px}
.comp{position:relative;display:flex;flex:1;height:14px;border-radius:7px;background:rgba(17,17,17,.1);overflow:hidden}
.comp i{display:block;height:100%}
.comp .p{background:var(--tinta)}.comp .e{background:var(--naranja)}
.puntaje b{font:800 18px/1 var(--display);min-width:52px;text-align:right}
.res{display:inline-flex;align-items:center;gap:6px;padding:7px 11px;border-radius:999px;font:700 12px/1 var(--texto);white-space:nowrap}
.res svg{width:13px;height:13px}
.top .res.ok{background:#0F5132;color:#E7FFF1}.top .res.bad{background:#7A1B12;color:#FFECEA}.top .res.nd{background:rgba(17,17,17,.12)}
.vacio{padding:24px;text-align:center;color:var(--gris)}
.top .vacio{color:rgba(17,17,17,.7)}

/* 4. cierre y auditoría */
.final{background:var(--final)}
.banner{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,1fr);gap:28px 56px;align-items:end;
  padding-bottom:clamp(56px,7vw,96px);border-bottom:1px solid var(--linea)}
.banner .gigante{font:900 clamp(56px,10.5vw,168px)/.82 var(--display);letter-spacing:-.06em;text-transform:uppercase}
.banner .gigante span{display:block;color:var(--naranja-2)}
.ficha{display:grid;gap:14px}
.ficha .chip-t{display:flex;align-items:center;gap:12px}
.ficha .chip-t svg{width:40px;height:40px;color:var(--naranja-2)}
.ficha .chip-t b{display:block;font:800 22px/1.1 var(--display)}
.ficha .chip-t span{font-size:13px;color:var(--gris)}
.mem{display:grid;gap:8px}
.mem .t{display:flex;justify-content:space-between;gap:12px;font-size:13px;color:var(--gris)}
.mem .t b{color:var(--blanco);font-weight:700}
.mem .barra-m{position:relative;height:12px;border-radius:6px;background:rgba(255,255,255,.07);overflow:hidden}
.mem .barra-m i{position:absolute;inset:0 auto 0 0;background:var(--naranja-2);border-radius:6px}
.chips{display:flex;flex-wrap:wrap;gap:8px}
.chip{padding:8px 12px;border-radius:999px;border:1px solid var(--linea);font:600 12px/1 var(--mono);color:var(--blanco)}
.hist-cab{display:flex;flex-wrap:wrap;align-items:end;justify-content:space-between;gap:16px;margin-top:clamp(56px,7vw,96px)}
.hist-cab h2{font:800 clamp(26px,3vw,40px)/1 var(--display);letter-spacing:-.02em}
.seg-filtro{flex:none}
table.hist{margin-top:22px}
table.hist td:first-child{font-family:var(--mono);font-size:13px;white-space:nowrap}
table.hist td:nth-child(3){white-space:nowrap}
.res.ok{background:rgba(61,220,132,.14);color:var(--ok)}.res.bad{background:rgba(255,90,78,.14);color:var(--bad)}.res.nd{background:rgba(255,255,255,.07);color:var(--gris)}
.prob{display:flex;align-items:center;gap:8px;white-space:nowrap}
.mini{position:relative;width:56px;height:6px;border-radius:3px;background:rgba(255,255,255,.1);overflow:hidden}
.mini i{position:absolute;inset:0 auto 0 0;background:var(--naranja-2)}
.zs{display:flex;flex-wrap:wrap;gap:6px}
.z{display:inline-flex;flex-wrap:wrap;align-items:baseline;gap:6px;padding:6px 10px;border-radius:10px;background:rgba(255,255,255,.06);font-size:12.5px}
.z b{font-weight:700}
.z.alto{background:rgba(227,83,9,.22);color:#FFD9C4}
.z .v{color:var(--gris);font-size:11.5px}
.final .nota{color:var(--gris)}
footer{padding:36px 0 48px;border-top:1px solid var(--linea);font-size:13px;color:var(--gris);background:var(--final)}
footer p+p{margin-top:6px}
.tag{padding:3px 8px;border-radius:6px;background:rgba(245,184,0,.16);color:var(--ambar);font-size:12px}
.tip{position:fixed;z-index:70;left:0;top:0;max-width:280px;padding:8px 11px;border-radius:10px;background:var(--blanco);color:var(--tinta);
  font:600 12px/1.35 var(--texto);pointer-events:none;opacity:0;transition:opacity .15s}
.tip.ver{opacity:1}
[hidden]{display:none!important}

/* ---------- anchos menores */
@media (max-width:1100px){
  .kpis{grid-template-columns:repeat(3,minmax(0,1fr))}
  .duelo{grid-template-columns:1fr}
  .duelo .izq,.duelo .der{padding-left:var(--lado);padding-right:var(--lado)}
  .top-cab,.banner{grid-template-columns:1fr}
  table.ranking tbody tr{grid-template-columns:56px minmax(0,1fr) 64px 100px;grid-template-areas:none}
  table.ranking tbody td:nth-child(6){grid-column:1/-1}
  table.ranking tbody td:nth-child(5),table.ranking tbody td:nth-child(7){grid-column:auto}
  .lbl{display:block}
}
@media (max-width:760px){
  .nav{border-radius:22px;flex-wrap:wrap;padding:10px 10px 10px 14px;gap:10px}
  .nav form{order:3;flex:1 0 100%;margin:0}
  .seg-jug{width:100%}
  .seg-jug label{flex:1 0 auto;justify-content:center}
  .acciones{margin-left:auto}
  .btn span.txt{display:none}
  .acto{padding-top:150px;justify-content:flex-end;padding-bottom:56px}
  .titular .l2{padding-left:0}
  .logo b span,.logo b i{display:none}
  .kpis{grid-template-columns:1fr;max-width:420px;gap:10px}
  .kpi{padding:14px 16px}.kpi .v{font-size:28px}
  .a3{justify-content:flex-end;padding-bottom:28px}
  .balon-cont{width:min(64vw,40vh);top:56%}
  .zfila{grid-template-columns:1fr auto}
  .zbarras{grid-column:1/-1;grid-row:2}
  .zgap{grid-row:1;grid-column:2}
  .metricas{grid-template-columns:1fr 1fr}
  table.ranking tbody tr{grid-template-columns:48px minmax(0,1fr);padding:14px}
  table.ranking tbody td:nth-child(n+3){grid-column:1/-1}
  table.hist thead{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)}
  table.hist tbody tr{display:grid;grid-template-columns:1fr auto;gap:8px 10px;padding:14px 0;border-top:1px solid var(--linea)}
  table.hist td{padding:0;border:0}
  table.hist td:nth-child(n+5){grid-column:1/-1}
  .hist-cab{align-items:flex-start}
}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
@media print{.nav,.tip{display:none}.hero{height:auto}.escena{position:relative;height:auto}}
"""

# Antes del primer pintado: marca que hay JS y evita repetir las animaciones de entrada
# cuando la página se recarga sola con ?auto= (volver a ver la entrada cada 3 s cansa).
JS_CABEZA = """(function(){var r=document.documentElement;r.className+=' js';
try{if(matchMedia('(prefers-reduced-motion: reduce)').matches)r.className+=' quieto'}catch(e){}
try{var k='hs-visto:'+location.pathname+location.search;if(sessionStorage.getItem(k))r.className+=' sin-intro';sessionStorage.setItem(k,'1')}catch(e){}})();"""

JS = r"""
(function(){
var d=document,root=d.documentElement,ss;try{ss=window.sessionStorage}catch(e){ss=null}
function get(k){try{return ss&&ss.getItem(k)}catch(e){return null}}
function put(k,v){try{ss&&ss.setItem(k,v)}catch(e){}}
var quieto=root.className.indexOf('quieto')>-1;

/* ---------- control segmentado: la píldora se desliza desde la opción anterior */
function ubicar(seg,el,animar){var t=seg.querySelector('.thumb');if(!t||!el)return;
  if(!animar)t.style.transition='none';
  t.style.width=el.offsetWidth+'px';t.style.transform='translateX('+el.offsetLeft+'px)';
  if(!animar){void t.offsetWidth;t.style.transition=''}}
var sj=d.querySelector('.seg-jug');
if(sj){var marcado=sj.querySelector('input:checked'),lab=marcado&&sj.querySelector('label[for="'+marcado.id+'"]');
  var prev=get('hs-jugador'),labPrev=prev!==null&&sj.querySelector('label[data-v="'+prev+'"]');
  if(labPrev&&labPrev!==lab&&!quieto){ubicar(sj,labPrev,false);requestAnimationFrame(function(){requestAnimationFrame(function(){ubicar(sj,lab,true)})})}
  else ubicar(sj,lab,false);
  put('hs-jugador',marcado?marcado.value:'');
  sj.addEventListener('change',function(e){var l=sj.querySelector('label[for="'+e.target.id+'"]');ubicar(sj,l,true);e.target.form.submit()});
  addEventListener('resize',function(){ubicar(sj,sj.querySelector('label[for="'+(sj.querySelector('input:checked')||{}).id+'"]'),false)})}

/* ---------- filtro del historial (en el navegador, sin recargar) */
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

/* ---------- las barras crecen la primera vez que su bloque entra en pantalla */
if('IntersectionObserver' in window){var io=new IntersectionObserver(function(es){es.forEach(function(en){
    if(en.isIntersecting){en.target.classList.add('en-vista');io.unobserve(en.target)}})},{threshold:.25});
  [].forEach.call(d.querySelectorAll('[data-crece]'),function(el){io.observe(el)})}
else [].forEach.call(d.querySelectorAll('[data-crece]'),function(el){el.classList.add('en-vista')});

/* ---------- balón 3D: costuras y anillo proyectados sobre una esfera que gira con el scroll */
var hero=d.querySelector('.hero'),esc=d.querySelector('.escena'),svg=d.getElementById('balon');
if(hero&&esc&&svg&&!quieto){
  var R=150,cos=Math.cos,sin=Math.sin,PI=Math.PI,rad=PI/180;
  var costuras=[],N=96,i,t;
  function curva(f){var p=[];for(i=0;i<=N;i++){t=i/N*2*PI;p.push(f(t))}costuras.push(p)}
  curva(function(t){return[cos(t),sin(t),0]});                  /* ecuador */
  curva(function(t){return[0,cos(t),sin(t)]});                  /* meridiano */
  var r0=.72,c0=Math.sqrt(1-r0*r0);                              /* las dos costuras curvas */
  curva(function(t){return[c0,r0*cos(t),r0*sin(t)]});
  curva(function(t){return[-c0,r0*cos(t),r0*sin(t)]});
  var anillo=[];for(i=0;i<=120;i++){t=i/120*2*PI;anillo.push([1.42*cos(t),0,1.42*sin(t)])}
  var pC=d.getElementById('costuras'),pAd=d.getElementById('anillo-del'),pAt=d.getElementById('anillo-tras'),sat=d.getElementById('satelite');
  function mat(ax,ay,az){var a=ax*rad,b=ay*rad,c=az*rad,ca=cos(a),sa=sin(a),cb=cos(b),sb=sin(b),cc=cos(c),sc=sin(c);
    return[cc*cb,cc*sb*sa-sc*ca,cc*sb*ca+sc*sa, sc*cb,sc*sb*sa+cc*ca,sc*sb*ca-cc*sa, -sb,cb*sa,cb*ca]}
  function rot(m,p){return[m[0]*p[0]+m[1]*p[1]+m[2]*p[2],m[3]*p[0]+m[4]*p[1]+m[5]*p[2],m[6]*p[0]+m[7]*p[1]+m[8]*p[2]]}
  function trazo(pts,m,frente,esc_){var s='',ab=false,j,q,vis;
    for(j=0;j<pts.length;j++){q=rot(m,pts[j]);vis=frente?q[2]>-0.02:q[2]<=0.02;
      if(vis){s+=(ab?'L':'M')+(q[0]*R*esc_).toFixed(1)+' '+(-q[1]*R*esc_).toFixed(1);ab=true}else ab=false}
    return s}
  /* fotogramas clave: [progreso, rotX, rotY, rotZ, escala, desplazamiento X (vw), Y (vh)] */
  var K=[[0,-14,-28,-8,1,9,-2],[.35,-72,14,0,.92,6,-2],[.7,-18,58,28,.8,22,-8],[1,-10,74,34,.78,24,-8]];
  var ancho=innerWidth<=760;
  if(ancho)K=[[0,-14,-28,-8,.78,0,-20],[.35,-72,14,0,.74,0,-20],[.7,-18,58,28,.5,22,-30],[1,-10,74,34,.48,22,-30]];
  function suave(x){return x*x*(3-2*x)}
  function objetivo(p){for(var k=1;k<K.length;k++)if(p<=K[k][0]){var a=K[k-1],b=K[k],u=suave((p-a[0])/(b[0]-a[0])),o=[];
      for(var j=1;j<7;j++)o.push(a[j]+(b[j]-a[j])*u);return o}
    return K[K.length-1].slice(1)}
  var fondos=[[227,83,9],[27,15,10],[14,13,13]];
  function mezcla(p){var a,b,u;if(p<.35){a=fondos[0];b=fondos[1];u=suave(Math.max(0,(p-.12)/.23))}
    else{a=fondos[1];b=fondos[2];u=suave(Math.min(1,Math.max(0,(p-.5)/.2)))}
    return[0,1,2].map(function(c){return Math.round(a[c]+(b[c]-a[c])*u)}).join(' ')}
  function ventana(p,ini,fin,ent,sal){if(p<ini-ent||p>fin+sal)return 0;if(p<ini)return suave((p-ini+ent)/ent);if(p>fin)return 1-suave((p-fin)/sal);return 1}
  var cur=null,giro=0,tPrev=0,visible=true,raf=0,p=0;
  function progreso(){var h=hero.offsetHeight-innerHeight,y=-hero.getBoundingClientRect().top;return Math.min(1,Math.max(0,h>0?y/h:0))}
  function cuadro(ts){raf=0;var dt=tPrev?Math.min(.05,(ts-tPrev)/1000):.016;tPrev=ts;
    p=progreso();var o=objetivo(p);
    if(!cur)cur=o.slice();
    var f=1-Math.exp(-dt*7);for(var j=0;j<6;j++)cur[j]+=(o[j]-cur[j])*f;
    giro=(giro+dt*9)%360;
    var m=mat(cur[0],cur[1]+giro,cur[2]);
    var s='';for(var c=0;c<costuras.length;c++)s+=trazo(costuras[c],m,true,1);
    pC.setAttribute('d',s);
    var mA=mat(68,giro*2.2,cur[2]*.6);
    pAd.setAttribute('d',trazo(anillo,mA,true,1));pAt.setAttribute('d',trazo(anillo,mA,false,1));
    var qs=rot(mA,anillo[Math.floor((giro*3%360)/360*120)]);
    sat.setAttribute('cx',(qs[0]*R).toFixed(1));sat.setAttribute('cy',(-qs[1]*R).toFixed(1));sat.setAttribute('opacity',qs[2]>0?1:.25);
    esc.style.setProperty('--bs',cur[3].toFixed(3));
    esc.style.setProperty('--bx',(cur[4]*innerWidth/100).toFixed(1)+'px');
    esc.style.setProperty('--by',(cur[5]*innerHeight/100).toFixed(1)+'px');
    esc.style.setProperty('--fondo',mezcla(p));
    esc.style.setProperty('--a1',(1-suave(Math.min(1,Math.max(0,(p-.1)/.17)))).toFixed(3));
    esc.style.setProperty('--a2',ventana(p,.3,.5,.12,.1).toFixed(3));
    esc.style.setProperty('--a3',ventana(p,.68,1.5,.1,.1).toFixed(3));
    [].forEach.call(esc.querySelectorAll('[data-activo]'),function(el,ix){
      var a=+getComputedStyle(el.closest('.acto')).opacity;el.style.pointerEvents=a>.5?'auto':'none';
      el.toggleAttribute('inert',a<.5)});
    if(visible)raf=requestAnimationFrame(cuadro)}
  if('IntersectionObserver' in window){new IntersectionObserver(function(es){visible=es[0].isIntersecting;
      if(visible&&!raf){tPrev=0;raf=requestAnimationFrame(cuadro)}}).observe(hero)}
  raf=requestAnimationFrame(cuadro);
  addEventListener('resize',function(){ancho=innerWidth<=760})
}

/* ---------- conservar el scroll entre recargas automáticas */
var kS='hs-scroll:'+location.search;
if(root.className.indexOf('sin-intro')>-1){var y=+get(kS);if(y)scrollTo(0,y)}
addEventListener('pagehide',function(){put(kS,String(window.scrollY||0))});

/* ---------- tooltip único (solo con puntero fino) */
var tip=d.getElementById('tip'),act=null;
function mover(e){var w=tip.offsetWidth,h=tip.offsetHeight,x=Math.min(innerWidth-w-10,Math.max(10,e.clientX-w/2)),y=e.clientY-h-14;if(y<10)y=e.clientY+20;
  tip.style.transform='translate('+Math.round(x)+'px,'+Math.round(y)+'px)'}
d.addEventListener('pointerover',function(e){if(e.pointerType==='touch')return;var el=e.target.closest&&e.target.closest('[data-tip]');
  if(!el)return;act=el;tip.textContent=el.getAttribute('data-tip');tip.classList.add('ver');mover(e)});
d.addEventListener('pointermove',function(e){if(act)mover(e)});
d.addEventListener('pointerout',function(e){if(act&&!act.contains(e.relatedTarget)){act=null;tip.classList.remove('ver')}});
addEventListener('scroll',function(){if(act){act=null;tip.classList.remove('ver')}},{passive:true});
})();
"""

# Iconos SVG en línea (trazo 2 px, mismo estilo en todo el tablero).
_ICO = {
    "ok": '<path d="M4 12.5l5 5L20 6.5"/>',
    "bad": '<path d="M6 6l12 12M18 6L6 18"/>',
    "sube": '<path d="M12 19V5M5.5 11.5L12 5l6.5 6.5"/>',
    "baja": '<path d="M12 5v14M5.5 12.5L12 19l6.5-6.5"/>',
    "recargar": '<path d="M20 11a8 8 0 1 0-2.3 5.7"/><path d="M20 4v7h-7"/>',
    "chip": ('<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9.5 2.5v3M14.5 2.5v3M9.5 18.5v3M14.5 18.5v3'
             'M2.5 9.5h3M2.5 14.5h3M18.5 9.5h3M18.5 14.5h3"/><rect x="9.5" y="9.5" width="5" height="5" rx=".6"/>'),
    "abajo": '<path d="M12 5v14M6 13l6 6 6-6"/>',
}


def ico(nombre, extra=""):
    return (f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
            f'stroke-linejoin="round" aria-hidden="true"{extra}>{_ICO[nombre]}</svg>')


LOGO = ('<svg viewBox="0 0 32 32" aria-hidden="true"><circle cx="16" cy="16" r="14" fill="#E35309"/>'
        '<g fill="none" stroke="#1A0A02" stroke-width="1.7" stroke-linecap="round"><path d="M2 16h28M16 2v28"/>'
        '<path d="M6.2 6.2c3.2 2.6 5 6 5 9.8s-1.8 7.2-5 9.8"/><path d="M25.8 6.2c-3.2 2.6-5 6-5 9.8s1.8 7.2 5 9.8"/></g></svg>')

FAVICON = ("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Ccircle cx='16' cy='16' "
           "r='14' fill='%23E35309'/%3E%3Cpath d='M2 16h28M16 2v28' stroke='%231A0A02' stroke-width='1.6'/%3E%3C/svg%3E")

# Balón: esfera sombreada con textura de gránulos; las costuras y el anillo los dibuja el JS
# en cada cuadro. Sin JS se ven unas costuras fijas (las mismas curvas, sin rotar).
BALON = """<svg id="balon" viewBox="-230 -230 460 460" role="img" aria-label="Balón de baloncesto con anillo de telemetría">
<defs>
<radialGradient id="bBase" cx="36%" cy="30%" r="78%"><stop offset="0" stop-color="#FF9A4D"/><stop offset=".42" stop-color="#E8650F"/>
<stop offset=".8" stop-color="#A63C05"/><stop offset="1" stop-color="#5A1E02"/></radialGradient>
<radialGradient id="bBorde" cx="50%" cy="50%" r="50%"><stop offset=".72" stop-color="#000" stop-opacity="0"/><stop offset="1" stop-color="#000" stop-opacity=".45"/></radialGradient>
<radialGradient id="bBrillo" cx="32%" cy="24%" r="34%"><stop offset="0" stop-color="#FFF4E8" stop-opacity=".55"/><stop offset="1" stop-color="#FFF4E8" stop-opacity="0"/></radialGradient>
<pattern id="bGrano" width="7" height="7" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1.15" fill="#3A1402" opacity=".32"/>
<circle cx="5.5" cy="5.4" r=".9" fill="#FFD2A8" opacity=".14"/></pattern>
<clipPath id="bClip"><circle r="150"/></clipPath>
</defs>
<path id="anillo-tras" d="" fill="none" stroke="#FFF4EA" stroke-opacity=".28" stroke-width="2" stroke-dasharray="2 7" stroke-linecap="round"/>
<circle r="150" fill="url(#bBase)"/>
<circle r="150" fill="url(#bGrano)"/>
<g clip-path="url(#bClip)"><path id="costuras" d="M-150 0H150M0-150V150M108-104C78-60 70 60 108 104M-108-104C-78-60-70 60-108 104"
 fill="none" stroke="#1C0A02" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round"/></g>
<circle r="150" fill="url(#bBorde)"/>
<circle r="150" fill="url(#bBrillo)"/>
<path id="anillo-del" d="" fill="none" stroke="#FFF4EA" stroke-opacity=".85" stroke-width="2.4" stroke-dasharray="2 7" stroke-linecap="round"/>
<circle id="satelite" r="6" cx="0" cy="0" fill="#FFF4EA"/>
</svg>"""

CANCHA = """<svg class="cancha" viewBox="0 0 1600 900" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
<g fill="none" stroke="#FFF4EA" stroke-width="3"><rect x="60" y="60" width="1480" height="780"/>
<path d="M800 60V840"/><circle cx="800" cy="450" r="120"/><path d="M60 290h330v320H60M1540 290h-330v320h330"/>
<circle cx="390" cy="450" r="120"/><circle cx="1210" cy="450" r="120"/>
<path d="M60 130h120a400 400 0 0 1 0 640H60M1540 130h-120a400 400 0 0 0 0 640h120"/></g></svg>"""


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
        return f'<span class="res ok">{ico("ok")}Anotado</span>'
    if resultado == 0:
        return f'<span class="res bad">{ico("bad")}Fallado</span>'
    return '<span class="res nd">Sin etiqueta</span>'


def anillo(p, etiqueta="efectividad"):
    r = 40
    c = 2 * 3.141592653589793 * r
    arco = ""
    if p is not None and p > 0:
        arco = (f'<circle class="arco" cx="50" cy="50" r="{r}" stroke-dasharray="{c:.2f}" '
                f'stroke-dashoffset="{c * (1 - min(1.0, p)):.2f}"/>')
    return (f'<div class="anillo" role="img" aria-label="{html.escape(etiqueta)}: {pct(p)}">'
            f'<svg viewBox="0 0 100 100" aria-hidden="true"><circle class="pista-a" cx="50" cy="50" r="{r}"/>{arco}</svg>'
            f'<b>{"—" if p is None else f"{100 * p:.0f}%"}</b></div>')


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
    """Duelo contra la NBA, zona por zona: benchmark del scraping (O(1) en la TablaHash)
    frente al jugador. Va en el panel oscuro del bloque partido."""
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
            f'<span class="zref">{etiqueta} · {n_txt} anotados</span></div>'
            f'<div class="zbarras">'
            f'<div class="zb">{_barra(real, "s-jug", i, f"{quien} · {nombre}: {pct(real)} ({n_txt})")}</div>'
            f'<div class="zb">{_barra(ref, "s-nba", i, tip_nba)}</div>'
            f'</div><div class="zgap">{dif}</div></div>')
        filas_tabla.append(f"<tr><td>{e(nombre)}</td><td>{etiqueta}</td><td>{pct(ref)}</td>"
                           f"<td>{pct(real)}</td><td>{n_txt}</td><td>{dif}</td></tr>")
    return (f'<h2 id="t-zona">Comparativa por zona · {e(quien)}</h2>'
            f'<ul class="leyenda"><li><span class="sw s-jug"></span>{e(quien)}</li>'
            f'<li><span class="sw s-nba"></span>{e(nba)}</li></ul>'
            f'<div class="zonas" data-crece>{"".join(filas)}</div>'
            '<details class="datos"><summary>Ver como tabla</summary><div class="scroll">'
            '<table class="zona"><thead><tr><th>Zona</th><th>Benchmark</th><th>NBA</th>'
            f'<th>{e(quien)}</th><th>Anotados</th><th>Diferencia</th></tr></thead>'
            f'<tbody>{"".join(filas_tabla)}</tbody></table></div></details>'
            '<p class="nota">Los benchmarks del scraping viven en la tabla hash por zona (FNV-1a, '
            'encadenamiento) y cada fila los consulta en O(1) promedio. La diferencia está en puntos porcentuales.</p>')


def _media(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def bloque_trayectoria(visibles):
    """Panel naranja: trayectoria media del balón y rasgos clave, calculados de los tiros visibles."""
    def col(nombre):
        j = T.CARACTERISTICAS.index(nombre)
        return [t.feat[j] for t in visibles]
    ang = _media(col("angulo_salida"))
    codo = _media(col("codo_salida"))
    rodilla = _media(col("rodilla_min"))
    vx = _media([v - CENTRO for v in col("vel_x")])
    vy = _media([v - CENTRO for v in col("vel_y")])
    # vel_x y vel_y: desplazamiento del balón en 5 cuadros (167 ms), en 1/UNIDAD de la altura del jugador
    vel = None if vx is None else ((vx ** 2 + vy ** 2) ** 0.5) / UNIDAD / (5 / 30)
    # Parábola de forma (no a escala): sale con el ángulo medio y termina en el aro.
    import math
    a = 50.0 if ang is None else max(25.0, min(70.0, ang))
    th = math.radians(a)
    x0, y0, xa, ya = 60.0, 300.0, 474.0, 150.0
    dx, dy = xa - x0, y0 - ya
    k = (dx * math.tan(th) - dy) / dx ** 2          # y = y0 - x·tanθ + k·x², pasa por el aro
    pts = [f"{x0 + dx * i / 40:.1f} {y0 - (dx * i / 40) * math.tan(th) + k * (dx * i / 40) ** 2:.1f}" for i in range(41)]
    tray = "M" + " L".join(pts)
    flecha = (f'<path d="M{x0:.0f} {y0:.0f} l{60 * math.cos(th):.1f} {-60 * math.sin(th):.1f}" stroke="#1A0A02" '
              f'stroke-width="3" fill="none" stroke-linecap="round"/>')
    arco = (f'<path d="M{x0 + 34:.0f} {y0:.0f} A34 34 0 0 0 {x0 + 34 * math.cos(th):.1f} {y0 - 34 * math.sin(th):.1f}" '
            f'fill="none" stroke="#1A0A02" stroke-width="2"/>')
    etiqueta = "—" if ang is None else f"{ang:.0f}°"
    svg = (f'<svg viewBox="0 0 560 330" role="img" aria-label="Trayectoria media del balón, salida a {etiqueta}">'
           '<g fill="none" stroke="#FFF4EA" stroke-opacity=".35" stroke-width="2"><path d="M20 300H540"/>'
           '<path d="M500 300V150M500 150h-26"/><path d="M474 150h-18"/></g>'
           f'<path d="{tray}" fill="none" stroke="#FFF4EA" stroke-width="3" stroke-dasharray="6 8" stroke-linecap="round"/>'
           f'{flecha}{arco}<circle cx="{x0:.0f}" cy="{y0:.0f}" r="9" fill="#1A0A02"/>'
           f'<text x="{x0 + 44:.0f}" y="{y0 - 10:.0f}" fill="#1A0A02" font-size="15" font-weight="700">{etiqueta}</text>'
           f'<circle cx="{xa:.0f}" cy="{ya:.0f}" r="7" fill="none" stroke="#FFF4EA" stroke-width="2"/></svg>')

    def m(valor, unidad, txt, dec=0):
        v = "—" if valor is None else f"{valor:.{dec}f}{unidad}"
        return f'<div class="metrica"><b>{v}</b><span>{txt}</span></div>'
    metricas = (m(ang, "°", "ángulo medio de salida del balón") +
                m(vel, "", "velocidad de salida, alturas del jugador por segundo", 2) +
                m(codo, "°", "codo al soltar (brazo de tiro)") +
                m(rodilla, "°", "flexión máxima de rodilla"))
    return (f'<p class="ojo">Trayectoria media · {len(visibles)} tiros</p>'
            '<h3>Release<br>geometry</h3>'
            f'<div class="tray">{svg}</div><div class="metricas">{metricas}</div>')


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
            f"<tr><td>{medalla}</td><td><span class=\"lbl\">Tiro</span><span class=\"clave\">{e(t.clave)}</span></td>"
            f"<td><span class=\"lbl\">Jugador</span>{e(t.tirador)}</td>"
            f"<td><span class=\"lbl\">Probabilidad</span>{t.prob} %<span class=\"int8\">int8</span></td>"
            f"<td><span class=\"lbl\">Estabilidad</span>{est_txt}</td>"
            f'<td><span class="lbl">Puntaje</span><div class="puntaje"><span class="comp" data-tip="{e(tip)}" '
            f'aria-label="{e(tip)}"><i class="p" style="width:{100 * parte_p:.1f}%"></i>'
            f'<i class="e" style="width:{100 * parte_e:.1f}%"></i></span><b>{p:.3f}</b></div></td>'
            f"<td>{pill_resultado(t.resultado)}</td></tr>")
    if not filas:
        filas.append('<tr><td colspan="7" class="vacio">No hay tiros con probabilidad del modelo.</td></tr>')
    return (f'<section class="bloque top" id="top" aria-labelledby="t-top"><div class="wrap">'
            '<div class="top-cab"><div><p class="gigante" aria-hidden="true">Top 5<br>shots</p>'
            f'<h2 id="t-top">Top {k} tiros de la sesión</h2></div>'
            '<div><div class="formula" aria-label="Puntaje igual a 0,6 por probabilidad más 0,4 por estabilidad angular">'
            '<span class="t">0.6 × prob</span><span class="op">+</span><span class="t e">0.4 × estabilidad</span></div>'
            f'<p class="nota">La estabilidad angular es 1 / (1 + media de |z| de los cinco ángulos) frente a los '
            f'tiros anotados del mismo jugador. Un montículo mínimo de tamaño {k} recorre los tiros en O(n log {k}) '
            f'y ordena el resultado en O({k} log {k}).</p></div></div>'
            '<div class="scroll"><table class="ranking"><thead><tr><th>#</th><th>Tiro</th><th>Jugador</th><th>Probabilidad</th>'
            '<th>Estabilidad angular</th><th>Puntaje</th><th>Resultado</th></tr></thead>'
            f'<tbody>{"".join(filas)}</tbody></table></div></div></section>')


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
    temporada = e(str(d["temporada"]))

    # --- barra: selector segmentado (formulario GET: funciona sin JS) y acciones
    segs = ['<span class="thumb" aria-hidden="true"></span>']
    for i, (valor, texto) in enumerate([("", "Todos")] + [(k, k) for k in tiradores]):
        marcado = " checked" if (valor or None) == sel else ""
        segs.append(f'<input type="radio" id="j{i}" name="jugador" value="{e(valor)}"{marcado}>'
                    f'<label for="j{i}" data-v="{e(valor)}">{e(texto)}</label>')
    oculto = f'<input type="hidden" name="auto" value="{auto_q}">' if auto_q else ""
    selector = (f'<form method="get" action="/"><fieldset class="seg seg-jug">'
                f'<legend>Jugador</legend>{"".join(segs)}</fieldset>{oculto}'
                '<noscript><button class="btn">Filtrar</button></noscript></form>')
    refrescar = "/?" + urlencode({"jugador": sel or "", "refrescar": "1"})
    if auto_q:
        vivo = (f'<a class="btn vivo on" href="{e(_url(jugador=sel or ""))}" '
                f'aria-label="En vivo: se actualiza cada {auto_q} s. Pulsa para pausar">'
                f'<span class="punto" aria-hidden="true"></span><span>En vivo · {auto_q} s</span></a>')
    else:
        vivo = (f'<a class="btn vivo" href="{e(_url(jugador=sel or "", auto=3))}" '
                'aria-label="Activar la actualización cada 3 s">'
                '<span class="punto" aria-hidden="true"></span><span>En vivo · 3 s</span></a>')
    nav = (f'<header class="nav"><a class="logo" href="#inicio" aria-label="HoopSense, inicio">{LOGO}'
           f'<span class="sr">HoopSense</span><b aria-hidden="true">HOOPSENSE <span>// EDGE AI</span></b></a>'
           f'{selector}<div class="acciones">{vivo}'
           f'<a class="btn" href="{e(refrescar)}" aria-label="Actualizar referencias NBA">{ico("recargar")}'
           '<span class="txt">Actualizar NBA</span></a></div></header>')

    # --- cifras de la vista
    anotados = sum(1 for t in visibles if t.resultado == 1)
    fallados = sum(1 for t in visibles if t.resultado == 0)
    sin_et = len(visibles) - anotados - fallados
    etiquetados = anotados + fallados
    efectividad = anotados / etiquetados if etiquetados else None
    n = len(visibles)
    dif_ft = ("" if efectividad is None else
              f'{100 * (efectividad - d["ft_pct"]):+.1f} pts frente al FT% de la NBA')

    # --- 1. hero en tres actos
    acto1 = (f'<div class="acto a1"><div class="wrap">'
             '<h1 class="titular">Pure<span class="l2">precision</span></h1>'
             '<p class="bajada">Real-time shot biomechanics</p>'
             f'<div class="fila-cta" data-activo><span class="pildora">{e(quien)} <b>{pct(efectividad)}</b> efectividad</span>'
             f'<a class="cta" href="#telemetria">Explorar telemetría {ico("abajo")}</a></div>'
             '</div></div>')
    acto2 = ('<div class="acto a2"><div class="wrap">'
             '<p class="titular" aria-hidden="false">Edge<span class="l2">inference</span></p>'
             '<p class="insignia">ATMEGA328P · 16 MHZ · INT8 · OBJETIVO &lt; 1 MS'
             '<small>La latencia en la placa todavía se está midiendo con micros().</small></p>'
             '</div></div>')
    seg_a = [(anotados, "c-ok", "Anotados"), (fallados, "c-bad", "Fallados"), (sin_et, "c-nd", "Sin etiqueta")]
    barra_ap = "".join(f'<i class="{c}" style="flex:{v}" data-tip="{t}: {v} de {n}"></i>' for v, c, t in seg_a if v)
    kpis = (f'<div class="kpis" data-activo>'
            f'<div class="kpi kpi-ef">{anillo(efectividad)}<div><h3>Efectividad</h3>'
            f'<div class="s">{anotados}/{etiquetados} anotados · {e(quien)}</div>'
            f'<div class="s">{e(dif_ft) or "sin tiros etiquetados"}</div></div></div>'
            f'<div class="kpi"><h3>Anotados vs. fallados</h3><div class="v">{anotados} <span class="mute">/</span> {fallados}</div>'
            f'<div class="apilada" role="img" aria-label="{anotados} anotados, {fallados} fallados, {sin_et} sin etiqueta">{barra_ap}</div>'
            f'<div class="s">{n} tiros detectados · {sin_et} sin etiqueta</div></div>'
            f'<div class="kpi"><h3>NBA {temporada}</h3><div class="v">FT {pct(d["ft_pct"])}</div>'
            f'<div class="s">FG {pct(d["fg_pct"])} · 3P {pct(d.get("fg3_pct"))}</div>'
            f'<div class="s">{etiqueta_estado(refs_nba)}</div></div></div>')
    acto3 = (f'<div class="acto a3"><div class="wrap"><p class="titular">Court<span class="l2">telemetry</span></p>'
             f'{kpis}</div></div>')
    hero = (f'<section class="hero" id="inicio" aria-label="HoopSense"><div class="escena">{CANCHA}'
            f'{acto1}{acto2}{acto3}<div class="sombra" aria-hidden="true"></div>'
            f'<div class="balon-cont">{BALON}</div>'
            '<p class="pista-scroll" aria-hidden="true">Desliza</p></div></section>')

    # --- 2. duelo contra la NBA
    duelo = ('<section class="duelo" id="telemetria" aria-labelledby="t-zona">'
             '<div class="izq"><p class="eco" aria-hidden="true">'
             '<span>No cloud.</span><span>No floats.</span><span class="r1">No floats.</span>'
             '<span class="r2">No floats.</span><span class="r3">No floats.</span></p>'
             f'<p class="sr">Sin nube y sin punto flotante: la decisión se toma en el microcontrolador.</p>'
             f'{bloque_comparativa(visibles, bench, quien)}</div>'
             f'<div class="der">{bloque_trayectoria(visibles)}</div></section>')

    # --- 3. top 5
    top5 = bloque_top5(visibles, resumen)

    # --- 4. cierre: nodo y auditoría
    def barra_mem(nombre, usado, total):
        return (f'<div class="mem"><div class="t"><span>{nombre}</span><b>{usado:,} / {total:,} B · '
                f'{100 * usado / total:.1f}%</b></div><div class="barra-m" role="img" '
                f'aria-label="{nombre}: {100 * usado / total:.1f} % usado"><i style="width:{100 * usado / total:.1f}%">'
                '</i></div></div>')
    banner = ('<div class="banner"><p class="gigante">Ready<span>for court</span></p>'
              f'<div class="ficha"><div class="chip-t">{ico("chip")}<div><b>ATmega328P</b>'
              '<span>Arduino Uno · 16 MHz · 8 bits, sin FPU</span></div></div>'
              f'{barra_mem("Flash", FLASH_USADA, FLASH_TOTAL)}{barra_mem("SRAM", SRAM_USADA, SRAM_TOTAL)}'
              '<div class="chips"><span class="chip">0 floats</span><span class="chip">MLP 8-8-1 · int8</span>'
              '<span class="chip">81 parámetros</span><span class="chip">UART 115,200</span></div>'
              '<p class="nota">Medido con arduino-cli y avr-size para el Arduino Uno.</p></div></div>')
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
              f'<button type="button" data-f="todos" aria-pressed="true">Todos {n}</button>'
              f'<button type="button" data-f="1" aria-pressed="false">Anotados {anotados}</button>'
              f'<button type="button" data-f="0" aria-pressed="false">Fallados {fallados}</button></div>')
    historial = (f'<div class="hist-cab"><h2 id="t-hist">Historial de tiros · {e(quien)}</h2>{filtro}</div>'
                 '<div class="scroll"><table class="hist"><thead><tr><th>Tiro</th><th>Jugador</th>'
                 '<th>Zona</th><th>Resultado</th><th>Probabilidad</th><th>Top 3 desviaciones |z|</th></tr></thead>'
                 f'<tbody>{"".join(filas)}</tbody></table></div>'
                 '<p class="vacio" id="hist-vacio" hidden>No hay tiros con ese resultado en esta vista.</p>'
                 '<p class="nota">Resaltados los rasgos con |z| ≥ 2. Cada chip muestra el valor del tiro frente a la '
                 'media de los tiros anotados del mismo jugador.</p>')
    final = (f'<section class="bloque final" id="auditoria" aria-labelledby="t-hist"><div class="wrap">'
             f'{banner}{historial}</div></section>')

    ctx_txt = (f" JSON versionado: dataset/contexto_scraping.json, versión {contexto['version']}, "
               f"sha256 {e(contexto['sha256'][:12])}…" if contexto else "")
    recarga = f'<meta http-equiv="refresh" content="{int(auto)}">' if auto else ""
    return f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><meta name="theme-color" content="#E35309">
<title>HoopSense · Edge AI basketball shot analytics</title>{recarga}
<meta name="description" content="Tablero de HoopSense: predicción del tiro en un ATmega328P, comparativa con la NBA y ranking de la sesión.">
<link rel="icon" href="{FAVICON}">
<script>{JS_CABEZA}</script><style>{CSS}</style></head><body>
<a class="salto" href="#telemetria">Saltar a la telemetría</a>
{nav}
<main>
{hero}
{duelo}
{top5}
{final}
</main>
<footer><div class="wrap"><p>Fuente NBA: {e(refs_nba.get("fuente") or "respaldo offline")} · {etiqueta_estado(refs_nba)}.{ctx_txt}</p>
<p>z = (valor − media) / desviación, con la media de los tiros anotados del mismo jugador. {len(lista)} tiros · {len(tiradores)} {"jugador" if len(tiradores) == 1 else "jugadores"}.</p></div></footer>
<div class="tip" id="tip" role="tooltip"></div>
<script>{JS}</script>
</body></html>"""


# ---------------------------------------------------------------- servidor

def crear_manejador(patron, sin_red):
    class Manejador(BaseHTTPRequestHandler):
        def do_GET(self):
            # Solo se atiende a este mismo equipo. Una página externa que apunte su dominio
            # a 127.0.0.1 llega con otro Host y recibe 403, así no puede leer el tablero.
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
            if host not in ("127.0.0.1", "localhost", "::1"):
                self.send_error(403)
                return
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
