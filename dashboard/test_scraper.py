"""Pruebas del scraper (sin red: la descarga se simula) y del tablero."""
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scraper as S

# Fragmento con la misma forma que la tabla de Basketball-Reference: fila de encabezado,
# temporada actual, temporada anterior y una tabla dentro de un comentario HTML.
HTML = """
<table id="stats"><thead><tr><th data-stat="ranker">Rk</th><th data-stat="season">Season</th>
<th data-stat="fg_pct">FG%</th><th data-stat="ft_pct">FT%</th></tr></thead><tbody>
<tr><th scope="row" data-stat="ranker">1</th>
<td class="left" data-stat="season"><a href="/leagues/NBA_2026.html">2025-26</a></td>
<td data-stat="fg_pct">.472</td><td data-stat="fg3_pct">.361</td><td data-stat="ft_pct">.781</td></tr>
<tr><th data-stat="ranker">2</th><td data-stat="season"><a href="/leagues/NBA_2025.html">2024-25</a></td>
<td data-stat="fg_pct">.468</td><td data-stat="fg3_pct">.359</td><td data-stat="ft_pct">.783</td></tr>
</tbody></table>
"""

ROBOTS_OK = "User-agent: *\nDisallow: /dump/\n"
ROBOTS_NO = "User-agent: *\nDisallow: /leagues/\n"


class Contador:
    """Descarga simulada que cuenta las llamadas."""

    def __init__(self, html=HTML, error=None):
        self.n, self.html, self.error = 0, html, error

    def __call__(self):
        self.n += 1
        if self.error:
            raise S.ErrorScraper(self.error)
        return self.html


class PruebasAnalisis(unittest.TestCase):

    def test_toma_la_temporada_mas_reciente(self):
        d = S.analizar_promedios(HTML)
        self.assertEqual(d["temporada"], "2025-26")
        self.assertAlmostEqual(d["fg_pct"], 0.472)
        self.assertAlmostEqual(d["ft_pct"], 0.781)
        self.assertAlmostEqual(d["fg3_pct"], 0.361)

    def test_dentro_de_comentario(self):
        d = S.analizar_promedios("<div><!--" + HTML + "--></div>")
        self.assertEqual(d["temporada"], "2025-26")

    def test_porcentaje_en_escala_100(self):
        h = HTML.replace(">.472<", ">47.2<").replace(">.781<", ">78.1<")
        d = S.analizar_promedios(h)
        self.assertAlmostEqual(d["fg_pct"], 0.472)
        self.assertAlmostEqual(d["ft_pct"], 0.781)

    def test_pagina_sin_tabla(self):
        with self.assertRaises(S.ErrorScraper):
            S.analizar_promedios("<html><body>Acceso denegado</body></html>")


class PruebasDescarga(unittest.TestCase):

    def test_descarga_simulada_con_user_agent(self):
        visto = {}

        def abrir(req, timeout):
            visto["ua"] = req.get_header("User-agent")
            visto["url"] = req.full_url
            return io.BytesIO(HTML.encode())

        html = S.descargar(abrir=abrir, leer_robots=lambda: ROBOTS_OK, pausa=0)
        self.assertIn("2025-26", html)
        self.assertEqual(visto["url"], S.URL)
        self.assertIn("HoopSense", visto["ua"])

    def test_respeta_robots(self):
        def abrir(req, timeout):
            raise AssertionError("no debía pedir la página")

        with self.assertRaises(S.ErrorScraper):
            S.descargar(abrir=abrir, leer_robots=lambda: ROBOTS_NO, pausa=0)

    def test_error_de_red(self):
        def abrir(req, timeout):
            raise urllib.error.URLError("sin conexión")

        with self.assertRaises(S.ErrorScraper):
            S.descargar(abrir=abrir, leer_robots=lambda: ROBOTS_OK, pausa=0)


class PruebasCache(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.ruta = os.path.join(self.dir.name, "cache_referencias.json")
        self.t0 = 1_800_000_000.0

    def tearDown(self):
        self.dir.cleanup()

    def test_primera_vez_descarga_y_guarda(self):
        d = Contador()
        r = S.obtener_referencias(self.ruta, ahora=self.t0, descargar_fn=d)
        self.assertEqual((r["estado"], d.n), ("red", 1))
        with open(self.ruta) as f:
            c = json.load(f)
        self.assertEqual(c["obtenido"], self.t0)
        self.assertEqual(c["datos"]["temporada"], "2025-26")

    def test_dentro_del_ttl_lee_la_cache(self):
        S.obtener_referencias(self.ruta, ahora=self.t0, descargar_fn=Contador())
        d = Contador(error="no debía llamarse")
        r = S.obtener_referencias(self.ruta, ahora=self.t0 + S.TTL - 1, descargar_fn=d)
        self.assertEqual((r["estado"], d.n), ("cache", 0))
        self.assertAlmostEqual(r["datos"]["ft_pct"], 0.781)
        self.assertAlmostEqual(r["edad_h"], 24.0, places=0)

    def test_ttl_vencido_vuelve_a_descargar(self):
        S.obtener_referencias(self.ruta, ahora=self.t0, descargar_fn=Contador())
        nuevo = Contador(HTML.replace("2025-26", "2026-27"))
        r = S.obtener_referencias(self.ruta, ahora=self.t0 + S.TTL, descargar_fn=nuevo)
        self.assertEqual((r["estado"], nuevo.n), ("red", 1))
        self.assertEqual(r["datos"]["temporada"], "2026-27")
        self.assertEqual(S.leer_cache(self.ruta)["obtenido"], self.t0 + S.TTL)

    def test_forzar_ignora_el_ttl(self):
        S.obtener_referencias(self.ruta, ahora=self.t0, descargar_fn=Contador())
        d = Contador()
        r = S.obtener_referencias(self.ruta, ahora=self.t0 + 60, forzar=True, descargar_fn=d)
        self.assertEqual((r["estado"], d.n), ("red", 1))

    def test_vencida_y_sin_red_usa_la_vieja(self):
        S.obtener_referencias(self.ruta, ahora=self.t0, descargar_fn=Contador())
        r = S.obtener_referencias(self.ruta, ahora=self.t0 + 3 * S.TTL,
                                  descargar_fn=Contador(error="sin red"))
        self.assertEqual(r["estado"], "cache_vencida")
        self.assertEqual(r["datos"]["temporada"], "2025-26")
        self.assertIn("sin red", r["error"])

    def test_sin_cache_y_sin_red_usa_respaldo(self):
        r = S.obtener_referencias(self.ruta, ahora=self.t0, descargar_fn=Contador(error="sin red"))
        self.assertEqual(r["estado"], "offline")
        self.assertEqual(r["datos"], S.RESPALDO)
        self.assertFalse(os.path.exists(self.ruta))      # el respaldo no se guarda como caché

    def test_cache_corrupta_se_ignora(self):
        with open(self.ruta, "w") as f:
            f.write("{esto no es json")
        d = Contador()
        r = S.obtener_referencias(self.ruta, ahora=self.t0, descargar_fn=d)
        self.assertEqual((r["estado"], d.n), ("red", 1))

    def test_reloj_hacia_atras_no_confia_en_la_cache(self):
        S.obtener_referencias(self.ruta, ahora=self.t0, descargar_fn=Contador())
        d = Contador()
        r = S.obtener_referencias(self.ruta, ahora=self.t0 - 10, descargar_fn=d)
        self.assertEqual(d.n, 1)
        self.assertEqual(r["estado"], "red")


class PruebasTablero(unittest.TestCase):
    """El tablero arma la página con CSV de prueba y referencias falsas."""

    def setUp(self):
        import test_tiros
        self.dir = tempfile.TemporaryDirectory()
        test_tiros.escribir_csv(self.dir.name, "S01_serie01", test_tiros.FILAS)
        test_tiros.escribir_csv(self.dir.name, "S02_serie01", test_tiros.FILAS[:3])
        self.patron = os.path.join(self.dir.name, "*_tiros.csv")
        self.refs = {"datos": {"temporada": "2025-26", "fg_pct": 0.472, "ft_pct": 0.781},
                     "estado": "cache", "edad_h": 2.0, "fuente": "prueba"}

    def tearDown(self):
        self.dir.cleanup()

    def test_resumen_por_jugador(self):
        import app
        _, resumen, lista = app.cargar(self.patron)
        self.assertEqual(len(lista), 7)
        self.assertEqual((resumen["S01"].anotados, resumen["S01"].etiquetados), (3, 4))
        self.assertAlmostEqual(resumen["S01"].pct_real, 0.75)

    def test_filtro_por_jugador(self):
        import app
        _, resumen, lista = app.cargar(self.patron)
        todos = app.pagina(lista, resumen, self.refs)
        solo = app.pagina(lista, resumen, self.refs, "S02")
        self.assertIn("S01_serie01#4", todos)
        self.assertNotIn("S01_serie01#4", solo)
        self.assertIn("S02_serie01#1", solo)
        self.assertIn("FT 78.1 %", solo)

    def test_top3_en_la_pagina(self):
        import app
        _, resumen, lista = app.cargar(self.patron)
        t = next(x for x in lista if x.clave == "S01_serie01#4")
        tops = app.top3(t, resumen["S01"].ref)
        self.assertEqual(len(tops), 3)
        self.assertIn("z = ", app.pagina(lista, resumen, self.refs, "S01"))

    def test_escapa_html(self):
        import app
        _, resumen, lista = app.cargar(self.patron)
        h = app.pagina(lista, resumen, self.refs, '<script>alert(1)</script>')
        self.assertNotIn("<script>alert(1)</script>", h)


if __name__ == "__main__":
    unittest.main()
