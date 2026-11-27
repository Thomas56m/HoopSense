"""Pruebas de R5 (scraping con JSON versionado y benchmarks por zona) y R6 (tabla hash y
montículo top K usados en el tablero). No usan la red: urllib se reemplaza por un falso.

    python -m unittest dashboard.test_scraping_estructuras -v
    python -m unittest discover -s dashboard -v
"""
import io
import json
import os
import random
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import app                                   # noqa: E402
import scraper as S                          # noqa: E402
import test_tiros                            # noqa: E402
import tiros as T                            # noqa: E402
from monticulo3 import MonticuloK            # noqa: E402
from tabla_hash import TablaHash             # noqa: E402

# Fila con la forma de "League Averages - Per Game" de Basketball-Reference, incluidos los
# promedios por partido de FG, FGA, 3P y 3PA para calcular el 2P%.
HTML_COMPLETO = """
<table id="stats"><tbody>
<tr><th data-stat="ranker">1</th><td data-stat="season"><a href="/leagues/NBA_2026.html">2025-26</a></td>
<td data-stat="fg">41.2</td><td data-stat="fga">88.9</td><td data-stat="fg3">13.1</td><td data-stat="fg3a">36.5</td>
<td data-stat="fg_pct">.463</td><td data-stat="fg3_pct">.359</td><td data-stat="ft_pct">.784</td></tr>
</tbody></table>
"""
ROBOTS_OK = "User-agent: *\nDisallow: /dump/\n"


def respuesta(texto):
    """Objeto con read() y protocolo de contexto, como lo que devuelve urlopen."""
    return io.BytesIO(texto.encode("utf-8"))


def refs_de_prueba(**extra):
    d = {"temporada": "2025-26", "fg_pct": 0.463, "ft_pct": 0.784, "fg3_pct": 0.359, "fg2_pct": 0.536}
    d.update(extra)
    return {"datos": d, "estado": "red", "obtenido": 1_800_000_000.0, "edad_h": 0.0,
            "fuente": "prueba", "url": S.URL}


# ============================================================ R6: tabla hash

class PruebasTablaHash(unittest.TestCase):

    def test_colisiones_totales_siguen_funcionando(self):
        t = TablaHash(capacidad=4, funcion_hash=lambda k: 7)       # todas a la misma cubeta
        for zona in ("tiro_libre", "media_distancia", "triple"):
            t.insertar(zona, zona.upper())
        self.assertEqual(t.cadena_mas_larga(), 3)
        self.assertEqual(t.buscar("triple"), "TRIPLE")
        self.assertTrue(t.contiene("tiro_libre"))
        self.assertFalse(t.contiene("bandeja"))

    def test_redimensiona_y_conserva_los_datos(self):
        t = TablaHash(capacidad=4)
        for i in range(100):
            t.insertar(f"k{i}", i)
        self.assertGreater(t.capacidad, 4)
        self.assertLessEqual(t.factor_carga(), TablaHash.CARGA_MAX)
        self.assertTrue(all(t.buscar(f"k{i}") == i for i in range(100)))

    def test_cadenas_cortas_con_muchas_claves(self):
        """Con FNV-1a y factor de carga <= 0,75 las cadenas quedan cortas: búsqueda O(1) promedio."""
        t = TablaHash()
        for i in range(5000):
            t.insertar(f"S{i % 7:02d}_serie{i // 7:03d}#{i}", i)
        self.assertEqual(len(t), 5000)
        self.assertLessEqual(t.cadena_mas_larga(), 8)

    def test_actualizar_no_duplica(self):
        t = TablaHash()
        self.assertTrue(t.insertar("triple", 0.35))
        self.assertFalse(t.insertar("triple", 0.36))
        self.assertEqual((len(t), t["triple"]), (1, 0.36))


# ============================================================ R6: montículo top K

class PruebasMonticuloTopK(unittest.TestCase):

    def test_igual_a_ordenar_por_fuerza_bruta(self):
        rnd = random.Random(7)
        valores = [rnd.random() for _ in range(1000)]
        h = MonticuloK(5)
        for i, v in enumerate(valores):
            h.insertar(v, i)
        self.assertEqual([p for p, _ in h.top()], sorted(valores, reverse=True)[:5])

    def test_nunca_pasa_de_k(self):
        h = MonticuloK(5)
        for i in range(50):
            h.insertar(i, i)
            self.assertLessEqual(len(h), 5)
            self.assertTrue(h.es_monticulo())
        self.assertEqual(h.minimo()[0], 45)

    def test_un_menor_no_entra_si_esta_lleno(self):
        h = MonticuloK(3)
        for v in (5, 6, 7):
            h.insertar(v, v)
        self.assertFalse(h.insertar(1, "bajo"))
        self.assertEqual([p for p, _ in h.top()], [7, 6, 5])

    def test_top_no_modifica_el_monticulo(self):
        h = MonticuloK(5)
        for v in (3, 1, 4, 1, 5, 9, 2, 6):
            h.insertar(v, v)
        antes = len(h)
        h.top()
        self.assertEqual(len(h), antes)
        self.assertTrue(h.es_monticulo())


# ============================================================ R5: análisis y descarga

class PruebasAnalisisScraping(unittest.TestCase):

    def test_calcula_el_2p_con_los_promedios_por_partido(self):
        d = S.analizar_promedios(HTML_COMPLETO)
        self.assertEqual(d["temporada"], "2025-26")
        self.assertAlmostEqual(d["fg2_pct"], round((41.2 - 13.1) / (88.9 - 36.5), 3))
        self.assertAlmostEqual(d["fg3_pct"], 0.359)

    def test_sin_columnas_de_conteo_el_2p_queda_vacio(self):
        html = HTML_COMPLETO.replace('data-stat="fga"', 'data-stat="otra"')
        self.assertIsNone(S.analizar_promedios(html)["fg2_pct"])

    def test_urlopen_simulado_de_extremo_a_extremo(self):
        """Se reemplaza urllib.request.urlopen: robots.txt permitido y la página de la tabla."""
        pedidas = []

        def falso_urlopen(req, timeout=None):
            pedidas.append((req.full_url, req.get_header("User-agent")))
            return respuesta(HTML_COMPLETO)

        with mock.patch.object(urllib.request, "urlopen", falso_urlopen):
            html = S.descargar(abrir=urllib.request.urlopen, leer_robots=lambda: ROBOTS_OK, pausa=0)
        self.assertEqual(pedidas[0][0], S.URL)
        self.assertIn("HoopSense", pedidas[0][1])
        self.assertAlmostEqual(S.analizar_promedios(html)["ft_pct"], 0.784)


# ============================================================ R5: JSON versionado

class PruebasContexto(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.ruta = os.path.join(self.dir.name, "dataset", "contexto_scraping.json")
        self.cache = os.path.join(self.dir.name, "cache.json")

    def tearDown(self):
        self.dir.cleanup()

    def test_guarda_esquema_huella_y_fecha_iso(self):
        c = S.exportar_contexto(refs_de_prueba(), self.ruta, ahora=1_800_000_000.0)
        with open(self.ruta, encoding="utf-8") as f:
            disco = json.load(f)
        self.assertEqual(disco, c)
        self.assertEqual((disco["esquema"], disco["version"]), (S.ESQUEMA, 1))
        self.assertEqual(disco["sha256"], S.huella(disco["datos"]))
        self.assertEqual(disco["generado"], "2027-01-15T08:00:00+00:00")
        self.assertEqual(disco["url"], S.URL)

    def test_cargar_rechaza_datos_alterados(self):
        S.exportar_contexto(refs_de_prueba(), self.ruta)
        self.assertIsNotNone(S.cargar_contexto(self.ruta))
        with open(self.ruta, encoding="utf-8") as f:
            c = json.load(f)
        c["datos"]["ft_pct"] = 0.99                    # alguien cambió el número a mano
        with open(self.ruta, "w", encoding="utf-8") as f:
            json.dump(c, f)
        self.assertIsNone(S.cargar_contexto(self.ruta))

    def test_version_sube_solo_si_cambian_los_datos(self):
        S.exportar_contexto(refs_de_prueba(), self.ruta, ahora=1.0)
        self.assertEqual(S.exportar_contexto(refs_de_prueba(), self.ruta, ahora=2.0)["version"], 1)
        c = S.exportar_contexto(refs_de_prueba(ft_pct=0.790), self.ruta, ahora=3.0)
        self.assertEqual(c["version"], 2)
        self.assertEqual([h["version"] for h in c["historial"]], [1, 2])

    def test_no_exporta_el_respaldo_aproximado(self):
        with self.assertRaises(S.ErrorScraper):
            S.exportar_contexto({"datos": dict(S.RESPALDO), "estado": "offline"}, self.ruta)
        self.assertFalse(os.path.exists(self.ruta))

    def test_sin_red_ni_cache_usa_el_json_versionado(self):
        S.exportar_contexto(refs_de_prueba(), self.ruta)
        sin_red = lambda: (_ for _ in ()).throw(S.ErrorScraper("sin wifi"))  # noqa: E731
        r = S.obtener_referencias(self.cache, descargar_fn=sin_red, ruta_contexto=self.ruta)
        self.assertEqual(r["estado"], "contexto")
        self.assertAlmostEqual(r["datos"]["ft_pct"], 0.784)
        r2 = S.obtener_referencias(self.cache, descargar_fn=sin_red)   # sin ruta: comportamiento anterior
        self.assertEqual(r2["estado"], "offline")

    def test_cli_actualizar_y_resumen(self):
        salida = io.StringIO()
        S.main(["--actualizar"], ruta=self.cache, ruta_contexto=self.ruta,
               descargar_fn=lambda: HTML_COMPLETO, salida=salida)
        self.assertIn("versión 1", salida.getvalue())
        salida = io.StringIO()
        S.main(["--resumen"], ruta=self.cache, ruta_contexto=self.ruta, salida=salida)
        texto = salida.getvalue()
        self.assertIn("tiro_libre", texto)
        self.assertIn("78.4 %", texto)
        self.assertIn("sha256", texto)


# ============================================================ R5 + R6: benchmarks por zona

class PruebasBenchmarks(unittest.TestCase):

    def test_zonas_en_la_tabla_hash(self):
        b = S.tabla_benchmarks(refs_de_prueba())
        self.assertIsInstance(b, TablaHash)
        self.assertAlmostEqual(b.buscar("tiro_libre")["pct"], 0.784)
        self.assertAlmostEqual(b.buscar("media_distancia")["pct"], 0.536)
        self.assertAlmostEqual(b.buscar("triple")["pct"], 0.359)
        self.assertEqual(b.buscar("meta:temporada"), "2025-26")

    def test_sin_2p_usa_fg_y_lo_marca(self):
        r = refs_de_prueba(fg2_pct=None)
        v = S.tabla_benchmarks(r).buscar("media_distancia")
        self.assertTrue(v["aprox"])
        self.assertAlmostEqual(v["pct"], 0.463)

    def test_referencias_viejas_sin_3p(self):
        r = {"datos": {"temporada": "2025-26", "fg_pct": 0.47, "ft_pct": 0.78}, "estado": "cache"}
        self.assertIsNone(S.tabla_benchmarks(r).buscar("triple")["pct"])


# ============================================================ top 5 de la sesión

class PruebasTop5(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        filas = list(test_tiros.FILAS) + [
            [5, 700, 23.0, 83, 169, 112, 131, 160, 52, 139, 141, 90, 1, "media_distancia", 100, 100, ""],
            [6, 760, 25.0, 84, 168, 113, 131, 161, 51, 140, 141, 55, 0, "triple", 100, 100, ""],
            [7, 820, 27.0, 82, 167, 112, 130, 160, 52, 139, 140, "", "", "triple", 100, 100, ""],
        ]
        test_tiros.escribir_csv(self.dir.name, "S01_serie01", filas)
        test_tiros.escribir_csv(self.dir.name, "S02_serie01", test_tiros.FILAS[:3])
        self.patron = os.path.join(self.dir.name, "*_tiros.csv")
        _, self.resumen, self.lista = app.cargar(self.patron)

    def tearDown(self):
        self.dir.cleanup()

    def _refs(self):
        refs = TablaHash()
        for k, r in self.resumen.pares():
            if r.ref is not None:
                refs.insertar(k, r.ref)
        return refs

    def test_estabilidad_maxima_en_la_media(self):
        ref = self.resumen["S01"].ref
        t = T.Tiro("S01_x", 1, [round(m) for m in ref.media], 1, 50, "")
        self.assertGreater(T.estabilidad_angular(t, ref), 0.8)
        self.assertIsNone(T.estabilidad_angular(t, None))

    def test_top5_ordenado_limitado_y_sin_tiros_sin_probabilidad(self):
        top = T.top_k_tiros(self.lista, self._refs(), k=5)
        self.assertEqual(len(top), 5)
        puntajes = [p for p, _, _ in top]
        self.assertEqual(puntajes, sorted(puntajes, reverse=True))
        self.assertNotIn("S01_serie01#7", [t.clave for _, t, _ in top])
        todos = sorted((T.puntaje_tiro(t, self._refs().buscar(t.tirador)) for t in self.lista
                        if t.prob is not None), reverse=True)[:5]
        self.assertEqual([round(p, 9) for p in puntajes], [round(p, 9) for p in todos])

    # ---------------------------------------------------- renderizado en el tablero

    def test_pagina_muestra_comparativa_por_zona(self):
        h = app.pagina(self.lista, self.resumen, refs_de_prueba(), "S01")
        self.assertIn("Comparativa por zona · Jugador S01", h)
        self.assertIn("78.4 %", h)               # benchmark de tiro libre
        self.assertIn("53.6 %", h)               # benchmark de media distancia
        self.assertIn("75.0 %", h)               # S01 en tiro libre: 3/4
        self.assertIn("3/4", h)

    def test_pagina_muestra_top5(self):
        h = app.pagina(self.lista, self.resumen, refs_de_prueba())
        i = h.index("Top 5 tiros de la sesión")
        bloque = h[i:h.index("</table>", i)]
        self.assertEqual(bloque.count("<tr>") - 1, 5)          # 5 filas más el encabezado
        self.assertIn("Estabilidad angular", bloque)

    def test_auto_y_contexto_siguen_funcionando(self):
        ctx = {"version": 4, "sha256": "ab" * 32}
        h = app.pagina(self.lista, self.resumen, refs_de_prueba(), "S02", 3, ctx)
        self.assertIn('<meta http-equiv="refresh" content="3">', h)
        self.assertIn("versión 4", h)
        self.assertIn("Comparativa por zona · Jugador S02", h)

    def test_servidor_responde_con_los_bloques_nuevos(self):
        sin_red = {"datos": dict(S.RESPALDO), "estado": "offline", "obtenido": None, "edad_h": None}
        with mock.patch.object(S, "obtener_referencias", return_value=sin_red), \
                mock.patch.object(S, "cargar_contexto", return_value=None):
            srv = ThreadingHTTPServer(("127.0.0.1", 0), app.crear_manejador(self.patron, True))
            hilo = threading.Thread(target=srv.serve_forever, daemon=True)
            hilo.start()
            try:
                url = f"http://127.0.0.1:{srv.server_address[1]}/?jugador=S01&auto=3"
                with urllib.request.urlopen(url, timeout=5) as r:
                    cuerpo = r.read().decode("utf-8")
            finally:
                srv.shutdown()
                srv.server_close()
        self.assertIn("Comparativa por zona", cuerpo)
        self.assertIn("Top 5 tiros de la sesión", cuerpo)
        self.assertIn('content="3"', cuerpo)

    def test_servidor_rechaza_otro_host(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), app.crear_manejador(self.patron, True))
        hilo = threading.Thread(target=srv.serve_forever, daemon=True)
        hilo.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/"
            req = urllib.request.Request(url, headers={"Host": "ejemplo.com"})
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(req, timeout=5)
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertEqual(cm.exception.code, 403)


if __name__ == "__main__":
    unittest.main()
