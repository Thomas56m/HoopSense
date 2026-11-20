"""Pruebas de duplicados.py con un dataset de juguete.
    python -m pytest pc/test_duplicados.py -v
"""
import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import duplicados as D                 # noqa: E402


def dataset():
    ds = Path(tempfile.mkdtemp()) / "dataset"
    for sub in ("raw", "features", "packets", "control"):
        (ds / sub).mkdir(parents=True)
    for serie, contenido in (("S01_tiro01", b"A"), ("S01_tiro02", b"A"), ("S01_tiro03", b"B"),
                             ("S01_tiro10", b"A")):
        (ds / "raw" / f"{serie}.MOV").write_bytes(contenido)
        for extra in (".csv", ".orig.csv", "_angel.csv", "_thomas.csv"):
            (ds / "raw" / f"{serie}{extra}").write_text("tiro,resultado\n1,1\n")
        (ds / "features" / f"{serie}_tiros.csv").write_text("x")
        (ds / "features" / f"{serie}_cuadros.csv").write_text("x")
        (ds / "packets" / f"{serie}.bin").write_bytes(b"\xff")
    (ds / "features" / "S01_tiro100_tiros.csv").write_text("no es de tiro10")
    return ds


class PruebasDuplicados(unittest.TestCase):

    def test_grupos(self):
        ds = dataset()
        g = D.grupos_repetidos(ds / "raw")
        self.assertEqual(len(g), 1)
        self.assertEqual([v.stem for v in next(iter(g.values()))], ["S01_tiro01", "S01_tiro02", "S01_tiro10"])

    def test_archivos_de_no_confunde_tiro10_con_tiro100(self):
        nombres = [p.name for p in D.archivos_de(dataset(), "S01_tiro10")]
        self.assertEqual(len(nombres), 8)
        self.assertNotIn("S01_tiro100_tiros.csv", nombres)

    def test_solo_informa_sin_mover(self):
        ds = dataset()
        D.main(["--dataset", str(ds)])
        self.assertTrue((ds / "raw" / "S01_tiro02.MOV").exists())
        self.assertFalse((ds / "excluidos").exists())

    def test_mover(self):
        ds = dataset()
        D.main(["--dataset", str(ds), "--mover"])
        for serie in ("S01_tiro02", "S01_tiro10"):
            self.assertEqual(D.archivos_de(ds, serie), [])
            self.assertTrue((ds / "excluidos" / "raw" / f"{serie}.MOV").exists())
            self.assertTrue((ds / "excluidos" / "features" / f"{serie}_tiros.csv").exists())
        self.assertEqual(len(D.archivos_de(ds, "S01_tiro01")), 8)     # el que se queda, intacto
        self.assertEqual(sorted(p.name for p in (ds / "features").glob("*_tiros.csv")),
                         ["S01_tiro01_tiros.csv", "S01_tiro03_tiros.csv", "S01_tiro100_tiros.csv"])
        with open(ds / "excluidos" / "excluidos.csv") as f:
            filas = list(csv.DictReader(f))
        self.assertEqual([(r["serie"], r["igual_a"]) for r in filas],
                         [("S01_tiro02", "S01_tiro01"), ("S01_tiro10", "S01_tiro01")])
        D.main(["--dataset", str(ds), "--mover"])                     # segunda vez: ya no hay nada
        self.assertEqual(len(D.grupos_repetidos(ds / "raw")), 0)

    def test_excluir_a_mano(self):
        ds = dataset()
        D.main(["--dataset", str(ds), "--excluir", "S01_tiro03", "--motivo", "escala vieja"])
        self.assertFalse((ds / "features" / "S01_tiro03_tiros.csv").exists())
        with open(ds / "excluidos" / "excluidos.csv") as f:
            self.assertEqual(next(csv.DictReader(f))["motivo"], "escala vieja")
        with self.assertRaises(SystemExit):
            D.main(["--dataset", str(ds), "--excluir", "S09_nada"])


if __name__ == "__main__":
    unittest.main()
