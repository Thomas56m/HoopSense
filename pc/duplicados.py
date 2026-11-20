"""Videos repetidos en dataset/raw (mismo md5) y exclusión de series del entrenamiento.

    python pc/duplicados.py                      solo informa
    python pc/duplicados.py --mover              mueve los repetidos a dataset/excluidos/
    python pc/duplicados.py --excluir S01_serie01 --motivo "escala vieja, sin video"

De cada grupo de videos idénticos se queda el de nombre menor (S01_tiro01) y los demás se
mueven, con todo lo que cuelga de ellos, a dataset/excluidos/ conservando la carpeta:
  raw/<serie>.*  raw/<serie>_*.csv  features/<serie>_*.csv  packets/<serie>.bin
  control/<serie>_control.mp4
train_model.py, evaluar.py y el tablero leen dataset/features/*_tiros.csv y kappa.py recibe
archivos de dataset/raw/, así que lo que está en dataset/excluidos/ no entra en ninguno.
Cada exclusión queda anotada en dataset/excluidos/excluidos.csv (para deshacerla basta con
mover los archivos de vuelta).
"""
import argparse
import csv
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIDEO = {".mov", ".mp4", ".m4v", ".avi"}
CAMPOS = ["serie", "motivo", "igual_a", "md5", "archivos"]


def md5(ruta, bloque=1 << 20):
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(bloque), b""):
            h.update(b)
    return h.hexdigest()


def grupos_repetidos(carpeta_raw):
    """{md5: [videos ordenados por nombre]} solo para los md5 con más de un video."""
    por_md5 = {}
    for v in sorted(Path(carpeta_raw).iterdir()):
        if v.is_file() and v.suffix.lower() in VIDEO:
            por_md5.setdefault(md5(v), []).append(v)
    return {h: vs for h, vs in por_md5.items() if len(vs) > 1}


def archivos_de(ds, serie):
    """Todo lo que pertenece a una serie dentro de dataset/ (rutas existentes)."""
    ds = Path(ds)
    pats = [("raw", f"{serie}.*"), ("raw", f"{serie}_*.csv"), ("features", f"{serie}_*.csv"),
            ("packets", f"{serie}.bin"), ("control", f"{serie}_control.mp4")]
    out = []
    for sub, pat in pats:
        out += sorted(p for p in (ds / sub).glob(pat) if p.is_file() and p not in out)
    return out


def excluir(ds, serie, motivo, igual_a="", huella="", mover=True):
    """Mueve los archivos de la serie a dataset/excluidos/<sub>/ y la anota en excluidos.csv."""
    ds = Path(ds)
    arch = archivos_de(ds, serie)
    if not arch:
        raise SystemExit(f"No hay archivos de {serie} en {ds}")
    if mover:
        for p in arch:
            dest = ds / "excluidos" / p.relative_to(ds)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                raise SystemExit(f"Ya existe {dest}; no sobrescribo")
            shutil.move(str(p), str(dest))
        manifiesto = ds / "excluidos" / "excluidos.csv"
        nuevo = not manifiesto.exists()
        with open(manifiesto, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CAMPOS)
            if nuevo:
                w.writeheader()
            w.writerow(dict(serie=serie, motivo=motivo, igual_a=igual_a, md5=huella,
                            archivos=" ".join(str(p.relative_to(ds)) for p in arch)))
    return arch


def main(argv=None):
    ap = argparse.ArgumentParser(description="Videos repetidos y series excluidas del entrenamiento")
    ap.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    ap.add_argument("--mover", action="store_true", help="mover los repetidos (sin esto, solo informa)")
    ap.add_argument("--excluir", metavar="SERIE", help="excluir una serie concreta (p. ej. S01_serie01)")
    ap.add_argument("--motivo", default="", help="motivo de --excluir, queda en excluidos.csv")
    a = ap.parse_args(argv)

    if a.excluir:
        arch = excluir(a.dataset, a.excluir, a.motivo or "excluida a mano")
        print(f"{a.excluir}: {len(arch)} archivos movidos a {a.dataset / 'excluidos'}")
        return 0

    grupos = grupos_repetidos(a.dataset / "raw")
    if not grupos:
        print("No hay videos repetidos en dataset/raw.")
        return 0
    for h, vs in grupos.items():
        queda = vs[0].stem
        print(f"md5 {h}: {len(vs)} videos idénticos; se queda {vs[0].name}")
        for v in vs[1:]:
            arch = excluir(a.dataset, v.stem, "video idéntico", queda, h, mover=a.mover)
            print(f"  {'movido' if a.mover else 'repetido'}: {v.stem} ({len(arch)} archivos)")
    if not a.mover:
        print("Nada movido. Repite con --mover para sacarlos del entrenamiento y la kappa.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
