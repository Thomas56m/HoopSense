"""Rehace la columna prob de dataset/features/*_tiros.csv con el modelo desplegado (pc/model.json).

vision_extract.py escribe prob con el modelo que había al extraer cada clip. Después de exportar
pesos nuevos, esa columna queda vieja y el tablero mostraría probabilidades que la placa ya no da.
Este script la recalcula con hoopsense_ref.infer, que coincide bit a bit con el firmware, y con
--comprobar la compara contra las respuestas de la placa guardadas en dataset/logs/resp_*.csv.

    python pc/actualizar_prob.py --comprobar
"""
import argparse, csv, glob, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import hoopsense_ref as R  # noqa: E402

CARACT = ["codo_carga", "codo_salida", "rodilla_min", "tronco", "muneca",
          "angulo_salida", "vel_x", "vel_y"]


def actualizar(ruta, modelo):
    with open(ruta, newline="") as f:
        filas = list(csv.DictReader(f))
        campos = list(filas[0].keys()) if filas else None
    if not filas:
        return [], 0
    cambios = 0
    for fila in filas:
        p = R.infer([int(fila[c]) for c in CARACT], modelo)
        if fila["prob"] != str(p):
            fila["prob"] = str(p)
            cambios += 1
    with open(ruta, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)
    return [int(f["prob"]) for f in filas], cambios


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", default=os.path.join(ROOT, "dataset", "features", "*_tiros.csv"))
    ap.add_argument("--comprobar", action="store_true",
                    help="comparar con dataset/logs/resp_<serie>.csv cuando exista")
    a = ap.parse_args()
    modelo = R.load_model()
    aviso = R.aviso_escala(modelo)
    if aviso:
        sys.exit(aviso)
    total = cambiados = iguales = distintos = 0
    for ruta in sorted(glob.glob(a.csv)):
        probs, c = actualizar(ruta, modelo)
        total += len(probs)
        cambiados += c
        resp = os.path.join(ROOT, "dataset", "logs",
                            "resp_" + os.path.basename(ruta)[:-len("_tiros.csv")] + ".csv")
        if a.comprobar and os.path.exists(resp):
            with open(resp) as f:
                placa = [int(l.split(",")[1]) for l in f if l.startswith("R,")]
            for p, q in zip(probs, placa):
                iguales += p == q
                distintos += p != q
    print(f"{total} tiros, {cambiados} probabilidades actualizadas.")
    if a.comprobar:
        print(f"Contra la placa: {iguales} iguales, {distintos} distintas.")
        if distintos:
            sys.exit(1)


if __name__ == "__main__":
    main()
