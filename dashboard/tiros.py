"""Carga los *_tiros.csv que escribe pc/vision_extract.py, los indexa en la
TablaHash y calcula el top 3 de desviaciones |z| contra una referencia.

Claves:
  tiros       "S01_serie01#3"   -> registro del tiro
  referencias "S01"             -> medias y desviaciones del jugador (tiros anotados)

Uso rápido:
  python dashboard/tiros.py dataset/features/*_tiros.csv
"""
import csv
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tabla_hash import TablaHash
from monticulo3 import MonticuloK

CARACTERISTICAS = ["codo_carga", "codo_salida", "rodilla_min", "tronco",
                   "muneca", "angulo_salida", "vel_x", "vel_y"]


class Tiro:
    __slots__ = ("serie", "tirador", "numero", "feat", "resultado", "prob", "posicion")

    def __init__(self, serie, numero, feat, resultado, prob, posicion):
        self.serie = serie
        self.tirador = serie.split("_")[0]
        self.numero = numero
        self.feat = feat              # lista de 8 enteros, en el orden de CARACTERISTICAS
        self.resultado = resultado    # 1, 0 o None si no tiene etiqueta
        self.prob = prob
        self.posicion = posicion

    @property
    def clave(self):
        return f"{self.serie}#{self.numero}"


def _entero_o_none(s):
    s = (s or "").strip()
    return int(s) if s else None


def leer_csv_tiros(ruta):
    """Lee un *_tiros.csv con csv.reader (columnas por índice, sin dict)."""
    ruta = Path(ruta)
    serie = ruta.stem[:-len("_tiros")] if ruta.stem.endswith("_tiros") else ruta.stem
    with open(ruta, newline="", encoding="utf-8-sig") as f:
        filas = list(csv.reader(f))
    if not filas:
        return []
    cab = filas[0]
    try:
        i_tiro = cab.index("tiro")
        i_feat = [cab.index(c) for c in CARACTERISTICAS]
        i_res, i_prob = cab.index("resultado"), cab.index("prob")
    except ValueError as e:
        raise ValueError(f"{ruta}: falta una columna ({e})")
    i_pos = cab.index("posicion") if "posicion" in cab else None
    tiros = []
    for fila in filas[1:]:
        if not fila:
            continue
        tiros.append(Tiro(serie, int(fila[i_tiro]),
                          [int(fila[i]) for i in i_feat],
                          _entero_o_none(fila[i_res]),
                          _entero_o_none(fila[i_prob]),
                          fila[i_pos] if i_pos is not None else ""))
    return tiros


def indexar(rutas, tabla=None):
    """Mete todos los tiros de varios CSV en una TablaHash (clave -> Tiro)."""
    tabla = tabla or TablaHash()
    for r in rutas:
        for t in leer_csv_tiros(r):
            tabla.insertar(t.clave, t)
    return tabla


class Referencia:
    """Media y desviación estándar muestral de cada característica."""

    def __init__(self, media, desv, n):
        self.media, self.desv, self.n = media, desv, n

    @classmethod
    def desde_tiros(cls, tiros):
        tiros = list(tiros)
        n = len(tiros)
        if n < 2:
            raise ValueError(f"se necesitan al menos 2 tiros de referencia (hay {n})")
        media, desv = [], []
        for j in range(len(CARACTERISTICAS)):
            m = sum(t.feat[j] for t in tiros) / n
            var = sum((t.feat[j] - m) ** 2 for t in tiros) / (n - 1)
            media.append(m)
            desv.append(math.sqrt(var))
        return cls(media, desv, n)


def referencias_por_tirador(tabla, solo_anotados=True):
    """TablaHash tirador -> Referencia, con sus tiros anotados (resultado == 1)."""
    grupos = TablaHash()
    for _, t in tabla.pares():
        if solo_anotados and t.resultado != 1:
            continue
        lista = grupos.buscar(t.tirador)
        if lista is None:
            lista = []
            grupos.insertar(t.tirador, lista)
        lista.append(t)
    refs = TablaHash()
    for tirador, lista in grupos.pares():
        if len(lista) >= 2:
            refs.insertar(tirador, Referencia.desde_tiros(lista))
    return refs


def puntajes_z(tiro, ref):
    """Lista de (nombre, z). Si la desviación es 0, z = 0 (no hay con qué comparar)."""
    out = []
    for j, nombre in enumerate(CARACTERISTICAS):
        s = ref.desv[j]
        out.append((nombre, 0.0 if s == 0 else (tiro.feat[j] - ref.media[j]) / s))
    return out


def top_desviaciones(tiro, ref, k=3):
    """Las k características con mayor |z|, de mayor a menor: [(nombre, z, valor, media), ...]."""
    h = MonticuloK(k)
    for j, (nombre, z) in enumerate(puntajes_z(tiro, ref)):
        h.insertar(abs(z), (nombre, z, tiro.feat[j], ref.media[j]))
    return [item for _, item in h.top()]


def main(rutas):
    tabla = indexar(rutas)
    refs = referencias_por_tirador(tabla)
    print(f"{len(tabla)} tiros indexados, {len(refs)} referencias "
          f"(capacidad {tabla.capacidad}, cadena más larga {tabla.cadena_mas_larga()})")
    for clave, t in sorted(tabla.pares(), key=lambda p: (p[1].serie, p[1].numero)):
        ref = refs.buscar(t.tirador)
        if ref is None:
            print(f"  {clave}: sin referencia para {t.tirador}")
            continue
        top = ", ".join(f"{n} z={z:+.2f}" for n, z, _, _ in top_desviaciones(t, ref))
        print(f"  {clave:18s} res={t.resultado}  {top}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("uso: python dashboard/tiros.py dataset/features/*_tiros.csv")
    main(sys.argv[1:])
