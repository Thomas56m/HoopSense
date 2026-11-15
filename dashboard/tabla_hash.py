"""Tabla hash hecha a mano, con encadenamiento separado.

- Cada cubeta es una lista de pares [clave, valor]. No se usa dict ni set.
- La función hash es FNV-1a de 32 bits sobre la clave como texto. Es determinista
  (el hash() de Python cambia entre ejecuciones para str), así Mac y Windows
  ubican cada clave en la misma cubeta.
- Crece al doble cuando el factor de carga pasa de 0,75.

Complejidad: buscar / insertar / borrar O(1) promedio, O(n) peor caso
(todas las claves en la misma cubeta).
"""

FNV_OFFSET = 2166136261
FNV_PRIME = 16777619


def fnv1a(clave):
    h = FNV_OFFSET
    for b in str(clave).encode("utf-8"):
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFF
    return h


class TablaHash:
    CARGA_MAX = 0.75

    def __init__(self, capacidad=8, funcion_hash=fnv1a):
        if capacidad < 1:
            raise ValueError("la capacidad debe ser al menos 1")
        self._hash = funcion_hash          # se puede cambiar en pruebas para forzar colisiones
        self._cubetas = [[] for _ in range(capacidad)]
        self._n = 0

    # ---------------------------------------------------------------- básico

    def _indice(self, clave, m=None):
        return self._hash(clave) % (m or len(self._cubetas))

    def insertar(self, clave, valor):
        """Inserta o actualiza. Devuelve True si la clave era nueva."""
        cubeta = self._cubetas[self._indice(clave)]
        for par in cubeta:
            if par[0] == clave:
                par[1] = valor
                return False
        cubeta.append([clave, valor])
        self._n += 1
        if self._n / len(self._cubetas) > self.CARGA_MAX:
            self._redimensionar(2 * len(self._cubetas))
        return True

    def buscar(self, clave, por_defecto=None):
        for k, v in self._cubetas[self._indice(clave)]:
            if k == clave:
                return v
        return por_defecto

    def borrar(self, clave):
        """Borra la clave. Lanza KeyError si no existe."""
        cubeta = self._cubetas[self._indice(clave)]
        for i in range(len(cubeta)):
            if cubeta[i][0] == clave:
                cubeta[i] = cubeta[-1]      # O(1): mueve el último al hueco
                cubeta.pop()
                self._n -= 1
                return
        raise KeyError(clave)

    def contiene(self, clave):
        for k, _ in self._cubetas[self._indice(clave)]:
            if k == clave:
                return True
        return False

    def _redimensionar(self, m):
        nuevas = [[] for _ in range(m)]
        for cubeta in self._cubetas:
            for par in cubeta:
                nuevas[self._indice(par[0], m)].append(par)
        self._cubetas = nuevas

    # ---------------------------------------------------------------- recorrido y métricas

    def claves(self):
        for cubeta in self._cubetas:
            for k, _ in cubeta:
                yield k

    def pares(self):
        for cubeta in self._cubetas:
            for k, v in cubeta:
                yield k, v

    @property
    def capacidad(self):
        return len(self._cubetas)

    def factor_carga(self):
        return self._n / len(self._cubetas)

    def cadena_mas_larga(self):
        return max(len(c) for c in self._cubetas)

    # ---------------------------------------------------------------- azúcar

    def __len__(self):
        return self._n

    def __contains__(self, clave):
        return self.contiene(clave)

    def __getitem__(self, clave):
        for k, v in self._cubetas[self._indice(clave)]:
            if k == clave:
                return v
        raise KeyError(clave)

    def __setitem__(self, clave, valor):
        self.insertar(clave, valor)

    def __delitem__(self, clave):
        self.borrar(clave)

    def __iter__(self):
        return self.claves()
