"""Montículo mínimo de capacidad fija K (por defecto 3), hecho a mano (sin heapq).

Sirve para quedarse con los K elementos de MAYOR prioridad de un flujo:
la raíz es el menor de los guardados; si llega uno mayor, reemplaza a la raíz.
Insertar cuesta O(log K) y la memoria es O(K).

Empates: gana el que llegó primero (es estable). Internamente cada elemento
se ordena por (prioridad, -orden_de_llegada).
"""


class MonticuloK:
    def __init__(self, k=3):
        if k < 1:
            raise ValueError("k debe ser al menos 1")
        self.k = k
        self._a = []          # lista de [prioridad, -orden, item]
        self._orden = 0

    @staticmethod
    def _menor(x, y):
        return (x[0], x[1]) < (y[0], y[1])

    def _subir(self, i):
        a = self._a
        while i > 0:
            p = (i - 1) // 2
            if self._menor(a[i], a[p]):
                a[i], a[p] = a[p], a[i]
                i = p
            else:
                break

    def _bajar(self, i):
        a, n = self._a, len(self._a)
        while True:
            l, r, m = 2 * i + 1, 2 * i + 2, i
            if l < n and self._menor(a[l], a[m]):
                m = l
            if r < n and self._menor(a[r], a[m]):
                m = r
            if m == i:
                return
            a[i], a[m] = a[m], a[i]
            i = m

    def insertar(self, prioridad, item):
        """Ofrece un elemento. Devuelve True si quedó dentro del top K."""
        nodo = [prioridad, -self._orden, item]
        self._orden += 1
        if len(self._a) < self.k:
            self._a.append(nodo)
            self._subir(len(self._a) - 1)
            return True
        if self._menor(self._a[0], nodo):
            self._a[0] = nodo
            self._bajar(0)
            return True
        return False

    def minimo(self):
        """El menor de los guardados (la raíz), como (prioridad, item)."""
        if not self._a:
            raise IndexError("montículo vacío")
        return self._a[0][0], self._a[0][2]

    def extraer_minimo(self):
        if not self._a:
            raise IndexError("montículo vacío")
        raiz = self._a[0]
        ultimo = self._a.pop()
        if self._a:
            self._a[0] = ultimo
            self._bajar(0)
        return raiz[0], raiz[2]

    def top(self):
        """Los guardados de mayor a menor prioridad, como [(prioridad, item), ...].
        Vacía una copia con extraer_minimo, sin tocar el montículo original."""
        copia = MonticuloK(self.k)
        copia._a = [list(n) for n in self._a]
        salida = []
        while copia._a:
            salida.append(copia.extraer_minimo())
        salida.reverse()
        return salida

    def es_monticulo(self):
        """Comprueba la propiedad de montículo (para las pruebas)."""
        a = self._a
        for i in range(1, len(a)):
            if self._menor(a[i], a[(i - 1) // 2]):
                return False
        return True

    def __len__(self):
        return len(self._a)


# Nombre usado en el resto del tablero y en el informe.
MonticuloMinTopK = MonticuloK
