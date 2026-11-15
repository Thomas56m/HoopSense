# Evaluación del modelo

Tiros reales: 10 (entrenamiento 7, prueba 3). Umbral 0.5.

| Modelo | n | Exactitud (IC 95 %) | F1 macro | F1 anotado | AUC | VP | FP | FN | VN |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| MLP int8 (firmware) | 3 | 1.000 (0.44–1.00) | 1.000 | 1.000 | 1.000 | 2 | 0 | 0 | 1 |
| MLP float32 | 3 | 1.000 (0.44–1.00) | 1.000 | 1.000 | 1.000 | 2 | 0 | 0 | 1 |
| Regresión logística | 3 | 1.000 (0.44–1.00) | 1.000 | 1.000 | 1.000 | 2 | 0 | 0 | 1 |
| Clase mayoritaria (anotado) | 3 | 0.667 (0.21–0.94) | 0.400 | 0.800 | 0.500 | 2 | 1 | 0 | 0 |

Acuerdo int8 vs float32: 100.0 %

## Ventana después de la salida

| Cuadros tras la salida | ms | n | Exactitud int8 desplegado | F1 macro int8 | Exactitud logística reentrenada | F1 macro logística |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 33 | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2 | 67 | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3 | 100 | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| 4 | 133 | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| 5 | 167 | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
