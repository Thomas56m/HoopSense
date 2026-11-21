# Evaluación del modelo

Tiros reales: 139 (entrenamiento 65, prueba 74). Umbral 0.5.

| Modelo | n | Exactitud (IC 95 %) | F1 macro | F1 anotado | AUC | VP | FP | FN | VN |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| MLP int8 (firmware) | 74 | 0.473 (0.36–0.59) | 0.471 | 0.435 | 0.505 | 15 | 14 | 25 | 20 |
| MLP float32 | 74 | 0.473 (0.36–0.59) | 0.465 | 0.400 | 0.543 | 13 | 12 | 27 | 22 |
| Regresión logística | 74 | 0.486 (0.38–0.60) | 0.368 | 0.095 | 0.668 | 2 | 0 | 38 | 34 |
| Clase mayoritaria (fallado) | 74 | 0.459 (0.35–0.57) | 0.315 | 0.000 | 0.500 | 0 | 0 | 40 | 34 |

Acuerdo int8 vs float32: 91.9 %

## Ventana después de la salida

| Cuadros tras la salida | ms | n | Exactitud int8 desplegado | F1 macro int8 | Exactitud logística reentrenada | F1 macro logística |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 33 | 74 | 0.554 | 0.426 | 0.473 | 0.405 |
| 2 | 67 | 74 | 0.581 | 0.492 | 0.473 | 0.361 |
| 3 | 100 | 74 | 0.541 | 0.537 | 0.486 | 0.414 |
| 4 | 133 | 74 | 0.446 | 0.387 | 0.486 | 0.385 |
| 5 | 167 | 74 | 0.473 | 0.471 | 0.486 | 0.368 |
