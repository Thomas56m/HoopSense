# Análisis complementarios del modelo

## A. Modelo desplegado, prueba S03 con etiquetas de consenso

Cambios del consenso en la prueba: {'anotado_a_fallado': 0, 'fallado_a_anotado': 2, 'a_falsa_deteccion': 3, 'de_falsa_deteccion': 0}. Los modelos son los mismos de `evaluacion.md`; solo cambian las etiquetas de la prueba.

| Modelo | n | Exactitud (IC 95 %) | F1 macro | AUC |
|---|---:|---|---:|---:|
| MLP int8 (firmware), etiquetas del primer anotador | 74 | 0.473 (0.36–0.59) | 0.471 | 0.505 |
| MLP float32, etiquetas del primer anotador | 74 | 0.473 (0.36–0.59) | 0.465 | 0.543 |
| Regresión logística, etiquetas del primer anotador | 74 | 0.486 (0.38–0.60) | 0.368 | 0.668 |
| TFLite int8, etiquetas del primer anotador | 74 | 0.514 (0.40–0.62) | 0.510 | 0.520 |
| MLP int8 (firmware), etiquetas del consenso | 71 | 0.479 (0.37–0.59) | 0.478 | 0.538 |
| MLP float32, etiquetas del consenso | 71 | 0.465 (0.35–0.58) | 0.462 | 0.548 |
| Regresión logística, etiquetas del consenso | 71 | 0.437 (0.33–0.55) | 0.341 | 0.656 |
| TFLite int8, etiquetas del consenso | 71 | 0.521 (0.41–0.63) | 0.520 | 0.566 |

## B. Tirador no visto, regresión logística con etiquetas de consenso

| Entrenamiento → prueba | n | Exactitud (IC 95 %) | F1 macro | AUC |
|---|---:|---|---:|---:|
| S01 + S02 → S03 | 71 | 0.465 (0.35–0.58) | 0.432 | 0.597 |
| S01 + S03 → S02 | 60 | 0.383 (0.27–0.51) | 0.277 | 0.607 |

## C. Modelo personal: validación cruzada de 5 grupos dentro de cada tirador

Regresión logística, etiquetas de consenso, 50 repeticiones con semillas 0–49. Prueba de permutación: 500 barajadas de las etiquetas dentro del tirador, una validación cruzada cada una (prueba conservadora). p = (1 + nº de AUC permutados ≥ AUC observado) / (1 + permutaciones).

| Tirador | n (anotados) | AUC media ± DE | Exactitud media ± DE | F1 macro media ± DE | Clase mayoritaria | p (permutación) |
|---|---:|---|---|---|---:|---:|
| S02 | 60 (25) | 0.562 ± 0.037 | 0.556 ± 0.041 | 0.549 ± 0.041 | 0.583 | 0.279 |
| S03 | 71 (42) | 0.512 ± 0.055 | 0.526 ± 0.048 | 0.511 ± 0.048 | 0.592 | 0.449 |

## D. AUC de cada característica sola (anotado contra fallado, etiquetas de consenso)

AUC > 0,5: valores más altos en los anotados; < 0,5: más altos en los fallados. Descriptivo.

| Característica | S02 | S03 | Todos |
|---|---:|---:|---:|
| codo_carga | 0.494 | 0.441 | 0.494 |
| codo_salida | 0.559 | 0.401 | 0.438 |
| rodilla_min | 0.338 | 0.476 | 0.402 |
| tronco | 0.392 | 0.482 | 0.424 |
| muneca | 0.514 | 0.509 | 0.540 |
| angulo_salida | 0.634 | 0.612 | 0.545 |
| vel_x | 0.449 | 0.498 | 0.509 |
| vel_y | 0.661 | 0.699 | 0.586 |
