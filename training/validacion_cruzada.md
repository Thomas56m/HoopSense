# Validación cruzada del MLP sobre los tiradores de entrenamiento

5 pliegues estratificados × 5 repeticiones sobre los 65 tiros de entrenamiento (26 anotados). Misma configuración de `train_model.py` (H=8, 400 épocas, lr 0.01, L2 0.001, pesos por clase); no se ajustó nada con estos números. El tirador S03 no entra. Media ± desviación estándar entre pliegues.

| Modelo | Exactitud | F1 macro | AUC |
|---|---|---|---|
| float32 | 0.396 ± 0.128 | 0.363 ± 0.130 | 0.342 ± 0.144 |
| int8_firmware | 0.420 ± 0.118 | 0.395 ± 0.121 | 0.359 ± 0.141 |

Clase mayoritaria en estos tiros: 0.600. Acuerdo float32 vs firmware: 0.932 ± 0.087. Pliegues en que falló la cuantización del firmware: 0.

## Diagnóstico con regresión logística (mismos pliegues, sin TensorFlow)

| Etiquetas | Tiradores | n | Anotados | AUC |
|---|---|---:|---:|---|
| primer anotador (las del modelo desplegado) | S01+S02 | 65 | 26 | 0.376 ± 0.166 |
| primer anotador (las del modelo desplegado) | solo S02 | 60 | 25 | 0.448 ± 0.120 |
| consenso | S01+S02 | 65 | 26 | 0.447 ± 0.139 |
| consenso | solo S02 | 60 | 25 | 0.597 ± 0.174 |

Prueba de permutación (200 veces con las etiquetas del primer anotador barajadas, S01+S02): el mismo procedimiento da un AUC medio de 0.499, con el 95 % entre 0.310 y 0.671. El valor real es 0.376 (p unilateral de quedar tan bajo o más = 0.134).
