# TFLite int8 sobre la prueba

Prueba: 74 tiros. Umbral 0.5. Intérprete: ai-edge-litert 2.4.0. Archivo: 1952 bytes.

| Modelo | n | Exactitud (IC 95 %) | F1 macro | F1 anotado | AUC | VP | FP | FN | VN |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| TFLite int8 (.tflite) | 74 | 0.514 (0.40–0.62) | 0.510 | 0.471 | 0.520 | 16 | 12 | 24 | 22 |
| MLP int8 (firmware) | 74 | 0.473 (0.36–0.59) | 0.471 | 0.435 | 0.505 | 15 | 14 | 25 | 20 |
| MLP float32 | 74 | 0.473 (0.36–0.59) | 0.465 | 0.400 | 0.543 | 13 | 12 | 27 | 22 |

Acuerdo de clase TFLite vs firmware: 90.5 %
Acuerdo de clase TFLite vs float32: 90.5 %
