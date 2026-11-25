# Carga de CPU del ATmega328P con el firmware de la demo

Medido el 2026-11-25 con `firmware/carga/carga.ino` (el núcleo, los pesos, la LCD y la línea R de `hoopsense.ino`, más un cronómetro) y `pc/medir_carga.py`. Ciclos con el Timer1 a 16 MHz; salida por serial y LCD con `micros()` (resolución de 4 µs). La carga media depende de cuántos tiros haya por segundo: aquí es la de estos videos.

| Medida | Valor |
|---|---|
| Archivos de S03 reproducidos a 30 cuadros/s | 20 |
| Cuadros enviados / procesados por la placa | 3722 / 3722 |
| Tiros cerrados | 25 |
| Archivos con respuestas idénticas a la referencia | 20 de 20 |
| Cuadro sin tiro, ciclos | 3516 ± 438 (máx. 5563) |
| Cuadro sin tiro, µs | 219.7 ± 27.4 (máx. 347.7) |
| Cuadro con tiro, núcleo (paquete, características e inferencia), µs | 531.6 ± 29.8 (máx. 579.1) |
| Cuadro con tiro, línea R por serial y LCD, µs | 11523.7 ± 42.9 (máx. 11660.0) |
| Cuadro con tiro, total, µs | 12055.3 ± 43.7 (máx. 12134.6) |
| Peor cuadro, % de los 33.333 µs | 36.40 % |
| Carga media de CPU, todo incluido | 0.898 % |
| Carga media sin la línea R ni la LCD | 0.665 % |
| Capacidad con solo cuadros sin tiro (1 / media) | 4551 cuadros/s |
| Capacidad si todos los cuadros cerraran un tiro (1 / peor) | 82 cuadros/s |

| Archivo | Cuadros enviados | Procesados | Tiros | Idénticos |
|---|---:|---:|---:|---|
| dataset/packets/S03_tiro01.bin | 193 | 193 | 1 | sí |
| dataset/packets/S03_tiro02.bin | 169 | 169 | 1 | sí |
| dataset/packets/S03_tiro03.bin | 207 | 207 | 1 | sí |
| dataset/packets/S03_tiro04.bin | 223 | 223 | 1 | sí |
| dataset/packets/S03_tiro05.bin | 200 | 200 | 1 | sí |
| dataset/packets/S03_tiro06.bin | 168 | 168 | 1 | sí |
| dataset/packets/S03_tiro07.bin | 167 | 167 | 1 | sí |
| dataset/packets/S03_tiro08.bin | 259 | 259 | 1 | sí |
| dataset/packets/S03_tiro09.bin | 250 | 250 | 3 | sí |
| dataset/packets/S03_tiro10.bin | 140 | 140 | 1 | sí |
| dataset/packets/S03_tiro11.bin | 166 | 166 | 1 | sí |
| dataset/packets/S03_tiro12.bin | 124 | 124 | 1 | sí |
| dataset/packets/S03_tiro13.bin | 157 | 157 | 1 | sí |
| dataset/packets/S03_tiro14.bin | 162 | 162 | 1 | sí |
| dataset/packets/S03_tiro15.bin | 176 | 176 | 1 | sí |
| dataset/packets/S03_tiro16.bin | 184 | 184 | 1 | sí |
| dataset/packets/S03_tiro17.bin | 239 | 239 | 2 | sí |
| dataset/packets/S03_tiro18.bin | 211 | 211 | 2 | sí |
| dataset/packets/S03_tiro19.bin | 169 | 169 | 1 | sí |
| dataset/packets/S03_tiro20.bin | 158 | 158 | 2 | sí |
