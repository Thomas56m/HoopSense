# Latencia en el Arduino

Origen: resp01, resp02, resp03, resp04, resp05, resp06, resp07, resp08, resp10, resp_serie01

| Serie | n | Media (µs) | Desv. (µs) | p50 | p95 | p99 | Mín | Máx | Máx (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| resp01 | 1 | 528.0 | 0.0 | 528.0 | 528.0 | 528.0 | 528 | 528 | 0.528 |
| resp02 | 1 | 520.0 | 0.0 | 520.0 | 520.0 | 520.0 | 520 | 520 | 0.520 |
| resp03 | 1 | 552.0 | 0.0 | 552.0 | 552.0 | 552.0 | 552 | 552 | 0.552 |
| resp04 | 1 | 520.0 | 0.0 | 520.0 | 520.0 | 520.0 | 520 | 520 | 0.520 |
| resp05 | 1 | 528.0 | 0.0 | 528.0 | 528.0 | 528.0 | 528 | 528 | 0.528 |
| resp06 | 1 | 548.0 | 0.0 | 548.0 | 548.0 | 548.0 | 548 | 548 | 0.548 |
| resp07 | 1 | 552.0 | 0.0 | 552.0 | 552.0 | 552.0 | 552 | 552 | 0.552 |
| resp08 | 1 | 536.0 | 0.0 | 536.0 | 536.0 | 536.0 | 536 | 536 | 0.536 |
| resp10 | 1 | 528.0 | 0.0 | 528.0 | 528.0 | 528.0 | 528 | 528 | 0.528 |
| resp_serie01 | 10 | 548.8 | 16.5 | 548.0 | 571.4 | 581.5 | 516 | 584 | 0.584 |
| **Global** | 19 | 542.1 | 16.2 | 548.0 | 558.8 | 579.0 | 516 | 584 | 0.584 |

Presupuesto de tiempo real: un cuadro a 30 fps = 33 333 µs.
Peor caso medido: 584 µs = 1.75 % del cuadro; margen frente al p99: 32 754 µs; tiros sobre el presupuesto: 0 de 19.

Tiempo medido por el Arduino con micros() (resolución 4 µs) alrededor de hs_feed_byte() en el cuadro que cierra cada tiro: máquina de estados, 8 características e inferencia int8. No incluye la visión en el computador ni la transmisión serial.
