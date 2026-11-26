# HoopSense

HoopSense estima si un tiro de baloncesto va a entrar poco después de que el balón sale de la mano y señala qué parte de la mecánica se alejó más de los tiros anotados del mismo jugador.

El computador hace la percepción: MediaPipe para el esqueleto y YOLOv8 para el balón. Un Arduino Uno (ATmega328P, 16 MHz, 2 KB de SRAM) recibe 8 bytes por cuadro, detecta la salida del balón, calcula 8 características con aritmética entera y corre una red MLP 8-8-1 en int8 guardada en la Flash. La respuesta sale por serial y la recoge un tablero web que compara cada tiro con la referencia del jugador (puntajes z, top 3 de desviaciones, top 5 de tiros) y con los promedios de la NBA.

Proyecto integrador, Universidad Santo Tomás, Tunja. Mac: Thomas (visión, dataset, entrenamiento). Windows: Angel (placa, firmware, demo en vivo). El Arduino nunca se conecta al Mac.

## Estado al 25 de noviembre de 2026

Todo lo de esta tabla está medido y versionado. Las cifras son las mismas del paper (`docs/paper_hoopsense.tex`).

| Qué | Resultado | De dónde sale |
|---|---|---|
| Flash del firmware de inferencia | 6.884 / 32.256 B (21,3 %) | `arduino-cli compile --fqbn arduino:avr:uno` + `avr-size` |
| SRAM estática | 699 / 2.048 B (34,1 %), quedan 1.349 B para la pila | igual |
| Modelo | MLP 8-8-1, 81 parámetros, int8 en PROGMEM (368 B con la tabla sigmoide); `.tflite` int8 de 1.952 B como control | `training/train_model.py` |
| Latencia en la placa | n = 152 (S02 y S03, pesos finales, commit `30757cb`) | `dataset/logs/latencia_inferencia.md` |
| | media 546,6 µs, DE 27,5 µs, mediana 548,0 µs | |
| | p95 592,0 µs, p99 607,9 µs, mín 472 µs, máx 628 µs | |
| | 0 de 152 tiros sobre el presupuesto; el peor caso es el 1,88 % de un cuadro a 30 fps (33.333 µs) | |
| | 8.746 ciclos en promedio y 10.048 como máximo (latencia × 16 MHz) | |
| Carga de CPU (firmware de la demo, 20 archivos de S03 a 30 cuadros/s) | 3.722 / 3.722 cuadros procesados, 25/25 respuestas idénticas | `dataset/logs/carga_cpu.md` |
| | cuadro sin tiro 219,7 ± 27,4 µs; cuadro del tiro 12.055 µs (decisión 531,6 µs + serial y LCD 11.524 µs), 36,4 % del cuadro como máximo | |
| | carga media 0,90 % (0,67 % sin la línea R ni la LCD); el MLP solo (`hs_infer()`) tarda 268 µs | |
| Energía (pila de 9 V por VIN, multímetro en serie, sin USB ni LCD) | 8,7 V; 39,5 mA en reposo y 44,0 mA en inferencia; 343,6 / 382,8 mW | `dataset/logs/energia_banco.md` |
| | 209,2 µJ por decisión de tiro (t = 546,6 µs), 21,4 µJ netos sobre el reposo | |
| Placa contra la referencia en Python | 152/152 respuestas idénticas (probabilidad y 8 características) en 135 archivos de S02 y S03 | `pc/compare_run.py` |
| Dataset v2 | 141 clips, 157 detecciones, 139 tiros con etiqueta 0/1 en S01–S03 (66 anotados, 73 fallados) | `dataset/features/*_tiros.csv` |
| Partición | 65 de entrenamiento (S01 y S02) y 74 de prueba (S03, tirador no visto); validación cruzada de 5 grupos × 5 sobre los 65 | `training/train_model.py`, `training/validacion_cruzada.py` |
| Validación (MLP, 25 grupos) | exactitud 0,396 ± 0,128, AUC 0,342 ± 0,144; clase mayoritaria 0,600 | `training/validacion_cruzada.md` |
| Acuerdo entre anotadores | kappa S03 = 0,9151 (Po 94,6 %, n = 92), S02 = 0,6571 (n = 60), S01 = 1,0000 (n = 5), global = 0,8411 (Po 90,4 %, n = 157) | `pc/kappa_resumen.py` |
| Modelo en la prueba (S03) | int8 del firmware: exactitud 0,473 (IC 95 % 0,36–0,59), F1 macro 0,471, AUC 0,505; acuerdo con float32 91,9 % | `training/evaluacion.md` |
| | TFLite int8: exactitud 0,514 (0,40–0,62), F1 macro 0,510, AUC 0,520; acuerdo con el firmware 90,5 % | `training/evaluacion_tflite.md` |
| | Regresión logística: AUC 0,668. Ventana de salida: el int8 llega a 0,581 con 2 cuadros (67 ms) | `training/evaluacion.md` |
| Análisis sin reentrenar | con etiquetas de consenso el int8 da AUC 0,538 (n = 71); `vel_y` sola da AUC 0,66–0,70 dentro de cada tirador y 0,59 juntándolos | `training/analisis_generalizacion.md` |
| Pruebas | 207 pasan; `selftest.py` OK en sus 4 escenarios de 300 tiros | `python -m pytest -q` |

El dataset v1 era `S01_serie01` en escala 1/128; quedó en `dataset/excluidos/` junto con cuatro clips de S01 que eran copias de otro. La v2 usa 1/64 de la estatura en todos los clips.

La placa es un **Arduino Uno**. Todas las mediciones (memoria, latencia, carga, energía y las 152 respuestas idénticas) se hicieron en ella.

La columna `prob` de los `*_tiros.csv`, que es la que muestra el tablero, se recalculó con el modelo desplegado (`python pc/actualizar_prob.py --comprobar`): coincide con la placa en los 152 tiros de S02 y S03.

Las métricas del modelo usan las etiquetas del primer anotador. El consenso (`dataset/raw/<serie>.csv`) cambió 15 etiquetas y todavía no se pasó a los `_tiros.csv`. No se reentrena para no invalidar lo que ya se midió en la placa; el paper lo dice en la sección de limitaciones.

## Lo que falta

1. **Video de respaldo** de 5 minutos como máximo, en MP4: videos de S03 pasando por la visión, la placa y el tablero (`vision_stream.py --port COMx --video dataset\raw\S03_tiro01.mp4 --tirador DEMO --yolo-modelo pc\models\yolov8s.pt` y `app.py`). La ventana de `vision_stream.py` difumina la cara (`--ver-cara` lo desactiva); los CSV, el `.bin` y el log de la demo no se versionan.
2. El repositorio queda privado; el paper dice que el código y los datos están disponibles a solicitud.

## Carpetas

```
firmware/
  hoopsense/        sketch principal y núcleo en C (buffer circular de 40 cuadros, deque del mínimo,
                    8 características, MLP int8). model_weights.h y hs_atan_lut.h se generan, no se editan
  energia/          sketch aparte para medir corriente y potencia (mismo núcleo y pesos); alterna 5 s de reposo y 5 s de inferencia
  carga/            firmware de la demo con un cronómetro (Timer1 y micros()) para medir la carga de CPU
  host/             el mismo núcleo compilado para el PC: host_main.c (selftest) y host_serial.c (Arduino virtual)
  medir_memoria.py  Flash y SRAM sin placa (arduino-cli + avr-size + avr-nm) y desglose por partes
pc/                 visión, serial y mediciones
  vision_extract.py   video -> paquetes .bin, CSV por cuadro y por tiro, video de control
  vision_stream.py    puente en vivo: cámara -> paquetes por serial -> respuestas del Arduino
  arduino_virtual.py  Arduino de mentira sobre un puerto serial virtual (macOS/Linux)
  etiquetar.py        etiquetado a ciegas sobre el video de control
  kappa.py            kappa de Cohen entre dos anotadores y CSV de etiquetas consensuado
  kappa_resumen.py    kappa por serie y global (Tabla X)
  send_file.py        reproduce un .bin en la placa y guarda las respuestas
  compare_run.py      compara las respuestas de la placa con hoopsense_ref.py
  actualizar_prob.py  rehace la columna prob de los *_tiros.csv con el modelo desplegado (la usa el tablero)
  analizar_latencia.py, medir_energia.py   latencia y energía
  medir_carga.py      reproduce .bin a 30 cuadros/s con firmware/carga y calcula la carga de CPU
  hoopsense_ref.py    el núcleo reescrito en Python, la referencia de todo
  test_camara.py      script manual de cámara (no es prueba unitaria; pytest lo ignora)
training/
  train_model.py      entrena en Keras, valida con TFLite y exporta al firmware
  evaluar.py          exactitud, F1, AUC, matriz de confusión, líneas base y ventana post-salida
  evaluar_tflite.py   métricas del .tflite exportado sobre la misma prueba, sin reentrenar
  validacion_cruzada.py       validación cruzada del MLP sobre S01+S02 (necesita TensorFlow) y diagnóstico con logística
  analisis_generalizacion.py  análisis sin reentrenar: etiquetas de consenso, otro tirador de prueba, modelo personal, AUC por característica
dashboard/
  tabla_hash.py, monticulo3.py   estructuras hechas a mano (sin dict ni heapq)
  tiros.py                       carga los CSV, top 3 de |z| y top 5 de tiros (montículo)
  scraper.py                     promedios de la NBA, caché de 24 h y JSON versionado
  app.py                         tablero web en http://127.0.0.1:8080
dataset/
  raw/        videos (no van a git), CSV de etiquetas por anotador y consensuados
  features/   *_cuadros.csv y *_tiros.csv
  packets/    .bin de 8 bytes por cuadro
  logs/       respuestas de la placa, latencia, carga de CPU y energía
docs/
  paper_hoopsense.tex / .pdf, figuras/ (generar_figuras.py hace fig1 a fig4)
  es/         la misma versión en español: paper_hoopsense_es.tex / .pdf y figuras/ (generar_figuras_es.py)
```

## Protocolo serial (115200 baudios)

**PC a Arduino: un paquete de 8 bytes por cuadro, a 30 cuadros por segundo.**

| Byte | Contenido | Unidad |
|---|---|---|
| 0 | `0xFF` (cabecera) | |
| 1 | ángulo del codo del brazo de tiro | grados |
| 2 | ángulo de la rodilla | grados |
| 3 | inclinación del tronco | 128 + grados |
| 4 | altura de la muñeca sobre el piso | 1/64 de la estatura (hasta 3,97 estaturas) |
| 5 | posición horizontal del balón | 128 + 1/64 de la estatura (±1,97 estaturas) |
| 6 | altura del balón sobre el piso | 1/64 de la estatura |
| 7 | XOR de los bytes 1 a 6 | |

Ningún dato pasa de 254, porque 255 es la cabecera. Un paquete con el XOR malo se descarta. La salida del balón se detecta cuando la distancia balón-muñeca pasa de 10 unidades (`HS_SEP_THR`, 10/64 = 0,156 estaturas, la misma distancia que los 20/128 de la escala vieja). Cinco cuadros después (`HS_POST`, 167 ms) el Arduino calcula las características y corre la red.

**Arduino a PC, una línea por tiro:** `R,prob,f0,f1,f2,f3,f4,f5,f6,f7,us`. `prob` va de 0 a 100 y `us` es lo que tardó `hs_feed_byte()` en el cuadro que cierra el tiro, medido con `micros()` (de 4 en 4 µs). No incluye la visión ni el serial.

**Sketch de energía, una línea cada 150 ms:** `P,modo,mV,mA,mW,us`, con `modo` en `REPOSO` o `INFER`.

## Cableado

Con el Uno desconectado del USB.

**LCD 16x2 directa, modo de 4 bits.** En el sketch: `LiquidCrystal lcd(12, 11, 5, 4, 3, 2)`.

| Pin LCD | Va a |
|---|---|
| 1 VSS | GND |
| 2 VDD | 5V |
| 3 VO | cursor de un potenciómetro de 10 kΩ entre 5V y GND (o 1 kΩ a GND) |
| 4 RS | D12 |
| 5 RW | GND |
| 6 E | D11 |
| 7 a 10 (D0 a D3) | sin conectar |
| 11 D4 | D5 |
| 12 D5 | D4 |
| 13 D6 | D3 |
| 14 D7 | D2 |
| 15 A | 5V a través de 220 Ω |
| 16 K | GND |

Si enciende pero no muestra texto, lo primero es el contraste. Si muestra una fila de cuadros negros, la LCD no se inicializó: revisar RS, E y el orden de D4 a D7, que van al revés de los pines del Uno.

**Energía (así se midió).** Pila de 9 V al pin VIN del Uno, con el multímetro en serie en el positivo (punta roja en mA, escala de 200 mA DC; punta negra a VIN) y el negativo de la pila a GND. USB y LCD desconectados. El voltaje se mide después entre VIN y GND con el multímetro en modo voltaje y un cable en lugar del amperímetro. El sketch también admite un INA219 (I2C 0x40: SDA a A4, SCL a A5, VIN+ a la fuente y VIN− al VIN del Uno), pero las cifras del paper salieron del multímetro.

## Instalación

**Mac, visión:**

```bash
python3.12 -m venv ~/hoopsense-env && source ~/hoopsense-env/bin/activate
pip install mediapipe ultralytics opencv-python pyserial matplotlib "numpy<2" pytest
```

**Mac, entrenamiento (otro entorno, TensorFlow choca con MediaPipe):**

```bash
python3.12 -m venv ~/hoopsense-train && source ~/hoopsense-train/bin/activate
pip install tensorflow numpy
```

**Windows, placa y demo:** `py -m pip install pyserial mediapipe ultralytics opencv-python`. En el Arduino IDE 2.x, placa "Arduino Uno".

## Reproducir las tablas del paper

Todo se corre desde la raíz del repositorio.

**Pruebas (207) y núcleo C contra Python:**

```bash
python -m pytest -q
python pc/selftest.py          # 4 escenarios de 300 tiros; necesita gcc
```

**Memoria (Tabla V y Fig. 3):**

```bash
python3 firmware/medir_memoria.py                # deja firmware/memoria_hito5.md (FQBN arduino:avr:uno por defecto)
arduino-cli compile --fqbn arduino:avr:uno firmware/hoopsense   # cifras totales
```

**Latencia (Tabla VI y Fig. 4).** En Windows, con la placa, se reproduce cada `.bin` de S02 y S03:

```powershell
Get-ChildItem dataset\packets\S0[23]_*.bin | ForEach-Object {
  python pc\send_file.py $_.FullName --port COM3 --out ("dataset\logs\resp_" + $_.BaseName + ".csv") }
python pc\analizar_latencia.py dataset\logs\resp_S02_*.csv dataset\logs\resp_S03_*.csv
```

Deja `dataset/logs/latencia_inferencia.md`, `.json` y `.png`. La figura en inglés del paper sale de `python docs/figuras/generar_figuras.py` (función `fig4`). La medición anterior con n = 163 se descartó porque mezclaba respuestas de un firmware viejo.

**Carga de CPU (Tabla VII).** En Windows, con `firmware/carga/carga.ino` cargado:

```powershell
python pc\medir_carga.py --port COM3        # 20 archivos de S03, unos 3 minutos
```

Deja `dataset/logs/carga_cpu.md`, `.json` y `_crudo.txt`. Sin placa, `python pc/medir_carga.py --desde dataset/logs/carga_cpu_crudo.txt` rehace las cuentas desde las líneas crudas. Después hay que volver a cargar `hoopsense.ino`.

**Energía (Tabla VIII).** Con `firmware/energia/energia.ino` y el montaje de la sección Cableado: corriente en reposo y en inferencia, voltaje en VIN y las líneas `P,INFER` del Monitor Serie. Las cuentas están en `dataset/logs/energia_banco.md`.

**Placa contra Python (Tabla IX):**

```bash
for r in dataset/logs/resp_S0[23]_*.csv; do b=$(basename "$r" .csv); \
  python pc/compare_run.py "dataset/packets/${b#resp_}.bin" "$r"; done | grep -c IDÉNTICOS
```

Debe dar 135 (los 135 archivos, con 152 tiros en total).

**Acuerdo entre anotadores (Tabla X):**

```bash
python pc/kappa_resumen.py
```

**Evaluación del modelo (Tablas XI y XII) y validación:**

```bash
python training/evaluar.py --csv "dataset/features/*_tiros.csv"   # int8 del firmware, float32, logística, ventana 1-5 cuadros
python training/evaluar_tflite.py       # fila TFLite int8 (TensorFlow o pip install ai-edge-litert)
python training/validacion_cruzada.py   # validación cruzada del MLP (entorno con TensorFlow)
python training/analisis_generalizacion.py   # análisis sin reentrenar (sin TensorFlow)
```

El `--csv` hace falta fuera del Mac de Thomas, porque `training/modelo_float.json` guardó la ruta absoluta de los CSV. Con él, `evaluacion.md` sale idéntica a la versionada. Ninguno de los dos reentrena ni toca `model_weights.h`, `pc/model.json` ni el `.tflite`. `train_model.py --no-exportar` sí reentrena; desde esta versión escribe su `.tflite` de prueba en una carpeta temporal y no pisa el exportado.

**Promedios de la NBA (Tabla XIII):** `dataset/contexto_scraping.json`, versión 3 (18 de noviembre de 2026).

## Flujo completo

1. **Grabar.** Teléfono en trípode a 5 m del tirador, a 1,5 m de altura, perpendicular a la línea de tiro, exposición y enfoque bloqueados, H.264, aro a la derecha del encuadre. Si el clip arranca con el tirador quieto, los 2 primeros segundos sirven para calibrar; si no, `vision_extract.py` puede reutilizar la calibración de otro clip de la misma sesión.
2. **Extraer.** `python pc/vision_extract.py dataset/raw/S03_tiro01.mp4 --lado derecho --aro derecha`. Escribe el `.bin`, los CSV por cuadro y por tiro, y el video de control.
3. **Etiquetar a ciegas.** `python pc/etiquetar.py <video de control> <csv> --anotador thomas` (y luego `angel`), después `python pc/kappa.py <csv thomas> <csv angel>`. Teclas: `1` entró, `0` falló, `x` no era tiro.

   **Regla de consenso para clips cortados.** Si el clip se corta justo después de que el balón golpea el aro o el tablero, pero su trayectoria descendente dentro del cilindro del aro hace inequívoco que el tiro entra, se etiqueta como ANOTADO (`1`); solo se descarta (`x`) si el corte ocurre antes de que el balón alcance el plano del aro o si el desenlace queda genuinamente ambiguo.
4. **Entrenar y evaluar.** `python training/train_model.py` (exporta al firmware), luego `python pc/selftest.py` y `python training/evaluar.py`. Después de exportar hay que volver a cargar el sketch y repetir la réplica en la placa.
5. **Probar en la placa (Windows).** `python pc\send_file.py <bin> --port COM3 --out <csv>` y `python pc\compare_run.py <bin> <csv>`, que debe decir IDÉNTICOS.
6. **Demo.** `python pc\vision_stream.py --port COM3 --camara 0 --tirador S03` y `python dashboard\app.py`; abrir `http://127.0.0.1:8080/?auto=3`. Sin cámara, se reproduce un `.bin` de S03 con `send_file.py`. No usar `send_fake_shots.py` en la demo: con el modelo final esos tiros simulados salen en 0 %.
7. **Tablero.** `python dashboard/scraper.py --actualizar` descarga y versiona los promedios (respeta `robots.txt`, espera 3 s, caché de 24 h). La tabla hash indexa tiros y referencias; el montículo guarda el top 3 de |z| por tiro y el top 5 de tiros de la sesión (0,6 × probabilidad + 0,4 × estabilidad angular).
