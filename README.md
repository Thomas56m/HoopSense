# HoopSense

HoopSense predice si un tiro de baloncesto va a entrar poco después de que el balón sale de la mano, antes de que llegue al aro, y señala qué parte de la mecánica se alejó más de la referencia del jugador.

El computador hace la percepción: MediaPipe para el esqueleto y YOLOv8 para el balón. El Arduino Nano (ATmega328P) recibe 8 bytes por cuadro, detecta la salida del balón, calcula 8 características y corre una red MLP 8-8-1 en int8 guardada en la Flash. La probabilidad sale por serial y en una LCD 16x2. Un tablero web compara cada tiro con la referencia del jugador (puntajes z, top 3 de desviaciones) y con los promedios de la NBA.

Proyecto integrador, Universidad Santo Tomás, Tunja. Mac: Thomas (visión, dataset, entrenamiento). Windows: Ángel (placa, firmware, demo en vivo).

## Estado

| Hito | Qué cubre | Estado |
|---|---|---|
| 1. El Arduino responde | Firmware, protocolo serial, tiros simulados de punta a punta | Listo. `send_fake_shots.py` sin tiros perdidos; `selftest.py` da OK en sus 4 casos |
| 2. Video a paquetes | `vision_extract.py` con MediaPipe y YOLOv8s, escala 1/64 de la altura, video de control | Listo con la serie `S01_serie01` (10 tiros) |
| 3. Tiros reales en la placa | Etiquetado doble con kappa, `.bin` reproducido en el Nano y comparado con Python | Herramientas listas. Falta volver a etiquetar S01 (todas las etiquetas quedaron en 1) y grabar los 200 a 300 tiros definitivos |
| 4. Tablero | Tabla hash y montículo hechos a mano, scraper con caché de 24 h y JSON versionado, comparativa por zona y top 5 de tiros, web local | Listo, 71 pruebas |
| 5. Mediciones | Flash/SRAM, latencia, energía por inferencia | Memoria medida. Latencia y energía tienen scripts y pruebas; falta correrlos en la placa |

Números verificados en macOS con `arduino-cli compile --fqbn arduino:avr:nano` y `avr-size`:

| Firmware | Flash (.text + .data) | SRAM estática (.data + .bss) | SRAM libre |
|---|---|---|---|
| Principal (`firmware/hoopsense`, con LCD) | 6.884 / 30.720 B (22 %) | 699 / 2.048 B (34 %) | 1.349 B |
| Energía (`firmware/energia`, con INA219) | 6.386 / 30.720 B (20 %) | 426 / 2.048 B (20 %) | 1.622 B |

El límite de 30.720 B es el que declara la placa Nano en `arduino-cli`; el chip tiene 32.768 B y el resto lo ocupa el bootloader. Los pesos del modelo (368 B) y la tabla de arcotangente (65 B) van en PROGMEM, así que no gastan SRAM.

La inferencia int8 del firmware coincide en un 100,0 % con el modelo float32 (`selftest.py`, `train_model.py` y `evaluar.py`).

El modelo exportado hoy se entrenó con `--demo-mix` (tiros reales más simulados). Sirve para probar la cadena completa. Para el informe hay que reentrenar solo con tiros reales.

## Carpetas

```
firmware/
  hoopsense/        sketch principal y núcleo en C (buffer circular de 40 cuadros, deque del mínimo,
                    8 características, MLP int8). model_weights.h y hs_atan_lut.h se generan, no se editan
  energia/          sketch aparte para medir corriente y potencia con el INA219
  host/             el mismo núcleo compilado para el PC: host_main.c (selftest) y host_serial.c (Arduino virtual)
  medir_memoria.py  Flash y SRAM sin placa (arduino-cli + avr-size + avr-nm)
pc/                 visión, serial y mediciones
  vision_extract.py   video del iPhone -> paquetes .bin, CSV por cuadro y por tiro, video de control
  vision_live.py      prueba de cámara y MediaPipe en vivo
  vision_stream.py    puente en vivo: cámara -> paquetes por serial -> respuestas del Arduino
  arduino_virtual.py  Arduino de mentira sobre un puerto serial virtual (macOS/Linux)
  etiquetar.py        etiquetado a ciegas sobre el video de control
  kappa.py            kappa de Cohen entre dos anotadores y CSV de etiquetas consensuado
  send_file.py        reproduce un .bin en la placa y guarda las respuestas
  send_fake_shots.py  tiros simulados por serial
  compare_run.py      compara las respuestas de la placa con hoopsense_ref.py
  analizar_latencia.py, medir_energia.py   tablas y gráficas del Hito 5
  hoopsense_ref.py    el núcleo reescrito en Python, la referencia de todo
  sim.py, ports.py, selftest.py, make_packets_file.py
training/
  make_placeholder_model.py  modelo de prueba y formato de cuantización
  train_model.py             entrena en Keras, valida con TFLite y exporta al firmware
  evaluar.py                 exactitud, F1, AUC, matriz de confusión, líneas base y ventana post-salida
dashboard/
  tabla_hash.py, monticulo3.py   estructuras hechas a mano (sin dict ni heapq)
  tiros.py                       carga los CSV, top 3 de |z| y top 5 de tiros (montículo)
  scraper.py                     FT%, 2P%, 3P% y FG% de la NBA, caché de 24 h y dataset/contexto_scraping.json
  test_scraping_estructuras.py   pruebas de R5 y R6 (26)
  app.py                         tablero web en http://127.0.0.1:8080
dataset/
  raw/        videos .mov (no van a git) y CSV de etiquetas
  control/    videos de control (no van a git)
  features/   *_cuadros.csv y *_tiros.csv
  packets/    .bin de 8 bytes por cuadro (sí van a git)
  logs/       respuestas de la placa, calibración, latencia
  energia/    mediciones del INA219
```

## Protocolo serial (115200 baudios)

**PC a Arduino: un paquete de 8 bytes por cuadro, a 30 cuadros por segundo.**

| Byte | Contenido | Unidad |
|---|---|---|
| 0 | `0xFF` (cabecera) | |
| 1 | ángulo del codo del brazo de tiro | grados |
| 2 | ángulo de la rodilla | grados |
| 3 | inclinación del tronco | 128 + grados (positivo hacia el aro) |
| 4 | altura de la muñeca sobre el piso | 1/64 de la altura del jugador (hasta 3,97 alturas) |
| 5 | posición horizontal del balón | 128 + 1/64 de la altura, positivo hacia el aro (±1,97 alturas) |
| 6 | altura del balón sobre el piso | 1/64 de la altura del jugador. Con 1/128 el balón pasaba de 254 a los 5 cuadros de la salida y vel_x/vel_y se recortaban |
| 7 | XOR de los bytes 1 a 6 | |

Ningún valor de datos pasa de 254, porque 255 está reservado para la cabecera. La altura del jugador es la mediana de la distancia nariz-tobillos en los 2 primeros segundos del video, con el jugador quieto. Un paquete con el XOR malo se descarta y suma al contador de paquetes malos.

La salida del balón se detecta cuando la distancia balón-muñeca pasa de 10 unidades (`HS_SEP_THR`, 10/64 = 0,156 alturas, la misma distancia que los 20/128 de antes). Cinco cuadros después (`HS_POST`, unos 167 ms) el Arduino calcula las características: codo mínimo al cargar, codo al soltar, rodilla mínima, tronco y muñeca al soltar, ángulo de salida y desplazamiento X e Y del balón.

**Arduino a PC: una línea por tiro (sketch principal).**

```
R,prob,f0,f1,f2,f3,f4,f5,f6,f7,us
```

`prob` va de 0 a 100. `f0..f7` son las características en el orden de arriba. `us` es lo que tardó `hs_feed_byte()` en el cuadro que cierra el tiro, medido con `micros()` (avanza de 4 en 4 µs).

**Arduino a PC: una línea cada 150 ms (sketch de energía).**

```
P,modo,mV,mA,mW,us
```

`modo` es `REPOSO` (CPU dormida en idle) o `INFER` (`hs_infer()` en bucle). `us` es el tiempo medio por inferencia en esa ventana, y vale 0 en reposo. Las líneas que empiezan con `#` son comentarios.

## Cableado

Con el Nano desconectado del USB. El Arduino nunca se conecta al Mac.

**LCD 16x2 directa (16 pines), modo de 4 bits.** En el sketch: `LiquidCrystal lcd(12, 11, 5, 4, 3, 2)`.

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

Si se enciende pero no muestra texto, primero el contraste (potenciómetro). Después, revisar RS, E y el orden de D4 a D7, que van al revés de los pines del Nano.

**INA219 (I2C, dirección 0x40).**

| INA219 | Va a |
|---|---|
| VCC | 5V del Nano |
| GND | GND |
| SDA | A4 |
| SCL | A5 |
| VIN+ | positivo de la fuente externa de 7 a 9 V |
| VIN− | pin VIN del Nano |

La tierra de la fuente se une con GND del Nano. Así toda la corriente de la placa pasa por el shunt de 0,1 Ω y el USB queda solo para el serial (con 9 V en VIN el regulador entrega los 5 V y el USB casi no aporta). Si el Nano se alimenta solo por USB, el INA219 mide cerca de 0 y `medir_energia.py` lo avisa. Para medir, desconectar la LCD o al menos su luz de fondo.

D0 y D1 quedan para el serial USB y D13 para el LED de la placa.

## Instalación

**Mac (visión y mediciones).**

```bash
python3.12 -m venv ~/hoopsense-env
source ~/hoopsense-env/bin/activate
pip install mediapipe ultralytics opencv-python pyserial matplotlib "numpy<2"
cd pc/models && python -c "from ultralytics import YOLO; YOLO('yolov8s.pt'); YOLO('yolov8n.pt')" && cd ../..
curl -L -o pc/models/pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

Si `pip` deja numpy 2 y MediaPipe falla al importar, repetir `pip install "numpy<2"`.

**Mac (entrenamiento, en otro entorno).** TensorFlow choca con MediaPipe y torch por las versiones de numpy y protobuf.

```bash
python3.12 -m venv ~/hoopsense-train
source ~/hoopsense-train/bin/activate
pip install tensorflow numpy
```

**Windows (placa y demo).**

```bat
py -m pip install pyserial mediapipe ultralytics opencv-python
```

En el Arduino IDE 2.x, placa "Arduino Nano". `LiquidCrystal` y `Wire` vienen con el IDE.

## Pruebas

```bash
python pc/selftest.py                                   # núcleo en C contra Python, 4 escenarios (necesita gcc)
python -m unittest discover -s pc -p "test_*.py" -v     # kappa, energía, latencia, puente en vivo
python -m unittest discover -s training -v              # evaluación (no necesita TensorFlow)
python -m unittest discover -s dashboard -v             # tabla hash, montículo, tiros, scraper, tablero
```

## Flujo completo

### 1. Grabar

iPhone 11 en trípode a 5 m del tirador, a 1,5 m de altura, perpendicular a la línea de tiro, 1080p a 60 fps, lente 1x, formato "Más compatible" (H.264), exposición y enfoque bloqueados. El aro a la derecha del encuadre. El tirador se queda quieto de cuerpo entero los 2 primeros segundos. El video va a `dataset/raw/S01_serie01.mov` (tirador 01, serie 01) con su CSV de etiquetas al lado (`tiro,resultado,posicion`).

### 2. Extraer

```bash
python pc/vision_extract.py dataset/raw/S01_serie01.mov --lado derecho --aro derecha \
       --pose-modelo pc/models/pose_landmarker_full.task
```

Escribe `dataset/packets/S01_serie01.bin`, `dataset/features/S01_serie01_cuadros.csv`, `S01_serie01_tiros.csv` y el video de control en `dataset/control/`. Por defecto usa `yolov8s.pt`, `--conf 0.10` e `--imgsz 640`. Si el balón se pierde en vuelo, probar `--imgsz 960`.

### 3. Etiquetar a ciegas y medir el acuerdo

Cada uno por separado, sobre el video de control (la franja con la etiqueta anterior se tapa):

```bash
python pc/etiquetar.py dataset/control/S01_serie01_control.mp4 dataset/raw/S01_serie01.csv --anotador thomas
python pc/etiquetar.py dataset/control/S01_serie01_control.mp4 dataset/raw/S01_serie01.csv --anotador angel
python pc/kappa.py dataset/raw/S01_serie01_thomas.csv dataset/raw/S01_serie01_angel.csv
```

Teclas del visor: `1` entró, `0` falló, `x` no era tiro; luego `Enter` acepta el cuadro de salida del sistema, `m` usa el cuadro que se está viendo, o se escribe el número. `kappa.py` da el kappa de Cohen, el acuerdo del cuadro de salida (la guía pide el sistema a 2 cuadros o menos del ojo en 8 de 10 tiros), pregunta por cada desacuerdo y escribe el `S01_serie01.csv` consensuado (guarda antes una copia `.orig.csv`). Después se vuelve a correr el paso 2 para que los `_tiros.csv` tomen las etiquetas nuevas.

**Regla de consenso para clips cortados.** Si el clip se corta justo después de que el balón golpea el aro o el tablero, pero su trayectoria descendente dentro del cilindro del aro hace inequívoco que el tiro entra, debe etiquetarse como ANOTADO (`1`); solo se descarta el clip (`x`) si el corte ocurre antes de que el balón alcance el plano del aro o si el desenlace queda genuinamente ambiguo.

### 4. Entrenar y evaluar

```bash
source ~/hoopsense-train/bin/activate
python training/train_model.py                     # solo tiros reales (el que va al informe)
python training/train_model.py --demo-mix 600      # mientras se graban los tiros definitivos
python pc/selftest.py
python training/evaluar.py
```

`train_model.py` separa la prueba por tirador si hay dos o más (si hay uno solo, al azar estratificado y lo advierte), entrena el MLP en Keras, lo valida en int8 con TensorFlow Lite y exporta `firmware/hoopsense/model_weights.h`, `pc/model.json`, `training/hoopsense_int8.tflite` y `training/modelo_float.json`. `evaluar.py` usa la misma partición y deja `training/evaluacion.md` y `.json`: exactitud con intervalo de Wilson, F1 macro, F1 de anotados, AUC y matriz de confusión para int8 y float32, contra la clase mayoritaria y una regresión logística, y la exactitud con 1 a 5 cuadros después de la salida.

Después de exportar, Ángel vuelve a cargar el sketch para que la placa tenga los pesos nuevos.

### 5. Probar en la placa (Windows)

```bat
git pull
python pc\send_file.py dataset\packets\S01_serie01.bin --port COM3 --out dataset\logs\resp01.csv
python pc\compare_run.py dataset\packets\S01_serie01.bin dataset\logs\resp01.csv
```

`compare_run.py` debe decir IDÉNTICOS. Si `--port` se omite, el script busca el Arduino solo; `python pc\ports.py` lista los puertos.

### 6. Demo en vivo

En Windows, con la placa y la cámara (webcam, Iriun o Camo):

```bat
python pc\vision_stream.py --port COM3 --camara 0 --tirador S02
python dashboard\app.py
```

Abrir `http://127.0.0.1:8080/?auto=3` para que el tablero se recargue cada 3 s. Con la cámara hay que pararse quieto de cuerpo entero y pulsar `c` para calibrar; la calibración queda en `dataset/logs/calibracion.json` y se reutiliza con `--calibracion`. Teclas: `c` calibrar, `d` cambiar de brazo, `q` salir.

En macOS sin placa, con el Arduino virtual (mismo núcleo en C, compilado para el PC):

```bash
python pc/arduino_virtual.py                                                     # terminal 1
python pc/vision_stream.py --port /tmp/hoopsense_arduino \
       --video dataset/raw/S01_serie01.mov --tirador S01                         # terminal 2
python dashboard/app.py                                                          # terminal 3
```

Cada respuesta se compara con `hoopsense_ref.py` y la pantalla muestra OK o DIFIERE. Quedan `dataset/logs/live_resp.csv`, `live_resp_R.csv` (solo líneas R), `dataset/features/<tirador>_live<fecha>_tiros.csv` para el tablero y `dataset/packets/live_<fecha>.bin`. En vivo se usa `yolov8n.pt`: el firmware espera 30 cuadros por segundo y conviene que la ventana muestre al menos 25. Si Windows no llega, la visión corre en el Mac y Ángel reproduce el `.bin` (plan B2 de la guía).

### 7. Medir (Hito 5)

**Memoria, en el Mac:**

```bash
python firmware/medir_memoria.py
```

Compila el sketch completo, una copia sin LCD y una con el núcleo vacío para separar por diferencia lo que ocupa cada parte. Deja `firmware/memoria_hito5.md`.

**Latencia, con las respuestas de la placa:**

```bash
python pc/analizar_latencia.py dataset/logs/resp*.csv
python pc/analizar_latencia.py --simular            # vista previa sin placa
```

Deja `dataset/logs/latencia_inferencia.png`, `.md` y `.json` con media, desviación, p50, p95, p99, mínimo, máximo y el margen frente a un cuadro a 30 fps (33.333 µs). Ese tiempo es solo el del Arduino; no incluye la visión ni el envío por serial.

**Energía, con el INA219 (Windows):**

```bash
python pc/medir_energia.py --preparar-sketch        # en el Mac, antes de pasarle el sketch a Ángel
```

```bat
python pc\medir_energia.py --port COM3 --segundos 60
```

El sketch `firmware/energia/energia.ino` alterna 5 s en reposo y 5 s de inferencia continua. El script descarta la lectura de cada transición y calcula media y desviación de V, mA y mW por modo, la potencia neta, y la energía por inferencia total y neta en µJ (mW × µs / 1000). Guarda CSV, Markdown y JSON en `dataset/energia/`. Con `--simular` se prueba sin hardware.

### 8. Tablero

```bash
python dashboard/scraper.py               # usa la caché si tiene menos de 24 h
python dashboard/scraper.py --actualizar  # descarga y versiona dataset/contexto_scraping.json
python dashboard/scraper.py --resumen     # benchmarks por zona, sin red
python dashboard/app.py              # http://127.0.0.1:8080
```

Filtra por jugador, muestra el % de acierto contra el FT% de la NBA y, para cada tiro, la probabilidad y las 3 características con mayor |z| frente a los tiros anotados del mismo jugador. Si no hay red usa la última caché, y si nunca se descargó, valores aproximados marcados como tales. `dashboard/cache_referencias.json` va en git para que el demo funcione sin internet.

Cada descarga también queda en `dataset/contexto_scraping.json`: versión, fecha ISO, URL y huella SHA-256 de los datos (si alguien los cambia a mano, se descarta). Si no hay red ni caché, el tablero usa ese archivo antes que los valores aproximados. Los porcentajes se cargan por zona en la `TablaHash` (tiro libre → FT%, media distancia → 2P%, triple → 3P%) y la tarjeta **Comparativa por zona** los consulta en O(1) promedio para el jugador elegido. **Top 5 tiros de la sesión** usa `MonticuloK(5)`: recorre los n tiros en O(n log 5) con memoria O(5) y ordena la salida en O(5 log 5). El puntaje es 0,6 × probabilidad del modelo + 0,4 × estabilidad angular, con estabilidad = 1 / (1 + media de |z| de los cinco ángulos).

## Pendiente para la entrega

- Volver a etiquetar `S01_serie01` con `etiquetar.py` y `kappa.py`.
- Grabar los 200 a 300 tiros definitivos con al menos 2 tiradores, para que la prueba sea con un tirador no visto.
- Reentrenar sin `--demo-mix`, correr `evaluar.py` y cargar el modelo en la placa.
- Correr `send_file.py` y `compare_run.py` con los `.bin` reales.
- Medir latencia y energía en el Nano.
- Soldar los pines de la LCD y del INA219 y montar el demo.
