# HoopSense

Predice si un tiro de baloncesto va a entrar y señala qué parte de la forma se aleja de una referencia.
El computador hace la percepción (MediaPipe y OpenCV). El Arduino Nano/Uno clasifica el tiro.

## Estado

Hito 1: tiro de mentira de punta a punta. Los números vienen de un simulador, no de jugadores reales.

## Carpetas

- `firmware/hoopsense/`  sketch del Arduino y núcleo en C (buffer circular, deque, características, MLP int8)
- `firmware/host/`       el mismo núcleo compilado para el PC, para probarlo sin placa
- `pc/`                  simulador, referencia en Python, emisores seriales (`send_fake_shots.py`, `send_file.py`), detector de puerto (`ports.py`), comparador (`compare_run.py`) y prueba automática
- `training/`            entrenamiento del modelo (por ahora, un modelo de prueba)
- `dataset/`, `dashboard/`  vacías por ahora (días 3 a 9)

## Probar sin Arduino (necesita gcc y numpy)

    python3 training/make_placeholder_model.py   # genera model_weights.h y pc/model.json
    python3 pc/selftest.py                       # compara el C contra Python en 4 escenarios

## Probar con el Arduino (solo en el computador de Windows)

El Arduino se conecta únicamente al computador de Windows. El Mac procesa videos y pasa archivos `.bin` por git.

1. Abrir `firmware/hoopsense/hoopsense.ino` en el Arduino IDE, elegir la placa y cargar.
2. `py -m pip install pyserial`
3. `python pc\send_fake_shots.py --shots 10`   (busca el puerto COM solo)
4. Cada tiro devuelve una línea `R,prob,f0..f7,microsegundos`. Ese último número es la latencia a reportar.

Si no encuentra el puerto, `python pc\ports.py` lista todos los que ve el sistema, y se puede indicar uno
a mano con `--port COM3`.

## Reparto entre computadores

- Windows: placa, firmware, scripts seriales (`send_file.py`, `send_fake_shots.py`, `ports.py`, `compare_run.py`), visión en vivo del demo.
- Mac: grabar con el iPhone, procesar videos a `.bin`, `selftest.py` (necesita `gcc`).
- Detalle y calendario en `docs/GUIA_hasta_checkpoint.pdf`.

## Protocolo serial (8 bytes por cuadro, 115200 baudios)

    0xFF | codo | rodilla | tronco(128+°) | muñeca | balón x | balón y | XOR de los bytes 1 a 6

Ángulos en grados. Alturas y posiciones en 1/128 de la estatura del jugador. Ningún valor puede pasar de 254.

## Pendiente (ver plan de 14 días)

- Cambiar el simulador por MediaPipe y OpenCV con el video del iPhone (`pc/`).
- Ajustar `HS_SEP_THR` (detección de la salida del balón) con video real.
- Modelo real: entrenar con el dataset propio, convertir con TFLite a int8, exportar los pesos al encabezado.
- Scraper, tabla hash y montículo en `dashboard/`.
- Mediciones en la placa (Flash, SRAM, latencia, energía) con el sketch completo.
