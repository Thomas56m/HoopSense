# Memoria del firmware (Hito 5)

Generado por firmware/medir_memoria.py el 2026-11-25  
Origen: arduino-cli, FQBN arduino:avr:uno  
Compilador: avr-gcc (GCC) 7.3.0

| Memoria | Usado | Límite | Ocupación |
|---|---:|---:|---:|
| Flash (.text + .data) | 6884 B | 32256 B | 21.3 % |
| SRAM estática (.data + .bss) | 699 B | 2048 B | 34.1 % |
| SRAM libre para la pila | 1349 B | | |

| Flash: componente | Bytes | % de la Flash usada | % del límite |
|---|---:|---:|---:|
| Pesos del modelo MLP 8-8-1 + sigmoide[256] (PROGMEM) | 368 | 5.3 % | 1.1 % |
| Tabla de arcotangente (PROGMEM) | 65 | 0.9 % | 0.2 % |
| Código del núcleo C (buffer, deque, características, inferencia) | 1711 | 24.9 % | 5.3 % |
| LiquidCrystal (diferencia con / sin USE_LCD) | 2776 | 40.3 % | 8.6 % |
| Runtime de Arduino, Serial, setup/loop y resto | 1964 | 28.5 % | 6.1 % |

| SRAM: componente | Bytes | % de la SRAM usada | % del límite |
|---|---:|---:|---:|
| Estado del núcleo (hs_core_t: buffer 40 cuadros, 2 deques, paquete) | 437 | 62.5 % | 21.3 % |
| Objeto Serial (búferes de 64 B de entrada y salida) | 157 | 22.5 % | 7.7 % |
| LiquidCrystal (diferencia con / sin USE_LCD) | 72 | 10.3 % | 3.5 % |
| Runtime de Arduino y resto | 33 | 4.7 % | 1.6 % |

Control: hoopsense_core.c compilado solo (-Os, sin LTO): código 2096 B, modelo 368 B, atan 65 B, SRAM 0 B.

Flash = .text + .data; SRAM = .data + .bss (estática, sin contar la pila). Los pesos están en PROGMEM: ocupan Flash y 0 B de SRAM. Código del núcleo medido por diferencia con un núcleo vacío (incluye el efecto de LTO). LiquidCrystal se mide compilando el mismo sketch con USE_LCD desactivado.
