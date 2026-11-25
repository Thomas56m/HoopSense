# Energía en la placa (banco del 25 de noviembre de 2026)

**Montaje:**
- **Placa:** Arduino Uno (ATmega328P a 16 MHz) con `firmware/energia/energia.ino`, que usa el mismo núcleo y los pesos finales. El sketch alterna sin parar 5 s de reposo (CPU en modo idle) y 5 s de `hs_infer()` en bucle.
- **Alimentación:** batería GP Greencell de 9 V conectada al pin VIN. El USB y la LCD estaban desconectados.
- **Corriente:** multímetro Truper MUT-830 en serie entre el + de la batería y VIN, en la escala de 200 mA DC (resolución de 0,1 mA).
- **Voltaje:** el mismo multímetro entre VIN y GND, con la placa encendida.
- **Evidencia:** un video de 39 s del multímetro, que cubre cuatro cambios de fase, y una foto del montaje. Los guarda el equipo y no están en git.

| Medida | Valor |
|---|---|
| Voltaje en VIN | 8,7 V |
| Corriente en reposo | 39,5 mA (lecturas entre 38,1 y 40,7) |
| Corriente en inferencia | 44,0 mA (lecturas entre 41,7 y 46,6) |
| Diferencia por la inferencia | 4,5 mA |
| Potencia en reposo | 343,6 mW |
| Potencia en inferencia | 382,8 mW |
| Potencia neta de la inferencia | 39,2 mW |
| Energía por decisión de tiro, total | 209,2 µJ (198,3 a 221,6 con el rango de corriente) |
| Energía por decisión de tiro, neta | 21,4 µJ |
| Tiempo del MLP solo (`hs_infer()`, líneas `P,INFER`) | 268 µs (268–269) |
| Energía del MLP solo, total / neta | 102,6 / 10,5 µJ |

**Cuentas:**
- La potencia es P = V · I.
- La energía es E = P · t, con t = 546,6 µs. Ese tiempo es la media de lo que tarda la placa en cerrar un tiro (`dataset/logs/latencia_inferencia.md`, 152 tiros).
- La energía total usa la corriente de inferencia. La neta usa la diferencia con el reposo.
- Se supone que la corriente es constante durante la decisión, y que la del bucle de `hs_infer()` representa la de cerrar un tiro.

**Notas:**
- **Qué incluye la corriente.** Es la de toda la placa. En el Uno incluye el chip del puente USB, el LED de encendido y el regulador, por eso se reporta también la energía neta, que aísla lo que agrega la inferencia.
- **Deriva.** A lo largo del video, las dos lecturas bajan algunas décimas de mA de un ciclo al siguiente.
- **Líneas `P,INFER`** del Monitor Serie (las columnas mV y mA no valen sin INA219; la última es µs por inferencia):

```
P,INFER,32764,-0.10,-3.27,269
P,INFER,32764,-0.10,-3.27,268
P,INFER,32764,-0.10,-3.27,268
P,INFER,32764,-0.10,-3.27,268
P,INFER,32764,-0.10,-3.27,268
```

  Media 268,2 µs, unas 3.730 inferencias por segundo. La energía del MLP solo usa ese tiempo en vez de los 546,6 µs.
