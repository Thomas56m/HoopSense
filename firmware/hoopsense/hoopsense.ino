/*
  HoopSense - firmware del Arduino Nano / Uno (ATmega328P)

  Recibe paquetes de 8 bytes por serial (115200 baudios), los pasa al núcleo
  (buffer circular + deque + características + MLP int8) y devuelve una línea por tiro:
      R,<prob>,<f0>,...,<f7>,<microsegundos>
  Para usar la pantalla LCD I2C 16x2, quita las // de la línea siguiente e instala
  la biblioteca LiquidCrystal_I2C.
*/
// #define USE_LCD

#include "hoopsense_core.h"

#ifdef USE_LCD
#include <Wire.h>
#include <LiquidCrystal_I2C.h>
LiquidCrystal_I2C lcd(0x27, 16, 2);
#endif

static hs_core_t core;
static uint16_t shots = 0;

void setup() {
  Serial.begin(115200);
  hs_init(&core);
#ifdef USE_LCD
  lcd.init();
  lcd.backlight();
  lcd.print("HoopSense listo");
#endif
}

void loop() {
  while (Serial.available()) {
    uint8_t b = (uint8_t)Serial.read();
    unsigned long t0 = micros();
    uint8_t done = hs_feed_byte(&core, b);
    unsigned long dt = micros() - t0;       // tiempo del cuadro que cerró el tiro: características + inferencia
    if (done) {
      shots++;
      Serial.print('R'); Serial.print(',');
      Serial.print(core.prob);
      for (uint8_t i = 0; i < HS_NFEAT; i++) { Serial.print(','); Serial.print(core.feat[i]); }
      Serial.print(','); Serial.println(dt);
#ifdef USE_LCD
      lcd.clear();
      lcd.print("Entra: "); lcd.print(core.prob); lcd.print("%");
      lcd.setCursor(0, 1);
      lcd.print("Tiro "); lcd.print(shots);
#endif
    }
  }
}
