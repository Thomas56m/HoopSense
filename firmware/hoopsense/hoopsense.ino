#define USE_LCD
#include "hoopsense_core.h"

#ifdef USE_LCD
#include <LiquidCrystal.h>
/* LCD 16x2 directa, modo de 4 bits: RS=D12, E=D11, D4=D5, D5=D4, D6=D3, D7=D2.
   RW a GND. A4/A5 quedan libres para el INA219. */
LiquidCrystal lcd(12, 11, 5, 4, 3, 2);

/* Escribe una fila y rellena con espacios hasta la columna 16,
   así se borra lo anterior sin usar lcd.clear() (que tarda ~2 ms). */
static void lcd_fila(uint8_t fila, const char *s) {
  uint8_t n = 0;
  lcd.setCursor(0, fila);
  while (s[n] && n < 16) lcd.write(s[n++]);
  while (n++ < 16) lcd.write(' ');
}
#endif

static hs_core_t core;
static uint16_t shots = 0;

void setup() {
  Serial.begin(115200);
  hs_init(&core);
#ifdef USE_LCD
  lcd.begin(16, 2);
  lcd.clear();                 /* solo una vez, al arrancar */
  lcd.print("HoopSense listo");
#endif
}

void loop() {
  while (Serial.available()) {
    uint8_t b = (uint8_t)Serial.read();
    unsigned long t0 = micros();
    uint8_t done = hs_feed_byte(&core, b);
    unsigned long dt = micros() - t0;
    if (done) {
      shots++;
      Serial.print('R'); Serial.print(',');
      Serial.print(core.prob);
      for (uint8_t i = 0; i < HS_NFEAT; i++) { Serial.print(','); Serial.print(core.feat[i]); }
      Serial.print(','); Serial.println(dt);
#ifdef USE_LCD
      char linea[17];
      snprintf(linea, sizeof(linea), "Entra: %u%%", core.prob);
      lcd_fila(0, linea);
      snprintf(linea, sizeof(linea), "Tiro %u", shots);
      lcd_fila(1, linea);
#endif
    }
  }
}
