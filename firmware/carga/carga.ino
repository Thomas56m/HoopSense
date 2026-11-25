/* HoopSense: carga de CPU del firmware de la demo. Sketch APARTE, no se usa en la demo.
 *
 * Es hoopsense.ino (mismo núcleo, mismos pesos, misma LCD y misma línea R) con un cronómetro
 * de todo el trabajo que hace la placa en cada cuadro:
 *   - hs_feed_byte() sobre los 8 bytes del paquete, en ciclos de reloj con el Timer1
 *     (16 MHz sin prescaler: 1 ciclo = 62,5 ns). Incluye las interrupciones que caigan en
 *     medio (recepción serial y millis), que también son trabajo de la CPU;
 *   - en el cuadro que cierra un tiro, además, la línea R por serial y las dos filas de la
 *     LCD, en microsegundos con micros() (resolución de 4 us).
 * Fuera de eso la CPU solo espera bytes en loop().
 *
 * Salida a 115200 baudios. Cada línea se imprime DESPUÉS de medir, así no entra en la cuenta:
 *   F,ciclos             cuadro sin tiro
 *   R,prob,f0..f7,us     cuadro que cierra un tiro, igual que hoopsense.ino (compare_run.py la acepta)
 *   C,ciclos,us_salida   el mismo cuadro: ciclos del núcleo y us de la línea R más la LCD
 * La carga la calcula pc/medir_carga.py: tiempo ocupado / (cuadros x 33.333 us).
 *
 * El Timer1 queda en modo normal sin prescaler; los pines 9 y 10 pierden el PWM, que HoopSense
 * no usa. La LCD no tiene que funcionar para medir: la librería escribe a ciegas (RW a GND),
 * así que tarda lo mismo con o sin pantalla. Al terminar, volver a cargar hoopsense.ino.
 */
#include <LiquidCrystal.h>
#include "hoopsense_core.h"

LiquidCrystal lcd(12, 11, 5, 4, 3, 2);   /* los mismos pines de hoopsense.ino */

static void lcd_fila(uint8_t fila, const char *s) {   /* copia de hoopsense.ino */
  uint8_t n = 0;
  lcd.setCursor(0, fila);
  while (s[n] && n < 16) lcd.write(s[n++]);
  while (n++ < 16) lcd.write(' ');
}

static hs_core_t core;
static uint16_t shots = 0;
static uint32_t ciclos_cuadro = 0;

void setup() {
  Serial.begin(115200);
  hs_init(&core);
  lcd.begin(16, 2);
  lcd.clear();
  lcd.print("HoopSense carga");
  TCCR1A = 0;
  TCCR1B = _BV(CS10);          /* Timer1 libre a 16 MHz */
  TCNT1 = 0;
  Serial.println(F("# HoopSense carga: F,ciclos | R,prob,f0..f7,us | C,ciclos,us_salida"));
}

void loop() {
  while (Serial.available()) {
    uint8_t b = (uint8_t)Serial.read();
    uint8_t cierra = (core.pkt_n == HS_PKT_LEN - 1);   /* este byte completa un paquete */
    unsigned long t0 = micros();
    uint16_t c0 = TCNT1;
    uint8_t done = hs_feed_byte(&core, b);
    uint16_t c1 = TCNT1;
    unsigned long dt = micros() - t0;
    ciclos_cuadro += (uint16_t)(c1 - c0);
    if (done) {
      unsigned long s0 = micros();
      shots++;
      Serial.print('R'); Serial.print(',');
      Serial.print(core.prob);
      for (uint8_t i = 0; i < HS_NFEAT; i++) { Serial.print(','); Serial.print(core.feat[i]); }
      Serial.print(','); Serial.println(dt);
      char linea[17];
      snprintf(linea, sizeof(linea), "Entra: %u%%", core.prob);
      lcd_fila(0, linea);
      snprintf(linea, sizeof(linea), "Tiro %u", shots);
      lcd_fila(1, linea);
      unsigned long salida = micros() - s0;
      Serial.print(F("C,")); Serial.print(ciclos_cuadro); Serial.print(','); Serial.println(salida);
      ciclos_cuadro = 0;
    } else if (cierra) {
      Serial.print(F("F,")); Serial.println(ciclos_cuadro);
      ciclos_cuadro = 0;
    }
  }
}
