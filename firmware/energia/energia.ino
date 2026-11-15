/* HoopSense: medición de energía con el INA219 (Hito 5). Sketch APARTE del principal.
 *
 * Alterna dos fases y manda una línea por lectura del INA219, a 115200 baudios:
 *   P,REPOSO,mV,mA,mW,0                 CPU dormida (modo idle) esperando, como entre cuadros
 *   P,INFER,mV,mA,mW,us_por_inferencia  hs_infer() corriendo en bucle continuo
 *
 * Antes de compilar, copiar al lado de este archivo los 4 del núcleo:
 *   python pc/medir_energia.py --preparar-sketch
 * (copia hoopsense_core.c/.h, model_weights.h y hs_atan_lut.h desde firmware/hoopsense/).
 *
 * INA219 por I2C en 0x40: SDA = A4, SCL = A5, VCC = 5V, GND = GND.
 * Se lee directo por registros (solo Wire.h, sin librerías extra):
 *   corriente = tensión del shunt / 0,1 ohm  (shunt R100 de los módulos comunes)
 *   potencia  = tensión del bus (lado de la carga) x corriente
 *
 * Conexión de la alimentación (importante): el INA219 solo mide lo que pasa por
 * VIN+ -> VIN-. Alimenten el Nano por el pin VIN con 7-9 V a través del INA219
 * (fuente + -> VIN+, VIN- -> pin VIN del Nano, GND común) y dejen el USB solo para
 * el serial: con 9 V en VIN el regulador entrega los 5 V y el USB casi no aporta.
 * Si el Nano se alimenta solo por USB, el INA219 no ve su consumo.
 */
#include <Wire.h>
#include <avr/sleep.h>
#include "hoopsense_core.h"

#define INA_DIR        0x40
#define R_SHUNT_MOHM   100      /* 0,1 ohm */
#define MS_REPOSO      5000     /* duración de cada fase */
#define MS_INFER       5000
#define MS_LECTURA     150      /* una línea cada 150 ms (el INA promedia 128 muestras, ~68 ms) */

static void ina_escribir(uint8_t reg, uint16_t v) {
  Wire.beginTransmission(INA_DIR);
  Wire.write(reg);
  Wire.write((uint8_t)(v >> 8));
  Wire.write((uint8_t)(v & 0xFF));
  Wire.endTransmission();
}

static int16_t ina_leer(uint8_t reg) {
  Wire.beginTransmission(INA_DIR);
  Wire.write(reg);
  Wire.endTransmission();
  Wire.requestFrom((uint8_t)INA_DIR, (uint8_t)2);
  uint16_t hi = Wire.read(), lo = Wire.read();
  return (int16_t)((hi << 8) | lo);
}

/* Bus 32 V, PGA /8 (±320 mV), 128 promedios en bus y shunt, continuo. */
static bool ina_iniciar() {
  Wire.begin();
  Wire.beginTransmission(INA_DIR);
  if (Wire.endTransmission() != 0) return false;
  ina_escribir(0x00, 0x3FFF);
  return true;
}

/* mV del bus (lado de la carga) y centésimas de mA. */
static void ina_medir(long *mV, long *mA_x100) {
  int16_t bus = ina_leer(0x02);
  int16_t shunt = ina_leer(0x01);              /* LSB = 10 uV */
  *mV = (long)((uint16_t)bus >> 3) * 4;          /* LSB = 4 mV */
  /* I = V_shunt / R: 10 uV / 100 mohm = 0,1 mA por LSB -> x10 en centésimas */
  *mA_x100 = (long)shunt * 10L * 100L / R_SHUNT_MOHM;
}

/* Imprime v/100 con dos decimales (v en centésimas, puede ser negativo). */
static void imprimir_x100(long v) {
  if (v < 0) { Serial.print('-'); v = -v; }
  Serial.print(v / 100);
  Serial.print('.');
  if (v % 100 < 10) Serial.print('0');
  Serial.print(v % 100);
}

static void imprimir(const char *modo, long mV, long mA_x100, unsigned long us) {
  long mW_x100 = mV * mA_x100 / 1000L;           /* mV x (mA/100) / 1000 = mW/100 */
  Serial.print(F("P,"));
  Serial.print(modo);
  Serial.print(',');
  Serial.print(mV);
  Serial.print(',');
  imprimir_x100(mA_x100);
  Serial.print(',');
  imprimir_x100(mW_x100);
  Serial.print(',');
  Serial.println(us);
}

/* Vectores de prueba con forma de tiro real; se varían en cada llamada para que el
   compilador no pueda precalcular el resultado. */
static const uint8_t BASE[HS_NFEAT] = { 85, 165, 115, 131, 158, 50, 140, 141 };
volatile uint8_t sumidero;

void setup() {
  Serial.begin(115200);
  if (!ina_iniciar()) {
    Serial.println(F("# ERROR: no responde el INA219 en 0x40 (revisar SDA=A4, SCL=A5, VCC, GND)"));
  }
  Serial.println(F("# HoopSense energia: P,modo,mV,mA,mW,us_inferencia"));
  set_sleep_mode(SLEEP_MODE_IDLE);
}

void loop() {
  static uint8_t ciclo = 0;
  long mV, mA;

  /* ---- REPOSO: la CPU duerme (idle) y despierta con el timer de millis() */
  Serial.print(F("# ciclo ")); Serial.println(ciclo);
  unsigned long t0 = millis(), tl = t0;
  while (millis() - t0 < MS_REPOSO) {
    sleep_mode();
    if (millis() - tl >= MS_LECTURA) {
      tl = millis();
      ina_medir(&mV, &mA);
      imprimir("REPOSO", mV, mA, 0);
      Serial.flush();
    }
  }

  /* ---- INFER: hs_infer() sin parar; se cuenta cuántas caben entre lecturas */
  uint8_t f[HS_NFEAT];
  uint16_t k = 0;
  t0 = millis();
  tl = t0;
  unsigned long us_acum = 0, n = 0;
  while (millis() - t0 < MS_INFER) {
    for (uint8_t i = 0; i < HS_NFEAT; i++) f[i] = BASE[i] + ((k + i) & 15) - 8;
    k++;
    unsigned long a = micros();
    sumidero = hs_infer(f);
    us_acum += micros() - a;
    n++;
    if (millis() - tl >= MS_LECTURA) {
      tl = millis();
      ina_medir(&mV, &mA);
      imprimir("INFER", mV, mA, n ? (us_acum + n / 2) / n : 0);
      us_acum = 0;
      n = 0;
    }
  }
  ciclo++;
}
