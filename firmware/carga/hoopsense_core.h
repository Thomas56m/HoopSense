#ifndef HOOPSENSE_CORE_H
#define HOOPSENSE_CORE_H

/* Núcleo de HoopSense. C puro, sin la API de Arduino, para poder probarlo
   en el PC con gcc y compilarlo en el ATmega328P con avr-gcc. */

#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define HS_W        40      /* cuadros en el buffer circular (1,3 s a 30 fps) */
#define HS_TMAX     64000u  /* el contador de cuadros da la vuelta aquí (múltiplo de HS_W) */
#define HS_POST     5       /* cuadros de balón después de la salida */
#define HS_UNIDAD   64      /* unidades por estatura del jugador (alturas y posición x del balón) */
#define HS_SEP_THR  10      /* separación balón-muñeca que marca la salida: 10/64 = 0,156 estaturas */
#define HS_NFEAT    8
#define HS_HEADER   0xFF
#define HS_PKT_LEN  8

/* Alturas y posiciones en unidades de 1/HS_UNIDAD de la estatura del jugador (bx con centro
   en 128). Con 64, la altura llega a 254/64 = 3,97 estaturas y bx a +-1,97: el balón cabe sin
   recortarse en los 5 cuadros tras la salida (con 128 se recortaba vel_y en 38 de 60 tiros de
   S02 y vel_x en 14). Las mismas unidades en x e y para que angle_deg(dy, dx) siga valiendo. */
typedef struct { uint8_t elbow, knee, torso, wrist, bx, by; } hs_frame_t;

typedef struct { uint16_t idx[HS_W]; uint8_t head; uint8_t n; } hs_mindeque_t;

enum { HS_IDLE = 0, HS_COLLECT = 1, HS_REARM = 2 };

typedef struct {
    hs_frame_t ring[HS_W];
    hs_mindeque_t dq_elbow, dq_knee;
    uint16_t t;
    int16_t prev_sep;
    uint8_t state, n_post;
    uint8_t s_elbow_min, s_elbow_rel, s_knee_min, s_torso, s_wrist, org_bx, org_by;
    uint8_t pkt[HS_PKT_LEN];
    uint8_t pkt_n;
    uint16_t bad_pkts;
    uint8_t feat[HS_NFEAT];
    uint8_t prob;               /* probabilidad de acierto, 0 a 100 */
} hs_core_t;

void    hs_init(hs_core_t *c);
/* Devuelve 1 cuando acaba de salir un resultado (c->feat y c->prob), 0 si no. */
uint8_t hs_feed_byte(hs_core_t *c, uint8_t b);
uint8_t hs_infer(const uint8_t f[HS_NFEAT]);

#ifdef __cplusplus
}
#endif
#endif
