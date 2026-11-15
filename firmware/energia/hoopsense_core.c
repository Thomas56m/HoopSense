#include "hoopsense_core.h"
#include <string.h>

#ifdef __AVR__
#include <avr/pgmspace.h>
#define HS_PGM PROGMEM
#define HS_R8(p)  ((int8_t)pgm_read_byte(p))
#define HS_RU8(p) ((uint8_t)pgm_read_byte(p))
#define HS_RU16(p) ((uint16_t)pgm_read_word(p))
#define HS_R32(p) ((int32_t)pgm_read_dword(p))
#else
#define HS_PGM
#define HS_R8(p)  (*(p))
#define HS_RU8(p) (*(p))
#define HS_RU16(p) (*(p))
#define HS_R32(p) (*(p))
#endif

#include "hs_atan_lut.h"
#include "model_weights.h"

void hs_init(hs_core_t *c) {
    memset(c, 0, sizeof(*c));
    c->state = HS_IDLE;
}

/* ---------- deque monótona: mínimo de una ventana de HS_W cuadros ---------- */

static uint8_t val(const hs_core_t *c, uint8_t knee, uint16_t i) {
    const hs_frame_t *f = &c->ring[i % HS_W];
    return knee ? f->knee : f->elbow;
}

static uint16_t age(const hs_core_t *c, uint16_t idx) {
    return (uint16_t)(((uint32_t)c->t + HS_TMAX - idx) % HS_TMAX);
}

static void dq_push(hs_core_t *c, hs_mindeque_t *d, uint8_t knee) {
    uint8_t v, last, pos;
    while (d->n && age(c, d->idx[d->head]) >= HS_W) {      /* sale por antigüedad */
        if (++d->head == HS_W) d->head = 0;
        d->n--;
    }
    v = val(c, knee, c->t);
    while (d->n) {                                          /* sale por no ser mínimo */
        last = d->head + d->n - 1;
        if (last >= HS_W) last -= HS_W;
        if (val(c, knee, d->idx[last]) >= v) d->n--; else break;
    }
    pos = d->head + d->n;
    if (pos >= HS_W) pos -= HS_W;
    d->idx[pos] = c->t;
    d->n++;
}

static uint8_t dq_min(const hs_core_t *c, const hs_mindeque_t *d, uint8_t knee) {
    return val(c, knee, d->idx[d->head]);
}

/* ---------- ángulo de salida con tabla de arcotangente ---------- */

static uint8_t angle_deg(int16_t dy, int16_t dx) {
    uint16_t t;
    if (dy <= 0) return 0;
    if (dx <= 0) return 90;
    if (dy <= dx) {
        t = (uint16_t)(((int32_t)dy * 64 + dx / 2) / dx);
        return HS_RU8(&HS_ATAN[t]);
    }
    t = (uint16_t)(((int32_t)dx * 64 + dy / 2) / dy);
    return (uint8_t)(90 - HS_RU8(&HS_ATAN[t]));
}

static uint8_t sat128(int16_t d) {
    int16_t v = 128 + d;
    if (v < 0) v = 0;
    if (v > 254) v = 254;
    return (uint8_t)v;
}

/* ---------- inferencia int8 (MLP 8-8-1), solo aritmética entera ---------- */

uint8_t hs_infer(const uint8_t f[HS_NFEAT]) {
    int8_t h[HS_H];
    int32_t acc, q;
    uint8_t i, j;
    for (j = 0; j < HS_H; j++) {
        acc = HS_R32(&HS_B1[j]);
        for (i = 0; i < HS_NFEAT; i++)
            acc += (int16_t)((int16_t)f[i] - 128) * HS_R8(&HS_W1[j][i]);
        q = (acc * (int32_t)HS_RU16(&HS_M1) + (1L << (HS_S1 - 1))) >> HS_S1;
        if (q < 0) q = 0;
        if (q > 127) q = 127;
        h[j] = (int8_t)q;
    }
    acc = HS_R32(&HS_B2);
    for (j = 0; j < HS_H; j++)
        acc += (int16_t)h[j] * HS_R8(&HS_W2[j]);
    q = (acc * (int32_t)HS_RU16(&HS_M2) + (1L << (HS_S2 - 1))) >> HS_S2;
    if (q < -128) q = -128;
    if (q > 127) q = 127;
    return HS_RU8(&HS_SIGMOID[q + 128]);
}

/* ---------- un cuadro completo ---------- */

static uint8_t process_frame(hs_core_t *c, const uint8_t *p) {
    hs_frame_t *f = &c->ring[c->t % HS_W];
    int16_t sep;
    uint8_t done = 0;

    f->elbow = p[1]; f->knee = p[2]; f->torso = p[3];
    f->wrist = p[4]; f->bx = p[5];   f->by = p[6];
    dq_push(c, &c->dq_elbow, 0);
    dq_push(c, &c->dq_knee, 1);

    sep = (int16_t)f->by - (int16_t)f->wrist;

    if (c->state == HS_IDLE) {
        if (c->prev_sep <= HS_SEP_THR && sep > HS_SEP_THR) {
            c->s_elbow_min = dq_min(c, &c->dq_elbow, 0);
            c->s_knee_min  = dq_min(c, &c->dq_knee, 1);
            c->s_elbow_rel = f->elbow;
            c->s_torso     = f->torso;
            c->s_wrist     = f->wrist;
            c->org_bx = f->bx;
            c->org_by = f->by;
            c->n_post = 0;
            c->state = HS_COLLECT;
        }
    } else if (c->state == HS_COLLECT) {
        if (++c->n_post == HS_POST) {
            int16_t dx = (int16_t)f->bx - c->org_bx;
            int16_t dy = (int16_t)f->by - c->org_by;
            c->feat[0] = c->s_elbow_min;
            c->feat[1] = c->s_elbow_rel;
            c->feat[2] = c->s_knee_min;
            c->feat[3] = c->s_torso;
            c->feat[4] = c->s_wrist;
            c->feat[5] = angle_deg(dy, dx);
            c->feat[6] = sat128(dx);
            c->feat[7] = sat128(dy);
            c->prob = hs_infer(c->feat);
            c->state = HS_REARM;
            done = 1;
        }
    } else if (sep <= HS_SEP_THR) {
        c->state = HS_IDLE;
    }

    c->prev_sep = sep;
    if (++c->t == HS_TMAX) c->t = 0;
    return done;
}

/* ---------- parser de bytes del puerto serial ---------- */

uint8_t hs_feed_byte(hs_core_t *c, uint8_t b) {
    uint8_t x, i;
    if (c->pkt_n == 0 && b != HS_HEADER) return 0;
    c->pkt[c->pkt_n++] = b;
    if (c->pkt_n < HS_PKT_LEN) return 0;
    c->pkt_n = 0;
    x = 0;
    for (i = 1; i <= 6; i++) x ^= c->pkt[i];
    if (x != c->pkt[7]) { c->bad_pkts++; return 0; }
    return process_frame(c, c->pkt);
}
