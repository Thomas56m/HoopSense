/* Arduino virtual para el PC: el MISMO núcleo del Nano, leyendo bytes por stdin y
   respondiendo por stdout con el formato del sketch:  R,prob,f0,...,f7,us
   (us = tiempo de hs_feed_byte medido en el PC, no en el Arduino).
   Lo compila y lo usa pc/arduino_virtual.py. */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <time.h>
#include "../hoopsense/hoopsense_core.h"

int main(void) {
    static hs_core_t c;
    int ch, i;
    hs_init(&c);
    while ((ch = getchar()) != EOF) {
        struct timespec a, b;
        uint8_t listo;
        long us;
        clock_gettime(CLOCK_MONOTONIC, &a);
        listo = hs_feed_byte(&c, (uint8_t)ch);
        clock_gettime(CLOCK_MONOTONIC, &b);
        if (!listo) continue;
        us = (b.tv_sec - a.tv_sec) * 1000000L + (b.tv_nsec - a.tv_nsec) / 1000L;
        printf("R,%u", c.prob);
        for (i = 0; i < HS_NFEAT; i++) printf(",%u", c.feat[i]);
        printf(",%ld\n", us);
        fflush(stdout);
    }
    return 0;
}
