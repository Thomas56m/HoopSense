/* Prueba en el PC: lee bytes crudos por stdin, los pasa al mismo núcleo que
   corre en el Arduino y escribe una línea por tiro:  R prob f0 ... f7
   Uso:  host_core [--t0 N] < flujo.bin     (--t0 sirve para probar el giro del contador) */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "../hoopsense/hoopsense_core.h"

int main(int argc, char **argv) {
    static hs_core_t c;
    int ch, i;
    hs_init(&c);
    if (argc == 3 && strcmp(argv[1], "--t0") == 0) c.t = (uint16_t)atoi(argv[2]);
    while ((ch = getchar()) != EOF) {
        if (hs_feed_byte(&c, (uint8_t)ch)) {
            printf("R %u", c.prob);
            for (i = 0; i < HS_NFEAT; i++) printf(" %u", c.feat[i]);
            printf("\n");
        }
    }
    printf("BAD %u\n", c.bad_pkts);
    return 0;
}
