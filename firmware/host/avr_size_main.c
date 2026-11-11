/* Solo para medir tamaño con avr-size: un main mínimo que usa el núcleo. */
#include "../hoopsense/hoopsense_core.h"
static hs_core_t core;
volatile uint8_t in_b, out_p;
int main(void) {
    hs_init(&core);
    for (;;) { if (hs_feed_byte(&core, in_b)) out_p = core.prob; }
}
