"""Mide Flash y SRAM del firmware de HoopSense sin necesidad de la placa (Hito 5).

    python firmware/medir_memoria.py
    python firmware/medir_memoria.py --fqbn arduino:avr:uno
    python firmware/medir_memoria.py --elf ruta/al/hoopsense.ino.elf     (sin arduino-cli)

Pasos:
  1. arduino-cli compile del sketch completo (con LCD) y de una copia con USE_LCD
     desactivado, para aislar lo que cuesta LiquidCrystal.
  2. avr-gcc -mmcu=atmega328p -Os -c sobre hoopsense_core.c solo, para ver el núcleo
     sin el resto (sin LTO; sirve de control).
  3. avr-size (secciones) y avr-nm (símbolos) sobre los ELF.
       Flash = .text + .data        (.data se guarda en Flash y se copia a SRAM al arrancar)
       SRAM  = .data + .bss         (estática; la pila usa lo que queda libre)
  4. Desglose: pesos del modelo, tabla de arcotangente, código del núcleo, LiquidCrystal y
     el resto (runtime de Arduino, Serial, setup/loop). Imprime la tabla y la guarda en
     firmware/memoria_hito5.md.

Busca avr-gcc/avr-size/avr-nm en el paquete de Arduino:
  macOS    ~/Library/Arduino15/packages/arduino/tools/avr-gcc/<versión>/bin
  Windows  %LOCALAPPDATA%\\Arduino15\\packages\\arduino\\tools\\avr-gcc\\<versión>\\bin
  Linux    ~/.arduino15/packages/arduino/tools/avr-gcc/<versión>/bin
"""
import argparse
import datetime
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SKETCH = os.path.join(HERE, "hoopsense")
CORE_C = os.path.join(SKETCH, "hoopsense_core.c")

FLASH_CHIP = 32768
SRAM_CHIP = 2048

MODELO = ("HS_W1", "HS_B1", "HS_W2", "HS_B2", "HS_M1", "HS_M2", "HS_SIGMOID")
ATAN = ("HS_ATAN",)
INICIO_SRAM = 0x800000          # en los ELF de AVR, el espacio de datos empieza aquí


# ---------------------------------------------------------------- herramientas

def _clave_version(ruta):
    v = os.path.basename(os.path.dirname(os.path.dirname(ruta)))
    return [int(x) if x.isdigit() else x for x in re.split(r"[.\-]", v)]


def buscar_avr(bin_dir=None):
    """Devuelve dict con rutas de avr-gcc, avr-size, avr-nm."""
    ext = ".exe" if os.name == "nt" else ""
    if bin_dir:
        candidatos = [os.path.join(bin_dir, "avr-gcc" + ext)]
    else:
        bases = [os.path.expanduser("~/Library/Arduino15"), os.path.expanduser("~/.arduino15")]
        if os.environ.get("LOCALAPPDATA"):
            bases.append(os.path.join(os.environ["LOCALAPPDATA"], "Arduino15"))
        candidatos = []
        for b in bases:
            candidatos += glob.glob(os.path.join(b, "packages", "arduino", "tools", "avr-gcc", "*",
                                                 "bin", "avr-gcc" + ext))
        candidatos.sort(key=_clave_version, reverse=True)
        if shutil.which("avr-gcc"):
            candidatos.append(shutil.which("avr-gcc"))
    for gcc in candidatos:
        d = os.path.dirname(gcc)
        rutas = {n: os.path.join(d, n + ext) for n in ("avr-gcc", "avr-size", "avr-nm")}
        if all(os.path.exists(p) for p in rutas.values()):
            return rutas
    raise SystemExit("No encontré avr-gcc. Instala el core con: arduino-cli core install arduino:avr "
                     "(o indica la carpeta con --avr-bin).")


def correr(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise SystemExit(f"Falló: {' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
    return r.stdout


def version_gcc(gcc):
    return correr([gcc, "--version"]).splitlines()[0]


# ---------------------------------------------------------------- análisis de binarios

def secciones(avr_size, archivo):
    """{nombre: bytes} con avr-size -A."""
    out = {}
    for linea in correr([avr_size, "-A", archivo]).splitlines():
        p = linea.split()
        if len(p) >= 2 and p[0].startswith(".") and p[1].isdigit():
            out[p[0]] = out.get(p[0], 0) + int(p[1])
    return out


def flash_sram(sec):
    """Flash y SRAM a partir de las secciones de un ELF enlazado o de un .o."""
    data = sec.get(".data", 0) + sec.get(".rodata", 0)        # .rodata en AVR va a SRAM
    flash = sec.get(".text", 0) + data + sum(v for k, v in sec.items() if k.startswith(".progmem"))
    sram = data + sec.get(".bss", 0) + sec.get(".noinit", 0)
    return flash, sram


def simbolos(avr_nm, archivo):
    """Lista de (nombre, tamaño, tipo, dirección)."""
    out = []
    for linea in correr([avr_nm, "-S", "--size-sort", "--radix=d", "-C", archivo]).splitlines():
        p = linea.split(None, 3)
        if len(p) == 4 and p[0].isdigit() and p[1].isdigit():
            out.append((p[3], int(p[1]), p[2], int(p[0])))
    return out


def nombre_base(n):
    """LTO renombra estáticas como 'dq_push.lto_priv.0'; se compara la parte base."""
    return n.split(".")[0]


def suma(simb, nombres, en_sram=None):
    total = 0
    for n, t, tipo, dir_ in simb:
        if nombre_base(n) in nombres:
            if en_sram is None or (dir_ >= INICIO_SRAM) == en_sram:
                total += t
    return total


def en_sram(simb, nombres):
    return [n for n, _, _, d in simb if nombre_base(n) in nombres and d >= INICIO_SRAM]


def simbolo(simb, nombre):
    for n, t, _, _ in simb:
        if nombre_base(n) == nombre:
            return t
    return None


# ---------------------------------------------------------------- compilación

def compilar_core(gcc, avr_size, avr_nm, salida_dir):
    obj = os.path.join(salida_dir, "hoopsense_core.o")
    correr([gcc, "-mmcu=atmega328p", "-Os", "-std=gnu11", "-c", CORE_C, "-I", SKETCH, "-o", obj])
    sec = secciones(avr_size, obj)
    simb = simbolos(avr_nm, obj)
    modelo = suma(simb, MODELO)
    atan = suma(simb, ATAN)
    flash, sram = flash_sram(sec)
    return {"flash": flash, "sram": sram, "modelo": modelo, "atan": atan,
            "codigo": sec.get(".text", 0), "secciones": sec, "simbolos": simb,
            "rodata": sec.get(".rodata", 0)}


def compilar_sketch(cli, fqbn, carpeta, build):
    out = correr([cli, "compile", "--fqbn", fqbn, "--build-path", build, carpeta])
    elf = os.path.join(build, os.path.basename(carpeta.rstrip("/\\")) + ".ino.elf")
    if not os.path.exists(elf):
        elfs = glob.glob(os.path.join(build, "*.elf"))
        if not elfs:
            raise SystemExit(f"arduino-cli no dejó un .elf en {build}")
        elf = elfs[0]
    mx = re.findall(r"(?:Maximum is|[Mm]áximo es)\s+(\d+)\s+bytes", out)   # salida en inglés o en español
    return elf, out, (int(mx[0]) if mx else None), (int(mx[1]) if len(mx) > 1 else None)


def copia_sin_lcd(dest):
    """Copia el sketch con '#define USE_LCD' comentado. Devuelve la carpeta o None."""
    carpeta = os.path.join(dest, "hoopsense")
    shutil.copytree(SKETCH, carpeta)
    ino = os.path.join(carpeta, "hoopsense.ino")
    with open(ino, encoding="utf-8") as f:
        txt = f.read()
    nuevo, n = re.subn(r"^(\s*)#define\s+USE_LCD\b", r"\1// #define USE_LCD", txt, flags=re.M)
    if n == 0:
        return None
    with open(ino, "w", encoding="utf-8") as f:
        f.write(nuevo)
    return carpeta


NUCLEO_VACIO = """/* Núcleo vacío para medir por diferencia lo que ocupa el núcleo real (medir_memoria.py). */
#include "hoopsense_core.h"
void hs_init(hs_core_t *c) { (void)c; }
uint8_t hs_feed_byte(hs_core_t *c, uint8_t b) { c->prob = b; return b == 0x55; }
uint8_t hs_infer(const uint8_t f[HS_NFEAT]) { return f[0]; }
"""


def copia_sin_nucleo(dest):
    """Copia el sketch con hoopsense_core.c reemplazado por funciones vacías."""
    carpeta = os.path.join(dest, "hoopsense")
    shutil.copytree(SKETCH, carpeta)
    with open(os.path.join(carpeta, "hoopsense_core.c"), "w", encoding="utf-8") as f:
        f.write(NUCLEO_VACIO)
    return carpeta


def analizar_elf(avr_size, avr_nm, elf):
    sec = secciones(avr_size, elf)
    simb = simbolos(avr_nm, elf)
    flash, sram = flash_sram(sec)
    return {"flash": flash, "sram": sram, "secciones": sec, "simbolos": simb}


# ---------------------------------------------------------------- reporte

def pct(x, total):
    return f"{100 * x / total:.1f} %"


def construir_tabla(con, sin, vacio, core, flash_max, sram_max):
    """con: sketch completo; sin: sin USE_LCD; vacio: con el núcleo vacío; core: núcleo solo (.o)."""
    simb = con["simbolos"]
    modelo = suma(simb, MODELO) or core["modelo"]
    atan = suma(simb, ATAN) or core["atan"]
    if vacio:
        nucleo_total = con["flash"] - vacio["flash"]
        nucleo_codigo = nucleo_total - modelo - atan
        metodo = "por diferencia con un núcleo vacío (incluye el efecto de LTO)"
    else:
        nucleo_codigo = core["codigo"]
        metodo = "hoopsense_core.c compilado aparte, sin LTO (cota superior)"
    estado = simbolo(simb, "core") or 0
    serial = simbolo(simb, "Serial") or 0
    lcd_flash = (con["flash"] - sin["flash"]) if sin else None
    lcd_sram = (con["sram"] - sin["sram"]) if sin else None

    filas_f = [("Pesos del modelo MLP 8-8-1 + sigmoide[256] (PROGMEM)", modelo),
               ("Tabla de arcotangente (PROGMEM)", atan),
               ("Código del núcleo C (buffer, deque, características, inferencia)", nucleo_codigo)]
    if lcd_flash is not None:
        filas_f.append(("LiquidCrystal (diferencia con / sin USE_LCD)", lcd_flash))
    usado = sum(v for _, v in filas_f)
    filas_f.append(("Runtime de Arduino, Serial, setup/loop y resto", con["flash"] - usado))

    filas_s = [("Estado del núcleo (hs_core_t: buffer 40 cuadros, 2 deques, paquete)", estado),
               ("Objeto Serial (búferes de 64 B de entrada y salida)", serial)]
    if lcd_sram is not None:
        filas_s.append(("LiquidCrystal (diferencia con / sin USE_LCD)", lcd_sram))
    usado_s = sum(v for _, v in filas_s)
    filas_s.append(("Runtime de Arduino y resto", con["sram"] - usado_s))

    L = []
    L.append(f"| Memoria | Usado | Límite | Ocupación |")
    L.append(f"|---|---:|---:|---:|")
    L.append(f"| Flash (.text + .data) | {con['flash']} B | {flash_max} B | {pct(con['flash'], flash_max)} |")
    L.append(f"| SRAM estática (.data + .bss) | {con['sram']} B | {sram_max} B | {pct(con['sram'], sram_max)} |")
    L.append(f"| SRAM libre para la pila | {sram_max - con['sram']} B | | |")
    L.append("")
    L.append("| Flash: componente | Bytes | % de la Flash usada | % del límite |")
    L.append("|---|---:|---:|---:|")
    for n, v in filas_f:
        L.append(f"| {n} | {v} | {pct(v, con['flash'])} | {pct(v, flash_max)} |")
    L.append("")
    L.append("| SRAM: componente | Bytes | % de la SRAM usada | % del límite |")
    L.append("|---|---:|---:|---:|")
    for n, v in filas_s:
        L.append(f"| {n} | {v} | {pct(v, con['sram'])} | {pct(v, sram_max)} |")
    return "\n".join(L), {"modelo": modelo, "atan": atan, "nucleo_codigo": nucleo_codigo,
                          "estado": estado, "lcd_flash": lcd_flash, "metodo": metodo}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Flash y SRAM del firmware de HoopSense (sin placa)")
    ap.add_argument("--fqbn", default="arduino:avr:uno")
    ap.add_argument("--arduino-cli", default=shutil.which("arduino-cli") or "arduino-cli")
    ap.add_argument("--avr-bin", default=None, help="carpeta con avr-gcc, avr-size y avr-nm")
    ap.add_argument("--elf", default=None, help="analizar este ELF ya compilado (no usa arduino-cli)")
    ap.add_argument("--elf-sin-lcd", default=None, help="ELF del mismo sketch sin USE_LCD (opcional)")
    ap.add_argument("--elf-sin-nucleo", default=None, help="ELF del sketch con el núcleo vacío (opcional)")
    ap.add_argument("--flash-max", type=int, default=None,
                    help="límite de Flash (por defecto el que reporta arduino-cli para la placa)")
    ap.add_argument("--sram-max", type=int, default=None)
    ap.add_argument("--salida", default=os.path.join(HERE, "memoria_hito5.md"))
    a = ap.parse_args(argv)

    t = buscar_avr(a.avr_bin)
    print(f"Compilador: {version_gcc(t['avr-gcc'])}")
    tmp = tempfile.mkdtemp(prefix="hs_mem_")
    try:
        core = compilar_core(t["avr-gcc"], t["avr-size"], t["avr-nm"], tmp)
        if core["rodata"]:
            print(f"  AVISO: el núcleo tiene {core['rodata']} B en .rodata (SRAM). ¿Falta PROGMEM?")

        flash_max_cli = sram_max_cli = None
        if a.elf:
            con = analizar_elf(t["avr-size"], t["avr-nm"], a.elf)
            sin = analizar_elf(t["avr-size"], t["avr-nm"], a.elf_sin_lcd) if a.elf_sin_lcd else None
            vacio = analizar_elf(t["avr-size"], t["avr-nm"], a.elf_sin_nucleo) if a.elf_sin_nucleo else None
            origen = f"ELF dado: {a.elf}"
        else:
            if not shutil.which(a.arduino_cli) and not os.path.exists(a.arduino_cli):
                raise SystemExit("No encontré arduino-cli (o usa --elf).")
            print(f"Compilando {SKETCH} para {a.fqbn} ...")
            elf, salida_cli, flash_max_cli, sram_max_cli = compilar_sketch(
                a.arduino_cli, a.fqbn, SKETCH, os.path.join(tmp, "build_lcd"))
            con = analizar_elf(t["avr-size"], t["avr-nm"], elf)
            for linea in salida_cli.splitlines():
                if "bytes" in linea:
                    print("  arduino-cli:", linea.strip())
            carpeta = copia_sin_lcd(tmp)
            sin = None
            if carpeta:
                print("Compilando la variante sin USE_LCD ...")
                elf2, _, _, _ = compilar_sketch(a.arduino_cli, a.fqbn, carpeta, os.path.join(tmp, "build_sin"))
                sin = analizar_elf(t["avr-size"], t["avr-nm"], elf2)
            else:
                print("  AVISO: no encontré '#define USE_LCD' en el sketch; no se aísla LiquidCrystal")
            print("Compilando la variante con el núcleo vacío ...")
            os.makedirs(os.path.join(tmp, "v"), exist_ok=True)
            elf3, _, _, _ = compilar_sketch(a.arduino_cli, a.fqbn, copia_sin_nucleo(os.path.join(tmp, "v")),
                                            os.path.join(tmp, "build_vacio"))
            vacio = analizar_elf(t["avr-size"], t["avr-nm"], elf3)
            origen = f"arduino-cli, FQBN {a.fqbn}"

        flash_max = a.flash_max or flash_max_cli or 32256
        sram_max = a.sram_max or sram_max_cli or SRAM_CHIP

        en_ram = en_sram(con["simbolos"], MODELO + ATAN)
        if en_ram:
            print(f"  AVISO: {', '.join(en_ram)} quedaron en SRAM; revisa HS_PGM/PROGMEM")

        tabla, partes = construir_tabla(con, sin, vacio, core, flash_max, sram_max)

        control = (f"Control: hoopsense_core.c compilado solo (-Os, sin LTO): código {core['codigo']} B, "
                   f"modelo {core['modelo']} B, atan {core['atan']} B, SRAM {core['sram']} B.")
        if partes["modelo"] and partes["modelo"] != core["modelo"]:
            control += f" (En el ELF el modelo mide {partes['modelo']} B: LTO quitó o fusionó algo.)"
        nota = ("Flash = .text + .data; SRAM = .data + .bss (estática, sin contar la pila). "
                "Los pesos están en PROGMEM: ocupan Flash y 0 B de SRAM. "
                f"Código del núcleo medido {partes['metodo']}. "
                "LiquidCrystal se mide compilando el mismo sketch con USE_LCD desactivado.")
        if flash_max != FLASH_CHIP - 512:
            nota += (f" El límite de Flash ({flash_max} B) es el que declara la placa {a.fqbn} en "
                     f"arduino-cli (reserva espacio para el bootloader); el ATmega328P tiene {FLASH_CHIP} B.")

        print()
        print(tabla)
        print()
        print(control)
        print(nota)

        md = [f"# Memoria del firmware (Hito 5)", "",
              f"Generado por firmware/medir_memoria.py el {datetime.date.today().isoformat()}  ",
              f"Origen: {origen}  ", f"Compilador: {version_gcc(t['avr-gcc'])}", "",
              tabla, "", control, "", nota, ""]
        with open(a.salida, "w", encoding="utf-8") as f:
            f.write("\n".join(md))
        print(f"\nGuardado: {a.salida}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
