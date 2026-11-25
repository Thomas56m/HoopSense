"""Carga de CPU de la placa con el firmware de la demo (sketch firmware/carga/carga.ino).

Reproduce archivos .bin a 30 cuadros/s, al ritmo de la cámara, y lee lo que la placa imprime
después de cada cuadro:
    F,ciclos             cuadro sin tiro: ciclos de hs_feed_byte() en sus 8 bytes
    C,ciclos,us_salida   cuadro que cierra un tiro: ciclos del núcleo y us de la línea R + la LCD
    R,prob,f0..f7,us     la respuesta de siempre, que se compara con hoopsense_ref.py

    python pc/medir_carga.py --port COM3                          (los 20 primeros .bin de S03)
    python pc/medir_carga.py --port COM3 dataset/packets/S03_tiro0*.bin
    python pc/medir_carga.py --desde dataset/logs/carga_cpu_crudo.txt     (recalcula sin placa)

Cada archivo se manda con el puerto recién abierto, así la placa se reinicia entre archivos,
igual que en la prueba de las 152 respuestas. Escribe dataset/logs/carga_cpu.md, carga_cpu.json
y carga_cpu_crudo.txt (las líneas tal como llegaron, para repetir la cuenta).

Carga de CPU = tiempo ocupado / (cuadros x 33.333 us). Un cuadro sin tiro ocupa sus ciclos / 16 MHz;
uno con tiro suma además la línea R por serial y las dos filas de la LCD.
Requiere: pip install pyserial
"""
import argparse
import glob
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import hoopsense_ref as ref  # noqa: E402

F_CPU = 16_000_000
FPS = 30
CUADRO_US = 1e6 / FPS
LOGS = os.path.join(ROOT, "dataset", "logs")


def paquetes(ruta):
    """Paquetes de 8 bytes del archivo y las respuestas que da hoopsense_ref (como compare_run.py)."""
    data = open(ruta, "rb").read()
    assert len(data) % 8 == 0, f"{ruta}: no tiene un número entero de paquetes de 8 bytes"
    pk = [data[i:i + 8] for i in range(0, len(data), 8)]
    cuadros = []
    for p in pk:
        x = 0
        for b in p[1:7]:
            x ^= b
        if p[0] == 0xFF and x == p[7]:
            cuadros.append(tuple(p[1:7]))
    esperado = [[prob] + list(f) for f, prob in ref.run(cuadros, ref.load_model())]
    return pk, esperado


def parsear(lineas):
    """Separa las líneas F, C y R. Ignora comentarios y líneas cortadas."""
    F, C, R = [], [], []
    for l in lineas:
        t = l.strip().split(",")
        try:
            if t[0] == "F" and len(t) == 2:
                F.append(int(t[1]))
            elif t[0] == "C" and len(t) == 3:
                C.append((int(t[1]), int(t[2])))
            elif t[0] == "R" and len(t) == 11:
                R.append([int(v) for v in t[1:10]])
        except ValueError:
            pass
    return F, C, R


def estad(v):
    if not v:
        return None
    s = sorted(v)
    n = len(s)
    media = sum(s) / n
    de = math.sqrt(sum((x - media) ** 2 for x in s) / (n - 1)) if n > 1 else 0.0

    def pct(q):
        k = (n - 1) * q
        i = int(math.floor(k))
        j = min(i + 1, n - 1)
        return s[i] + (s[j] - s[i]) * (k - i)
    return dict(n=n, media=media, de=de, min=s[0], p50=pct(0.5), p95=pct(0.95), max=s[-1])


def resumir(corridas):
    F, C, archivos = [], [], []
    enviados = recibidos = 0
    for c in corridas:
        f, cc, r = parsear(c["lineas"])
        F += f
        C += cc
        enviados += c["enviados"]
        recibidos += len(f) + len(cc)
        igual = None if c.get("esperado") is None else (r == c["esperado"])
        archivos.append(dict(archivo=c["archivo"], enviados=c["enviados"], recibidos=len(f) + len(cc),
                             tiros=len(cc), respuestas=len(r), identicos=igual))
    normal_us = [x * 1e6 / F_CPU for x in F]
    nucleo_us = [x * 1e6 / F_CPU for x, _ in C]
    salida_us = [float(s) for _, s in C]
    tiro_us = [a + b for a, b in zip(nucleo_us, salida_us)]
    cuadros = len(F) + len(C)
    ocupado = sum(normal_us) + sum(tiro_us)
    ocupado_sin_salida = sum(normal_us) + sum(nucleo_us)
    comparados = [a for a in archivos if a["identicos"] is not None]
    res = dict(
        archivos=len(corridas), cuadros_enviados=enviados, cuadros_procesados=recibidos,
        cuadros_perdidos=enviados - recibidos, tiros=len(C),
        archivos_identicos=sum(1 for a in comparados if a["identicos"]), archivos_comparados=len(comparados),
        cuadro_sin_tiro_ciclos=estad(F), cuadro_sin_tiro_us=estad(normal_us),
        cuadro_con_tiro_nucleo_ciclos=estad([x for x, _ in C]), cuadro_con_tiro_nucleo_us=estad(nucleo_us),
        cuadro_con_tiro_salida_us=estad(salida_us), cuadro_con_tiro_total_us=estad(tiro_us),
        cuadro_us=CUADRO_US,
        carga_media_pct=100 * ocupado / (cuadros * CUADRO_US) if cuadros else None,
        carga_media_sin_salida_pct=100 * ocupado_sin_salida / (cuadros * CUADRO_US) if cuadros else None,
        peor_cuadro_pct=100 * max(tiro_us + normal_us) / CUADRO_US if cuadros else None,
        capacidad_cuadros_sin_tiro_por_s=1e6 / (sum(normal_us) / len(normal_us)) if normal_us else None,
        capacidad_cuadros_con_tiro_por_s=1e6 / max(tiro_us) if tiro_us else None,
        detalle=archivos,
    )
    return res


def correr(port, ruta, fps=FPS, espera=2.0):
    """Manda un .bin a la placa a fps cuadros/s y devuelve lo que respondió."""
    import serial
    import ports
    pk, esperado = paquetes(ruta)
    ser = serial.Serial(ports.resolver(port), 115200, timeout=0)
    time.sleep(espera)                       # la placa se reinicia al abrir el puerto
    ser.reset_input_buffer()
    buf = bytearray()

    def leer():
        n = ser.in_waiting
        if n:
            buf.extend(ser.read(n))
    t0 = time.perf_counter()
    for i, p in enumerate(pk):
        objetivo = t0 + i / fps
        while True:
            r = objetivo - time.perf_counter()
            if r <= 0:
                break
            time.sleep(min(r, 0.002))
            leer()
        ser.write(p)
        leer()
    fin = time.perf_counter() + 0.6
    while time.perf_counter() < fin:
        time.sleep(0.01)
        leer()
    ser.close()
    lineas = [l for l in buf.decode(errors="ignore").splitlines() if l.strip() and not l.startswith("#")]
    return dict(archivo=os.path.relpath(ruta, ROOT).replace(os.sep, "/"),
                enviados=sum(1 for p in pk if p[0] == 0xFF), esperado=esperado, lineas=lineas)


def escribir_crudo(ruta, corridas):
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("# HoopSense, carga de CPU: líneas crudas de la placa, una sección por archivo\n")
        for c in corridas:
            f.write(f"== {c['archivo']} {c['enviados']}\n")
            for l in c["lineas"]:
                f.write(l.strip() + "\n")


def leer_crudo(ruta):
    corridas = []
    for l in open(ruta, encoding="utf-8"):
        l = l.rstrip("\n")
        if l.startswith("== "):
            archivo, n = l[3:].rsplit(" ", 1)
            bin_ = os.path.join(ROOT, archivo)
            esperado = paquetes(bin_)[1] if os.path.exists(bin_) else None
            corridas.append(dict(archivo=archivo, enviados=int(n), esperado=esperado, lineas=[]))
        elif l and not l.startswith("#") and corridas:
            corridas[-1]["lineas"].append(l)
    return corridas


def markdown(res):
    def ms(e, d=1):
        return f"{e['media']:.{d}f} ± {e['de']:.{d}f} (máx. {e['max']:.{d}f})" if e else "sin datos"
    t = res["cuadro_con_tiro_total_us"]
    filas = [
        ("Archivos de S03 reproducidos a 30 cuadros/s", f"{res['archivos']}"),
        ("Cuadros enviados / procesados por la placa", f"{res['cuadros_enviados']} / {res['cuadros_procesados']}"),
        ("Tiros cerrados", f"{res['tiros']}"),
        ("Archivos con respuestas idénticas a la referencia",
         f"{res['archivos_identicos']} de {res['archivos_comparados']}"),
        ("Cuadro sin tiro, ciclos", ms(res["cuadro_sin_tiro_ciclos"], 0)),
        ("Cuadro sin tiro, µs", ms(res["cuadro_sin_tiro_us"])),
        ("Cuadro con tiro, núcleo (paquete, características e inferencia), µs", ms(res["cuadro_con_tiro_nucleo_us"])),
        ("Cuadro con tiro, línea R por serial y LCD, µs", ms(res["cuadro_con_tiro_salida_us"])),
        ("Cuadro con tiro, total, µs", ms(t)),
        ("Peor cuadro, % de los 33.333 µs", f"{res['peor_cuadro_pct']:.2f} %" if res["peor_cuadro_pct"] is not None else "-"),
        ("Carga media de CPU, todo incluido", f"{res['carga_media_pct']:.3f} %" if res["carga_media_pct"] is not None else "-"),
        ("Carga media sin la línea R ni la LCD", f"{res['carga_media_sin_salida_pct']:.3f} %" if res["carga_media_sin_salida_pct"] is not None else "-"),
        ("Capacidad con solo cuadros sin tiro (1 / media)",
         f"{res['capacidad_cuadros_sin_tiro_por_s']:.0f} cuadros/s" if res["capacidad_cuadros_sin_tiro_por_s"] else "-"),
        ("Capacidad si todos los cuadros cerraran un tiro (1 / peor)",
         f"{res['capacidad_cuadros_con_tiro_por_s']:.0f} cuadros/s" if res["capacidad_cuadros_con_tiro_por_s"] else "-"),
    ]
    out = ["# Carga de CPU del ATmega328P con el firmware de la demo", "",
           f"Medido el {time.strftime('%Y-%m-%d')} con `firmware/carga/carga.ino` (el núcleo, los pesos, la LCD y la "
           "línea R de `hoopsense.ino`, más un cronómetro) y `pc/medir_carga.py`. Ciclos con el Timer1 a 16 MHz; "
           "salida por serial y LCD con `micros()` (resolución de 4 µs). La carga media depende de cuántos tiros "
           "haya por segundo: aquí es la de estos videos.", "",
           "| Medida | Valor |", "|---|---|"]
    out += [f"| {a} | {b} |" for a, b in filas]
    out += ["", "| Archivo | Cuadros enviados | Procesados | Tiros | Idénticos |", "|---|---:|---:|---:|---|"]
    for a in res["detalle"]:
        ident = "-" if a["identicos"] is None else ("sí" if a["identicos"] else "NO")
        out.append(f"| {a['archivo']} | {a['enviados']} | {a['recibidos']} | {a['tiros']} | {ident} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Carga de CPU de la placa con el firmware de la demo")
    ap.add_argument("archivos", nargs="*", help=".bin a reproducir (por defecto, los primeros de S03)")
    ap.add_argument("--port", default="auto", help="COM3, /dev/cu.usbserial... o auto")
    ap.add_argument("--max", type=int, default=20, help="cuántos .bin de S03 usar si no se dan archivos")
    ap.add_argument("--desde", default=None, help="recalcular desde un archivo crudo, sin placa")
    ap.add_argument("--salida", default=os.path.join(LOGS, "carga_cpu"), help="prefijo de los archivos de salida")
    a = ap.parse_args()
    if a.desde:
        corridas = leer_crudo(a.desde)
    else:
        rutas = a.archivos or sorted(glob.glob(os.path.join(ROOT, "dataset", "packets", "S03_*.bin")))[:a.max]
        if not rutas:
            sys.exit("no encontré archivos .bin")
        corridas = []
        for i, r in enumerate(rutas, 1):
            c = correr(a.port, r)
            corridas.append(c)
            f, cc, _ = parsear(c["lineas"])
            print(f"[{i}/{len(rutas)}] {c['archivo']}: {len(f) + len(cc)}/{c['enviados']} cuadros, {len(cc)} tiros")
        os.makedirs(os.path.dirname(a.salida) or ".", exist_ok=True)
        escribir_crudo(a.salida + "_crudo.txt", corridas)
    res = resumir(corridas)
    with open(a.salida + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    md = markdown(res)
    with open(a.salida + ".md", "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    if res["cuadros_perdidos"] or res["archivos_identicos"] != res["archivos_comparados"]:
        print("OJO: hubo cuadros perdidos o respuestas distintas de la referencia; revisar antes de usar estos números.")


if __name__ == "__main__":
    main()
