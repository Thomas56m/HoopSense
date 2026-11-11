"""Busca el puerto serial del Arduino, igual en Windows, Mac y Linux.

Se usa desde los otros scripts con  --port auto  (es el valor por defecto).
También se puede correr solo para ver qué puertos hay:
    python pc/ports.py
"""
import sys

# Fabricantes de los chips USB-serial que traen los Arduino y sus clones
VID_CONOCIDOS = {
    0x2341: "Arduino",
    0x2A03: "Arduino",
    0x1A86: "CH340 (clon)",
    0x0403: "FTDI",
    0x10C4: "CP210x",
}
# Puertos del sistema que no son el Arduino (aparecen en Mac y Linux)
IGNORAR = ("bluetooth", "debug-console", "wlan-debug", "ttyS")


def _lista():
    from serial.tools import list_ports
    return list(list_ports.comports())


def candidatos(puertos=None):
    """Devuelve los puertos que parecen un Arduino, con una etiqueta de por qué."""
    if puertos is None:
        puertos = _lista()
    out = []
    for p in puertos:
        dev = p.device or ""
        if any(x.lower() in dev.lower() for x in IGNORAR):
            continue
        # En Mac cada puerto sale como /dev/tty.* y /dev/cu.*. Se usa solo cu.*
        if dev.startswith("/dev/tty.") and sys.platform == "darwin":
            continue
        vid = getattr(p, "vid", None)
        desc = (p.description or "") + " " + (getattr(p, "manufacturer", None) or "")
        if vid in VID_CONOCIDOS:
            out.append((p.device, VID_CONOCIDOS[vid]))
        elif any(k in desc.lower() for k in ("arduino", "ch340", "ch341", "usb serial", "usb-serial")):
            out.append((p.device, "parece Arduino"))
    return out


def encontrar(puertos=None):
    """Devuelve el puerto del Arduino. Si hay cero o varios, termina con un mensaje claro."""
    c = candidatos(puertos)
    if len(c) == 1:
        print(f"Puerto detectado: {c[0][0]} ({c[0][1]})")
        return c[0][0]
    if not c:
        sys.exit("No encontré ningún Arduino. Revisen el cable (muchos son solo de carga), "
                 "el adaptador USB-C y el driver CH340. Con  python pc/ports.py  ven todos los puertos.")
    sys.exit("Hay varios puertos que parecen un Arduino: " + ", ".join(d for d, _ in c)
             + ". Elijan uno con  --port NOMBRE.")


def resolver(valor):
    """'auto' (o vacío) busca solo; cualquier otra cosa se usa tal cual."""
    return encontrar() if valor in (None, "", "auto") else valor


if __name__ == "__main__":
    try:
        todos = _lista()
    except ImportError:
        sys.exit("Falta pyserial:  pip install pyserial")
    if not todos:
        print("El sistema no ve ningún puerto serial.")
    for p in todos:
        print(f"{p.device:32s} vid={p.vid!s:6s} {p.description}")
    print()
    c = candidatos(todos)
    if c:
        print("Parecen un Arduino:", ", ".join(f"{d} ({w})" for d, w in c))
    else:
        print("Ninguno parece un Arduino. Si el Arduino está conectado, mire el cable, el adaptador y el driver.")
