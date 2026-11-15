"""Arduino virtual para probar el puente en vivo en macOS o Linux sin placa.

    python pc/arduino_virtual.py                    # crea un puerto serial virtual y lo muestra
    python pc/arduino_virtual.py --motor python     # sin gcc: usa hoopsense_ref en vez del C
    python pc/arduino_virtual.py --enlace /tmp/hs_arduino   # usar un extremo creado con socat

Por defecto crea un par de terminales virtuales (pty) y deja un enlace fijo en
/tmp/hoopsense_arduino que apunta al lado "del PC". En otra terminal:
    python pc/vision_stream.py --video dataset/raw/S01_serie01.mov --port /tmp/hoopsense_arduino

Motores:
  c       (por defecto) compila firmware/host/host_serial.c con hoopsense_core.c: el mismo
          código del Nano, con la misma salida R,prob,f0..f7,us (us medido en el PC).
  python  hoopsense_ref, paquete por paquete (igual resultado, sin compilador).

Con socat, el equivalente es:
    socat -d -d pty,raw,echo=0,link=/tmp/hs_arduino pty,raw,echo=0,link=/tmp/hoopsense_arduino
    python pc/arduino_virtual.py --enlace /tmp/hs_arduino
No sirve en Windows (no hay pty); allá se usa la placa real con --port COM3.
"""
import argparse
import os
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import hoopsense_ref as ref                     # noqa: E402

ENLACE_FIJO = "/tmp/hoopsense_arduino"
HOST_C = os.path.join(ROOT, "firmware", "host", "host_serial.c")
HOST_BIN = os.path.join(ROOT, "firmware", "host", "host_serial")
CORE_C = os.path.join(ROOT, "firmware", "hoopsense", "hoopsense_core.c")


class NucleoPython:
    """Misma lógica que hs_feed_byte: arma paquetes de 8 bytes, revisa el XOR y procesa el cuadro."""

    def __init__(self, modelo=None):
        self.m = modelo or ref.load_model()
        self.pkt = bytearray()
        self.frames = []
        self.estado, self.prev_sep, self.n_post = "IDLE", 0, 0
        self.snap = self.org = None
        self.malos = 0

    def byte(self, b):
        """Devuelve la línea 'R,...' si este byte cierra un tiro; si no, None."""
        if not self.pkt and b != 0xFF:
            return None
        self.pkt.append(b)
        if len(self.pkt) < 8:
            return None
        p, self.pkt = bytes(self.pkt), bytearray()
        x = 0
        for v in p[1:7]:
            x ^= v
        if x != p[7]:
            self.malos += 1
            return None
        t0 = time.perf_counter()
        r = self._cuadro(tuple(p[1:7]))
        if r is None:
            return None
        feat, prob = r
        us = int((time.perf_counter() - t0) * 1e6)
        return "R," + ",".join(str(v) for v in [prob] + feat + [us])

    def _cuadro(self, f):
        t = len(self.frames)
        self.frames.append(f)
        if len(self.frames) > ref.W:                     # solo hace falta la ventana
            self.frames.pop(0)
            t = len(self.frames) - 1
        elbow, knee, torso, wrist, bx, by = f
        sep = by - wrist
        out = None
        if self.estado == "IDLE":
            if self.prev_sep <= ref.THR and sep > ref.THR:
                v = self.frames[max(0, t - ref.W + 1):t + 1]
                self.snap = (min(x[0] for x in v), elbow, min(x[1] for x in v), torso, wrist)
                self.org, self.n_post, self.estado = (bx, by), 0, "COLLECT"
        elif self.estado == "COLLECT":
            self.n_post += 1
            if self.n_post == ref.POST:
                dx, dy = bx - self.org[0], by - self.org[1]
                s = self.snap
                feat = [s[0], s[1], s[2], s[3], s[4], ref.angle_deg(dy, dx), ref.sat128(dx), ref.sat128(dy)]
                out = (feat, ref.infer(feat, self.m))
                self.estado = "REARM"
        elif sep <= ref.THR:
            self.estado = "IDLE"
        self.prev_sep = sep
        return out


def compilar_host():
    cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not cc:
        raise SystemExit("No hay compilador de C; usa --motor python.")
    nuevo = not os.path.exists(HOST_BIN) or any(
        os.path.getmtime(f) > os.path.getmtime(HOST_BIN) for f in (HOST_C, CORE_C))
    if nuevo:
        subprocess.check_call([cc, "-O2", "-o", HOST_BIN, HOST_C, CORE_C])
    return HOST_BIN


class MotorC:
    """Envuelve host_serial: bytes por stdin, líneas por stdout (en otro hilo)."""

    def __init__(self, al_responder):
        self.p = subprocess.Popen([compilar_host()], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  bufsize=0)
        self.hilo = threading.Thread(target=self._leer, args=(al_responder,), daemon=True)
        self.hilo.start()

    def _leer(self, al_responder):
        for linea in iter(self.p.stdout.readline, b""):
            al_responder(linea.decode().strip())

    def enviar(self, datos):
        self.p.stdin.write(datos)

    def cerrar(self):
        try:
            self.p.stdin.close()
        except OSError:
            pass
        self.p.wait(timeout=2)
        self.hilo.join(timeout=1)
        self.p.stdout.close()


class MotorPython:
    def __init__(self, al_responder):
        self.n = NucleoPython()
        self.al_responder = al_responder

    def enviar(self, datos):
        for b in datos:
            r = self.n.byte(b)
            if r:
                self.al_responder(r)

    def cerrar(self):
        pass


def abrir_pty(enlace=ENLACE_FIJO):
    """Crea el par pty. Devuelve (fd_lado_arduino, ruta_lado_pc, fd_pc_abierto)."""
    import pty
    import tty
    maestro, esclavo = pty.openpty()
    tty.setraw(maestro)
    tty.setraw(esclavo)
    ruta = os.ttyname(esclavo)
    if enlace:
        try:
            if os.path.islink(enlace) or os.path.exists(enlace):
                os.remove(enlace)
            os.symlink(ruta, enlace)
        except OSError:
            enlace = None
    return maestro, (enlace or ruta), esclavo


def servir(fd, motor_nombre="c", parar=None, avisar=print):
    """Bucle principal: lo que llega por fd va al motor; las respuestas vuelven por fd."""
    lock = threading.Lock()

    def responder(linea):
        with lock:
            os.write(fd, (linea + "\r\n").encode())
        avisar("  ->", linea)

    motor = MotorC(responder) if motor_nombre == "c" else MotorPython(responder)
    import select
    try:
        while parar is None or not parar.is_set():
            r, _, _ = select.select([fd], [], [], 0.2)
            if not r:
                continue
            try:
                datos = os.read(fd, 4096)
            except OSError:
                time.sleep(0.05)                       # el otro extremo se cerró; esperar
                continue
            if datos:
                motor.enviar(datos)
    finally:
        motor.cerrar()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Arduino virtual (núcleo HoopSense sobre un puerto serial virtual)")
    ap.add_argument("--motor", choices=["c", "python"], default="c")
    ap.add_argument("--enlace", default=None, help="extremo ya creado con socat (en vez de crear un pty)")
    ap.add_argument("--link", default=ENLACE_FIJO, help="enlace fijo al puerto creado (vacío = no crear)")
    a = ap.parse_args(argv)
    if os.name == "nt":
        raise SystemExit("En Windows no hay puertos virtuales pty; usa el Arduino real (--port COM3).")
    if a.enlace:
        import tty
        fd = os.open(a.enlace, os.O_RDWR | os.O_NOCTTY)
        tty.setraw(fd)
        print(f"Arduino virtual escuchando en {a.enlace} (motor {a.motor}).")
    else:
        fd, ruta, _esclavo = abrir_pty(a.link or None)
        print(f"Arduino virtual listo (motor {a.motor}). Conecta el puente a:\n    --port {ruta}")
    print("Ctrl+C para salir.")
    try:
        servir(fd, a.motor)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
