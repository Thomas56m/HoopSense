"""Puente en vivo para el demo: cámara (o video) -> MediaPipe + YOLOv8 -> paquetes de 8 bytes
por serial -> el Arduino responde R,prob,f0..f7,us -> pantalla, CSV y tablero.

Windows (Angel, placa real):
    python pc\\vision_stream.py --port COM3                       (cámara 0: Iriun/Camo/webcam)
    python pc\\vision_stream.py --port COM3 --camara 1 --tirador S02
macOS/Linux sin placa (Arduino virtual):
    python pc/arduino_virtual.py                                  (terminal 1)
    python pc/vision_stream.py --port /tmp/hoopsense_arduino --video dataset/raw/S01_serie01.mov
Sin serial (solo ver paquetes):  --sin-serial

Calibración: con --video se calibra sola con los primeros 2 s (de pie y quieto). Con cámara,
quedarse quieto de cuerpo entero y pulsar c. Se guarda en dataset/logs/calibracion.json y
--calibracion la reutiliza (el mismo JSON sirve para vision_extract.py --calibracion).

Teclas: c calibrar | d cambiar brazo | q salir.

Además de mostrar cada tiro:
  - compara cada respuesta con hoopsense_ref en el PC (mismos paquetes): "OK" o "DIFIERE";
  - escribe dataset/logs/live_resp.csv (todas las respuestas, con hora);
  - escribe dataset/features/<tirador>_live<fecha>_tiros.csv, que el tablero
    (dashboard/app.py) lee al recargar; abre http://127.0.0.1:8080/?auto=3 para que se recargue solo;
  - guarda los paquetes enviados en dataset/packets/live_<fecha>.bin (para compare_run.py).
"""
import argparse
import csv
import datetime
import json
import math
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import hoopsense_ref as ref              # noqa: E402
import vision_extract as VE              # noqa: E402
from sim import to_packet                # noqa: E402

CARACT = ["codo_carga", "codo_salida", "rodilla_min", "tronco", "muneca", "angulo_salida", "vel_x", "vel_y"]
CAMPOS_TIROS = ["tiro", "cuadro_salida", "seg", *CARACT, "prob", "resultado", "posicion",
                "pct_esqueleto", "pct_balon_post", "avisos"]


# ---------------------------------------------------------------- piezas puras (probadas)

class Calibrador:
    """Junta (tobillos - nariz), altura de tobillos y x de los pies durante la calibración."""

    def __init__(self, espejo=False, inicio=0):
        self.espejo, self.inicio = espejo, inicio
        self.alturas, self.pisos, self.xs = [], [], []

    def agregar(self, pts, W):
        if pts is None:
            return
        ty = (pts[VE.TOB_I][1] + pts[VE.TOB_D][1]) / 2
        tx = (pts[VE.TOB_I][0] + pts[VE.TOB_D][0]) / 2
        self.alturas.append(ty - pts[VE.NARIZ][1])
        self.pisos.append(ty)
        self.xs.append(W - tx if self.espejo else tx)

    def n(self):
        return len(self.alturas)

    def resultado(self, minimo=10):
        if len(self.alturas) < minimo:
            return None
        H = statistics.median(self.alturas)
        if H <= 0:
            return None
        return VE.Calibracion(H, statistics.median(self.pisos), statistics.median(self.xs))

    def variacion(self):
        if len(self.alturas) < 2:
            return 0.0
        return statistics.pstdev(self.alturas) / statistics.median(self.alturas) * 100


def caja_cara(pts, alto, ancho):
    """Recuadro de la cara (puntos 0 a 10 de MediaPipe: nariz, ojos, orejas y boca), con margen."""
    xs = [pts[k][0] for k in range(11)]
    ys = [pts[k][1] for k in range(11)]
    lado = max(max(xs) - min(xs), max(ys) - min(ys), 20.0)
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    m = 0.9 * lado + 10
    x0, x1 = max(0, int(cx - m)), min(ancho, int(cx + m))
    y0, y1 = max(0, int(cy - 1.2 * m)), min(alto, int(cy + m))
    return (x0, y0, x1, y1) if x1 - x0 > 2 and y1 - y0 > 2 else None


def difuminar(img, caja):
    """Difumina la caja en la imagen que se muestra; los paquetes ya salieron sin tocar."""
    import cv2
    if caja is None:
        return
    x0, y0, x1, y1 = caja
    k = max(15, ((x1 - x0) // 3) | 1)
    img[y0:y1, x0:x1] = cv2.GaussianBlur(img[y0:y1, x0:x1], (k, k), 0)


def cal_a_dict(cal, espejo, tam=None):
    """Mismo formato que vision_extract --calibrar-solo (con tam=(ancho, alto) se puede reutilizar
    con el aro al otro lado y se comprueba que el video tenga la misma resolución)."""
    return VE.cal_a_json(cal, espejo, tam)


def cal_de_dict(d):
    return VE.Calibracion(d["H"], d["piso_y"], d["x0"])


class Medidor:
    """Un cuadro -> los 6 valores del paquete. Mismas fórmulas que vision_extract.py."""

    def __init__(self, cal, lado="derecho", espejo=False):
        self.cal, self.L, self.espejo = cal, VE.LADOS[lado], espejo
        self.rastreador = VE.RastreadorBalon()
        self.ultimo = dict(elbow=180, knee=180, torso=VE.CENTRO, wrist=0, mx=None, my=None)
        self.ultimo_bx = VE.CENTRO
        self.balon = None

    def cambiar_lado(self, lado):
        self.L = VE.LADOS[lado]

    def paso(self, pts, dets, W):
        L, cal = self.L, self.cal
        X = (lambda x: W - x) if self.espejo else (lambda x: x)
        if pts is not None:
            sh = ((X(pts[11][0]) + X(pts[12][0])) / 2, (pts[11][1] + pts[12][1]) / 2)
            hp = ((X(pts[23][0]) + X(pts[24][0])) / 2, (pts[23][1] + pts[24][1]) / 2)
            self.ultimo = dict(
                elbow=VE.angulo(pts[L["hombro"]], pts[L["codo"]], pts[L["muneca"]]),
                knee=VE.angulo(pts[L["cadera"]], pts[L["rodilla"]], pts[L["tobillo"]]),
                torso=VE.CENTRO + math.degrees(math.atan2(sh[0] - hp[0], hp[1] - sh[1])),
                wrist=cal.altura(pts[L["muneca"]][1]),
                mx=pts[L["muneca"]][0], my=pts[L["muneca"]][1])
        u = self.ultimo
        ancla = (u["mx"], u["my"]) if u["mx"] is not None else None
        self.balon = self.rastreador.actualizar(dets, ancla, cal.H)
        if self.balon is not None:
            bx, by = cal.horiz(X(self.balon[0])), cal.altura(self.balon[1])
            self.ultimo_bx = bx
        else:
            bx, by = self.ultimo_bx, u["wrist"]
        return (VE.u8(u["elbow"]), VE.u8(u["knee"]), VE.u8(u["torso"]),
                VE.u8(u["wrist"]), VE.u8(bx), VE.u8(by))


class LectorLineas:
    """Junta bytes que llegan en pedazos y devuelve líneas completas."""

    def __init__(self):
        self.buf = b""

    def alimentar(self, datos):
        self.buf += datos
        out = []
        while b"\n" in self.buf:
            linea, self.buf = self.buf.split(b"\n", 1)
            out.append(linea.decode(errors="ignore").strip())
        return out


def parsear_respuesta(linea):
    """'R,73,82,...,141,912' -> {'prob': 73, 'feat': [...8], 'us': 912}; None si no es una respuesta."""
    p = linea.strip().split(",")
    if len(p) != 11 or p[0] != "R":
        return None
    try:
        v = [int(x) for x in p[1:]]
    except ValueError:
        return None
    return {"prob": v[0], "feat": v[1:9], "us": v[9]}


class Verificador:
    """Corre hoopsense_ref con los mismos paquetes y compara cada respuesta del Arduino."""

    def __init__(self, modelo):
        self.nucleo = VE.NucleoEnLinea(modelo)
        self.esperados = []
        self.ok = self.mal = 0

    def cuadro(self, vals, n):
        ev = self.nucleo.alimentar(vals)
        if ev and ev[0] == "resultado":
            self.esperados.append({"cuadro": n, "feat": ev[2], "prob": ev[3]})

    def comparar(self, r):
        if not self.esperados:
            self.mal += 1
            return False, None
        e = self.esperados.pop(0)
        igual = e["feat"] == r["feat"] and (e["prob"] is None or e["prob"] == r["prob"])
        if igual:
            self.ok += 1
        else:
            self.mal += 1
        return igual, e


class RegistroEnVivo:
    """CSV crudo de respuestas y CSV de tiros con el formato que lee el tablero."""

    def __init__(self, ruta_log, ruta_tiros):
        self.ruta_log, self.ruta_tiros = ruta_log, ruta_tiros
        # copia con solo las líneas R,... (la leen compare_run.py y analizar_latencia.py)
        self.ruta_r = (os.path.splitext(ruta_log)[0] + "_R.csv") if ruta_log else None
        self.n = 0
        for r in (ruta_log, ruta_tiros):
            if r:
                os.makedirs(os.path.dirname(r) or ".", exist_ok=True)
        if ruta_log and not os.path.exists(ruta_log):
            with open(ruta_log, "w", newline="") as f:
                csv.writer(f).writerow(["hora", "cuadro", "prob", *[f"f{i}" for i in range(8)], "us",
                                        "coincide_ref"])
        if ruta_tiros:
            with open(ruta_tiros, "w", newline="") as f:
                csv.writer(f).writerow(CAMPOS_TIROS)

    def agregar(self, r, cuadro, coincide, cuadro_salida=None):
        self.n += 1
        hora = datetime.datetime.now().isoformat(timespec="milliseconds")
        if self.ruta_r:
            with open(self.ruta_r, "a") as f:
                f.write("R," + ",".join(str(v) for v in [r["prob"], *r["feat"], r["us"]]) + "\n")
        if self.ruta_log:
            with open(self.ruta_log, "a", newline="") as f:
                csv.writer(f).writerow([hora, cuadro, r["prob"], *r["feat"], r["us"],
                                        "" if coincide is None else int(coincide)])
        if self.ruta_tiros:
            cs = cuadro_salida if cuadro_salida is not None else max(0, cuadro - ref.POST)
            with open(self.ruta_tiros, "a", newline="") as f:
                csv.writer(f).writerow([self.n, cs, round(cs / VE.FPS_OUT, 2), *r["feat"], r["prob"], "",
                                        "en_vivo", "", "", ""])


class Ritmo:
    """Reproduce un video a 30 cuadros/s reales (el Arduino espera ese ritmo)."""

    def __init__(self, fps=VE.FPS_OUT, reloj=time.monotonic, dormir=time.sleep):
        self.dt, self.reloj, self.dormir = 1.0 / fps, reloj, dormir
        self.t0 = None

    def esperar(self, n):
        if self.t0 is None:
            self.t0 = self.reloj()
        falta = self.t0 + n * self.dt - self.reloj()
        if falta > 0:
            self.dormir(falta)
        return falta


# ---------------------------------------------------------------- serial

def abrir_serial(puerto, espera_reinicio=None):
    import serial
    import ports
    dev = ports.resolver(puerto)
    ser = serial.Serial(dev, 115200, timeout=0, write_timeout=1)
    virtual = "ttys" in dev or "/pts/" in dev or dev.startswith("/tmp/")
    espera = (0 if virtual else 2.0) if espera_reinicio is None else espera_reinicio
    if espera:
        print(f"Esperando {espera:.0f} s a que el Arduino se reinicie...")
        time.sleep(espera)
    ser.reset_input_buffer()
    print(f"Serial abierto: {dev}")
    return ser


# ---------------------------------------------------------------- principal

def abrir_fuente(a):
    import cv2
    if a.video:
        cap = cv2.VideoCapture(a.video)
        if not cap.isOpened():
            raise SystemExit(f"No pude abrir {a.video}")
        fps = cap.get(cv2.CAP_PROP_FPS) or VE.FPS_OUT
        return cap, VE.leer_30fps(cap, fps), True
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else (
        cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    cap = cv2.VideoCapture(a.camara, backend)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        raise SystemExit(f"No pude abrir la cámara {a.camara} (prueba --camara 1, 2...)")

    def gen():
        n = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            yield n, fr
            n += 1
    return cap, gen(), False


def main(argv=None):
    hoy = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    ap = argparse.ArgumentParser(description="Puente en vivo cámara -> Arduino")
    ap.add_argument("--port", default="auto", help="COM3, /dev/cu.usbserial..., /tmp/hoopsense_arduino o auto")
    ap.add_argument("--sin-serial", action="store_true", help="no abre puerto; solo procesa y verifica en el PC")
    ap.add_argument("--video", default=None, help="usar un video en vez de la cámara")
    ap.add_argument("--camara", type=int, default=0)
    ap.add_argument("--rapido", action="store_true", help="con --video: no esperar el ritmo de 30 fps")
    ap.add_argument("--lado", choices=list(VE.LADOS), default="derecho")
    ap.add_argument("--aro", choices=["derecha", "izquierda"], default="derecha")
    ap.add_argument("--pose-modelo", default=os.path.join(HERE, "models", "pose_landmarker_lite.task"))
    ap.add_argument("--yolo-modelo", default=os.path.join(HERE, "models", "yolov8n.pt"),
                    help="en vivo conviene yolov8n por velocidad")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--dispositivo", default="auto")
    ap.add_argument("--calib-dur", type=float, default=2.0)
    ap.add_argument("--calibracion", default=None, help="JSON de una calibración anterior")
    ap.add_argument("--tirador", default="LIVE", help="código del jugador para el tablero (p. ej. S01)")
    ap.add_argument("--datos", default=os.path.join(ROOT, "dataset"), help="carpeta dataset/ donde escribir")
    ap.add_argument("--log", default=None, help="por defecto <datos>/logs/live_resp.csv")
    ap.add_argument("--sin-tablero", action="store_true", help="no escribir dataset/features/*_live*_tiros.csv")
    ap.add_argument("--sin-ventana", action="store_true")
    ap.add_argument("--ver-cara", action="store_true",
                    help="no difuminar la cara en la ventana (por defecto se difumina)")
    a = ap.parse_args(argv)

    import cv2
    import mediapipe as mp
    from ultralytics import YOLO

    espejo = a.aro == "izquierda"
    lado = a.lado
    dispositivo = VE.elegir_dispositivo(a.dispositivo)
    print(f"MediaPipe {mp.__version__} | {os.path.basename(a.yolo_modelo)} en {dispositivo} | brazo {lado}")
    det_pose = VE.crear_detector_pose(a.pose_modelo)
    yolo = YOLO(a.yolo_modelo)
    ser = None if a.sin_serial else abrir_serial(a.port)
    try:
        modelo = ref.load_model()
        if ref.aviso_escala(modelo):
            print(ref.aviso_escala(modelo))
    except Exception:
        modelo = None
    verif = Verificador(modelo)
    a.log = a.log or os.path.join(a.datos, "logs", "live_resp.csv")
    ruta_tiros = None if a.sin_tablero else os.path.join(
        a.datos, "features", f"{a.tirador}_live{hoy}_tiros.csv")
    registro = RegistroEnVivo(a.log, ruta_tiros)
    ruta_bin = os.path.join(a.datos, "packets", f"live_{hoy}.bin")
    os.makedirs(os.path.dirname(ruta_bin), exist_ok=True)
    fbin = open(ruta_bin, "wb")
    ruta_cal = os.path.join(a.datos, "logs", "calibracion.json")
    os.makedirs(os.path.dirname(ruta_cal), exist_ok=True)

    cal = None
    if a.calibracion:
        with open(a.calibracion) as f:
            cal = cal_de_dict(json.load(f))
        print(f"Calibración cargada: altura {cal.H:.0f} px")
    calibrador = Calibrador(espejo, inicio=0) if a.video and cal is None else None
    calib_hasta = int(a.calib_dur * VE.FPS_OUT)
    medidor = Medidor(cal, lado, espejo) if cal else None
    lector = LectorLineas()
    ritmo = Ritmo()
    cap, cuadros, es_video = abrir_fuente(a)

    enviados, t0, aviso, aviso_hasta, mensaje_hasta = 0, time.monotonic(), None, -1, 10 ** 9
    cara = None                          # último recuadro de la cara, por si se pierde la pose
    mensaje = "Calibrando con el inicio del video..." if calibrador else (
        "" if cal else "Quieto de cuerpo entero y pulsa c para calibrar")
    try:
        for n, fr in cuadros:
            if es_video and not a.rapido:
                ritmo.esperar(n)
            W = fr.shape[1]
            pts = VE.detectar_pose(det_pose, fr, n)

            # ---- calibración
            if calibrador is not None:
                calibrador.agregar(pts, W)
                restante = calib_hasta - (n - calibrador.inicio)
                if restante <= 0:
                    c = calibrador.resultado()
                    if c is None:
                        mensaje = "Calibración fallida: no se vio el cuerpo. Pulsa c otra vez."
                    else:
                        cal = c
                        medidor = Medidor(cal, lado, espejo)
                        with open(ruta_cal, "w") as f:
                            json.dump(cal_a_dict(cal, espejo, (W, fr.shape[0])), f)
                        mensaje = f"Calibrado: {cal.H:.0f} px (variación {calibrador.variacion():.1f} %)"
                        mensaje_hasta = n + 90
                        print(mensaje)
                    calibrador = None
                else:
                    mensaje = f"Calibrando, quieto... {restante / VE.FPS_OUT:.1f} s"

            # ---- cuadro -> paquete -> serial
            vals = None
            if medidor is not None and calibrador is None:
                dets = VE.detectar_balones(yolo, fr, a.imgsz, a.conf, dispositivo)
                vals = medidor.paso(pts, dets, W)
                pkt = to_packet(vals)
                fbin.write(pkt)
                if ser is not None:
                    ser.write(pkt)
                verif.cuadro(vals, enviados)
                enviados += 1

            # ---- respuestas del Arduino
            if ser is not None:
                datos = ser.read(ser.in_waiting or 0)
                lineas = lector.alimentar(datos) if datos else []
            else:
                lineas = []
                if verif.esperados:                      # sin placa: la referencia hace de Arduino
                    e = verif.esperados[0]
                    lineas = ["R," + ",".join(map(str, [e["prob"] or 0, *e["feat"], 0]))]
            for linea in lineas:
                r = parsear_respuesta(linea)
                if r is None:
                    continue
                igual, e = verif.comparar(r)
                registro.agregar(r, enviados, igual, e["cuadro"] - ref.POST if e else None)
                txt = (f"Tiro {registro.n}: prob {r['prob']}%  ({r['us']} us)  "
                       f"{'OK' if igual else 'DIFIERE de la referencia'}")
                print("  " + txt + "   " + linea)
                aviso, aviso_hasta = (txt, VE.AMARILLO if igual else VE.ROJO), n + 60

            # ---- ventana
            if not a.sin_ventana:
                if not a.ver_cara:
                    if pts is not None:
                        cara = caja_cara(pts, fr.shape[0], fr.shape[1])
                    difuminar(fr, cara)
                fps = (n + 1) / max(1e-6, time.monotonic() - t0)
                if cal is not None and vals is not None:
                    VE.dibujar(fr, pts, medidor.L, medidor.balon, cal, vals, n,
                               f"EN VIVO {fps:.0f} fps", aviso if n <= aviso_hasta else None)
                VE.texto(fr, mensaje or f"enviados {enviados}  tiros {registro.n}  "
                         f"ref OK {verif.ok}/{verif.ok + verif.mal}", 20, fr.shape[0] - 50, VE.AMARILLO)
                VE.texto(fr, "c calibrar | d brazo | q salir", 20, fr.shape[0] - 15, VE.BLANCO, 0.6, 1)
                vista = cv2.resize(fr, None, fx=0.6, fy=0.6) if fr.shape[1] > 1400 else fr
                cv2.imshow("HoopSense en vivo", vista)
                tecla = cv2.waitKey(1) & 0xFF
                if tecla == ord("q"):
                    break
                if tecla == ord("c"):
                    calibrador = Calibrador(espejo, inicio=n)
                    medidor, mensaje_hasta = None, 10 ** 9
                if tecla == ord("d"):
                    lado = "izquierdo" if lado == "derecho" else "derecho"
                    if medidor:
                        medidor.cambiar_lado(lado)
            if n >= mensaje_hasta:
                mensaje, mensaje_hasta = "", 10 ** 9
        # últimas respuestas
        if ser is not None:
            fin = time.monotonic() + 1.0
            while time.monotonic() < fin:
                for linea in lector.alimentar(ser.read(ser.in_waiting or 0) or b""):
                    r = parsear_respuesta(linea)
                    if r:
                        igual, e = verif.comparar(r)
                        registro.agregar(r, enviados, igual, e["cuadro"] - ref.POST if e else None)
                        print(f"  Tiro {registro.n}: prob {r['prob']}%   {linea}")
                time.sleep(0.05)
    finally:
        cap.release()
        fbin.close()
        if ser is not None:
            ser.close()
        if not a.sin_ventana:
            cv2.destroyAllWindows()

    print(f"\nCuadros enviados: {enviados} | tiros respondidos: {registro.n} | "
          f"coinciden con hoopsense_ref: {verif.ok}/{verif.ok + verif.mal}")
    if verif.esperados:
        print(f"  AVISO: {len(verif.esperados)} tiros que la referencia esperaba no tuvieron respuesta.")
    print(f"Paquetes: {ruta_bin}  ->  python pc/compare_run.py {ruta_bin} {registro.ruta_r}")
    if ruta_tiros:
        print(f"Tablero: {ruta_tiros}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
