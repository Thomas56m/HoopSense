"""vision_extract.py  (HoopSense, lado Mac: visión offline)

Lee un video del iPhone, lo baja a 30 cuadros por segundo, saca el esqueleto con
MediaPipe (Tasks API, igual que vision_live.py), sigue el balón con YOLOv8 y escribe:

  dataset/packets/<nombre>.bin            paquetes de 8 bytes por cuadro (lo que recibe el Arduino)
  dataset/features/<nombre>_cuadros.csv   valores de cada cuadro, para depurar
  dataset/features/<nombre>_tiros.csv     las 8 características de cada tiro + etiqueta del CSV
  dataset/control/<nombre>_control.mp4    video de control (esqueleto verde + caja del balón)

Uso, desde la raíz del repo:
  python pc/vision_extract.py dataset/raw/S01_serie01.mov
  python pc/vision_extract.py dataset/raw/S01_serie01.mov --lado izquierdo --aro izquierda
  python pc/vision_extract.py dataset/raw/S01_serie01.mov --conf 0.08 --imgsz 960

Paquete (igual que sim.to_packet y hoopsense_core.c):
  0xFF | codo | rodilla | tronco(128+°) | muñeca | balón x | balón y | XOR bytes 1..6

Unidades:
  codo, rodilla    grados (0-180)
  tronco           128 + inclinación en grados (positivo = hacia el aro)
  muñeca, balón y  altura sobre el piso en 1/128 de la altura del jugador
  balón x          128 + distancia horizontal desde los pies (calibración), mismo 1/128,
                   positivo hacia el aro
  La "altura del jugador" es la mediana de (tobillos - nariz) en los primeros 2 s, quieto.
  El piso es la mediana de la altura de los tobillos en esos mismos 2 s (cámara fija).

El script es multiplataforma (Mac y Windows) y no abre ningún puerto serial.
"""
import argparse
import csv
import math
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hoopsense_ref as ref          # misma lógica de salida y características que el Arduino
from sim import to_packet            # mismo formato de paquete que ya usa Windows

FPS_OUT = 30
CLASE_BALON = 32                     # "sports ball" en COCO
UNIDAD = 128

LADOS = {
    "derecho":   dict(hombro=12, codo=14, muneca=16, cadera=24, rodilla=26, tobillo=28),
    "izquierdo": dict(hombro=11, codo=13, muneca=15, cadera=23, rodilla=25, tobillo=27),
}
UNIONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
           (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
           (24, 26), (26, 28)]
NARIZ, TOB_I, TOB_D = 0, 27, 28

VERDE = (0, 255, 0)
NARANJA = (0, 165, 255)
AMARILLO = (0, 255, 255)
ROJO = (0, 0, 255)
BLANCO = (255, 255, 255)
GRIS = (160, 160, 160)


# ---------------------------------------------------------------- geometría

def angulo(a, b, c):
    """Ángulo en b (grados) entre los segmentos b-a y b-c."""
    bax, bay = a[0] - b[0], a[1] - b[1]
    bcx, bcy = c[0] - b[0], c[1] - b[1]
    n = math.hypot(bax, bay) * math.hypot(bcx, bcy) + 1e-9
    cos = (bax * bcx + bay * bcy) / n
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def u8(v):
    """Redondea y satura a 0..254 (255 está reservado para la cabecera)."""
    return max(0, min(254, int(round(v))))


# ---------------------------------------------------------------- lectura a 30 fps

def leer_30fps(cap, fps_src, hasta_s=None):
    """Genera (n, cuadro) a 30 fps. Con 60 fps toma uno de cada dos; con 30 los toma todos."""
    paso = max(1.0, fps_src / FPS_OUT)
    siguiente, i, n = 0.0, 0, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i + 1e-6 >= siguiente:
            if hasta_s is not None and n >= hasta_s * FPS_OUT:
                break
            yield n, fr
            n += 1
            siguiente += paso
        i += 1


# ---------------------------------------------------------------- MediaPipe

def crear_detector_pose(modelo):
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    opciones = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(modelo)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1)
    return vision.PoseLandmarker.create_from_options(opciones)


def detectar_pose(detector, frame_bgr, n):
    import cv2
    import mediapipe as mp
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = detector.detect_for_video(imagen, n * 1000 // FPS_OUT)   # ms, siempre creciente
    if not res.pose_landmarks:
        return None
    h, w = frame_bgr.shape[:2]
    return [(p.x * w, p.y * h) for p in res.pose_landmarks[0]]


# ---------------------------------------------------------------- calibración

class Calibracion:
    def __init__(self, H, piso_y, x0):
        self.H = H            # px que equivalen a 128 unidades
        self.piso_y = piso_y  # y del piso (tobillos de pie)
        self.x0 = x0          # x de los pies, ya en coordenadas espejadas si el aro está a la izquierda

    def altura(self, y_px):
        return (self.piso_y - y_px) / self.H * UNIDAD

    def horiz(self, x_esp):
        return UNIDAD + (x_esp - self.x0) / self.H * UNIDAD

    def y_de_altura(self, u):
        return self.piso_y - u * self.H / UNIDAD


def calibrar(video, modelo_pose, ini_s, dur_s, espejo):
    """Mide la altura nariz-tobillos con un detector aparte en los segundos [ini, ini+dur)."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or FPS_OUT
    det = crear_detector_pose(modelo_pose)
    alturas, pisos, xs = [], [], []
    W = None
    for n, fr in leer_30fps(cap, fps_src, hasta_s=ini_s + dur_s):
        W = fr.shape[1]
        pts = detectar_pose(det, fr, n)
        if n < ini_s * FPS_OUT or pts is None:
            continue
        tob_y = (pts[TOB_I][1] + pts[TOB_D][1]) / 2
        tob_x = (pts[TOB_I][0] + pts[TOB_D][0]) / 2
        alturas.append(tob_y - pts[NARIZ][1])
        pisos.append(tob_y)
        xs.append(W - tob_x if espejo else tob_x)
    cap.release()
    det.close()
    if len(alturas) < 10:
        raise SystemExit(f"Calibración fallida: solo {len(alturas)} cuadros con esqueleto en los "
                         f"primeros {dur_s} s. Revisa que se vea el cuerpo completo al inicio.")
    H = statistics.median(alturas)
    var = statistics.pstdev(alturas) / H * 100
    print(f"Calibración: {len(alturas)} cuadros, altura {H:.0f} px (variación {var:.1f} %)")
    if var > 4:
        print("  AVISO: la altura varía más de 4 % en la calibración; ¿estabas quieto?")
    return Calibracion(H, statistics.median(pisos), statistics.median(xs))


# ---------------------------------------------------------------- balón

class RastreadorBalon:
    """Elige, entre las detecciones de YOLO, la que sigue el recorrido del balón.

    - Si ya lo venía siguiendo: la detección más cercana a la posición predicha
      (velocidad constante), dentro de una ventana que crece con la velocidad.
    - Si no: la detección más cercana a la muñeca de tiro.
    - Si falta en un cuadro: predice hasta `max_hueco` cuadros y luego lo da por perdido.
    """

    def __init__(self, max_hueco=4):
        self.pos = None      # (cx, cy) última detección real
        self.tam = None      # (w, h)
        self.vel = (0.0, 0.0)
        self.hueco = 0
        self.max_hueco = max_hueco

    def actualizar(self, dets, ancla, H):
        cands = [d for d in dets if 0.05 * H <= max(d[2], d[3]) <= 0.40 * H]
        elegido = None
        if self.pos is not None:
            k = self.hueco + 1
            px, py = self.pos[0] + self.vel[0] * k, self.pos[1] + self.vel[1] * k
            # ~1 diámetro de balón + media velocidad: deja pasar el arranque del tiro desde la mano
            rapido = math.hypot(*self.vel) > 0.05 * H
            ventana = 0.20 * H + 0.5 * math.hypot(*self.vel) * k
            mejor = None
            for d in cands:
                dist = math.hypot(d[0] - px, d[1] - py)
                # en vuelo, el balón no puede cambiar de velocidad de golpe (descarta la cabeza, etc.)
                if rapido and dist > 0.12 * H * k:
                    continue
                if dist <= ventana and (mejor is None or dist < mejor[0]):
                    mejor = (dist, d)
            if mejor:
                elegido = mejor[1]
                self.vel = ((elegido[0] - self.pos[0]) / k, (elegido[1] - self.pos[1]) / k)
        else:
            mejor = None
            for d in cands:
                dist = math.hypot(d[0] - ancla[0], d[1] - ancla[1]) if ancla else -d[4]
                if ancla and dist > 0.6 * H:
                    continue
                if mejor is None or dist < mejor[0]:
                    mejor = (dist, d)
            if mejor:
                elegido = mejor[1]
                self.vel = (0.0, 0.0)

        if elegido is not None:
            self.pos, self.tam, self.hueco = (elegido[0], elegido[1]), (elegido[2], elegido[3]), 0
            return elegido[0], elegido[1], elegido[2], elegido[3], "det"
        if self.pos is not None and self.hueco < self.max_hueco:
            self.hueco += 1
            k = self.hueco
            return (self.pos[0] + self.vel[0] * k, self.pos[1] + self.vel[1] * k,
                    self.tam[0], self.tam[1], "pred")
        self.pos, self.hueco, self.vel = None, 0, (0.0, 0.0)
        return None


def detectar_balones(modelo, frame, imgsz, conf, dispositivo):
    r = modelo.predict(frame, imgsz=imgsz, conf=conf, classes=[CLASE_BALON],
                       device=dispositivo, verbose=False)[0]
    out = []
    for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
        out.append(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, c))
    return out


def elegir_dispositivo(pedido):
    if pedido != "auto":
        return pedido
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "0"
    except Exception:
        pass
    return "cpu"


# ---------------------------------------------------------------- núcleo en línea

class NucleoEnLinea:
    """Lo mismo que hoopsense_ref.run, pero cuadro a cuadro, para marcar la salida en el video.
    Al final se compara contra ref.run para asegurar que no se separaron."""

    def __init__(self, modelo):
        self.modelo = modelo
        self.frames = []
        self.estado, self.prev_sep, self.n_post = "IDLE", 0, 0
        self.snap = self.org = None

    def alimentar(self, f):
        t = len(self.frames)
        self.frames.append(f)
        elbow, knee, torso, wrist, bx, by = f
        sep = by - wrist
        ev = None
        if self.estado == "IDLE":
            if self.prev_sep <= ref.THR and sep > ref.THR:
                lo = max(0, t - ref.W + 1)
                ventana = self.frames[lo:t + 1]
                self.snap = (min(x[0] for x in ventana), elbow,
                             min(x[1] for x in ventana), torso, wrist)
                self.org, self.n_post, self.estado = (bx, by), 0, "COLLECT"
                ev = ("salida", t)
        elif self.estado == "COLLECT":
            self.n_post += 1
            if self.n_post == ref.POST:
                dx, dy = bx - self.org[0], by - self.org[1]
                s = self.snap
                feat = [s[0], s[1], s[2], s[3], s[4],
                        ref.angle_deg(dy, dx), ref.sat128(dx), ref.sat128(dy)]
                prob = ref.infer(feat, self.modelo) if self.modelo else None
                self.estado = "REARM"
                ev = ("resultado", t, feat, prob)
        elif sep <= ref.THR:
            self.estado = "IDLE"
        self.prev_sep = sep
        return ev


# ---------------------------------------------------------------- dibujo

def texto(img, s, x, y, color=BLANCO, escala=0.8, grosor=2):
    import cv2
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), grosor + 3)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor)


def dibujar(img, pts, L, balon, cal, vals, n, estado, aviso):
    import cv2
    h, w = img.shape[:2]
    # piso y altura de calibración
    cv2.line(img, (0, int(cal.piso_y)), (w, int(cal.piso_y)), GRIS, 1)
    cv2.line(img, (0, int(cal.piso_y - cal.H)), (w, int(cal.piso_y - cal.H)), GRIS, 1)
    if pts is not None:
        for a, b in UNIONES:
            grosor = 5 if a in (L["hombro"], L["codo"]) and b in (L["codo"], L["muneca"]) else 3
            cv2.line(img, (int(pts[a][0]), int(pts[a][1])),
                     (int(pts[b][0]), int(pts[b][1])), VERDE, grosor)
        for k in (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
            cv2.circle(img, (int(pts[k][0]), int(pts[k][1])), 5, VERDE, -1)
        # umbral de salida: el balón tiene que pasar esta raya (muñeca + HS_SEP_THR)
        mx = int(pts[L["muneca"]][0])
        uy = int(cal.y_de_altura(vals[3] + ref.THR))
        cv2.line(img, (mx - 40, uy), (mx + 40, uy), ROJO, 2)
    if balon is not None:
        cx, cy, bw, bh, tipo = balon
        p1 = (int(cx - bw / 2), int(cy - bh / 2))
        p2 = (int(cx + bw / 2), int(cy + bh / 2))
        cv2.rectangle(img, p1, p2, NARANJA if tipo == "det" else AMARILLO, 3 if tipo == "det" else 1)
        if tipo == "pred":
            texto(img, "pred", p1[0], p1[1] - 6, AMARILLO, 0.6, 1)
    e, k, to, wr, bx, by = vals
    texto(img, f"cuadro {n}   t={n / FPS_OUT:.2f}s   {estado}", 20, 40)
    texto(img, f"codo {e}  rodilla {k}  tronco {to - 128:+d}  muneca {wr}", 20, 80)
    texto(img, f"balon x {bx}  y {by}  sep {by - wr:+d} (umbral {ref.THR})", 20, 120)
    if aviso:
        texto(img, aviso[0], 20, 175, aviso[1], 1.3, 3)


# ---------------------------------------------------------------- etiquetas y reporte

def leer_etiquetas(ruta):
    if not ruta.exists():
        print(f"AVISO: no encontré {ruta}; los tiros quedan sin etiqueta.")
        return []
    with open(ruta, newline="", encoding="utf-8-sig") as f:
        return [dict(r) for r in csv.DictReader(f)]


def avisos_rango(feat):
    a = []
    if not 90 <= feat[2] <= 140:
        a.append("rodilla_min")
    if not 150 <= feat[1] <= 180:
        a.append("codo_salida")
    if not 35 <= feat[5] <= 65:
        a.append("angulo_salida")
    return a


# ---------------------------------------------------------------- principal

def main():
    ap = argparse.ArgumentParser(description="HoopSense: video -> paquetes de 8 bytes + video de control")
    ap.add_argument("video", type=Path)
    ap.add_argument("--lado", choices=LADOS, default="derecho", help="brazo de tiro")
    ap.add_argument("--aro", choices=["derecha", "izquierda"], default="derecha",
                    help="hacia qué lado de la imagen está el aro")
    ap.add_argument("--pose-modelo", type=Path, default=HERE / "models" / "pose_landmarker_lite.task")
    ap.add_argument("--yolo-modelo", type=Path, default=HERE / "models" / "yolov8s.pt",
                    help="pesos de YOLOv8 (por defecto yolov8s, más preciso que yolov8n con desenfoque)")
    ap.add_argument("--imgsz", type=int, default=640, help="tamaño de entrada de YOLO")
    ap.add_argument("--conf", type=float, default=0.10,
                    help="confianza mínima de YOLO para la clase 32 (balón)")
    ap.add_argument("--dispositivo", default="auto", help="auto | mps | cpu | 0 (CUDA)")
    ap.add_argument("--calib-ini", type=float, default=0.0, help="segundo donde empieza la calibración")
    ap.add_argument("--calib-dur", type=float, default=2.0)
    ap.add_argument("--hasta", type=float, default=None, help="procesar solo los primeros N segundos")
    ap.add_argument("--escala-control", type=float, default=0.5, help="tamaño del video de control")
    ap.add_argument("--sin-control", action="store_true", help="no escribir el video de control")
    ap.add_argument("--dataset", type=Path, default=None, help="carpeta dataset/ (por defecto, la del video)")
    a = ap.parse_args()

    import cv2
    import mediapipe as mp
    from ultralytics import YOLO

    if not a.video.exists():
        raise SystemExit(f"No existe {a.video}")
    for m in (a.pose_modelo, a.yolo_modelo):
        if not m.exists():
            raise SystemExit(f"No existe el modelo {m} (ver instrucciones de instalación)")

    nombre = a.video.stem
    ds = a.dataset or a.video.resolve().parent.parent
    (ds / "packets").mkdir(parents=True, exist_ok=True)
    (ds / "features").mkdir(parents=True, exist_ok=True)
    (ds / "control").mkdir(parents=True, exist_ok=True)
    ruta_bin = ds / "packets" / f"{nombre}.bin"
    ruta_cuadros = ds / "features" / f"{nombre}_cuadros.csv"
    ruta_tiros = ds / "features" / f"{nombre}_tiros.csv"
    ruta_control = ds / "control" / f"{nombre}_control.mp4"
    etiquetas = leer_etiquetas(a.video.with_suffix(".csv"))

    espejo = a.aro == "izquierda"
    L = LADOS[a.lado]
    dispositivo = elegir_dispositivo(a.dispositivo)
    print(f"MediaPipe {mp.__version__} | YOLO {a.yolo_modelo.name} en {dispositivo} | "
          f"brazo {a.lado} | aro a la {a.aro}")

    cal = calibrar(a.video, a.pose_modelo, a.calib_ini, a.calib_dur, espejo)

    try:
        modelo_mlp = ref.load_model()
    except Exception as e:
        print(f"AVISO: no pude cargar model.json ({e}); no habrá probabilidad.")
        modelo_mlp = None

    cap = cv2.VideoCapture(str(a.video))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or FPS_OUT
    W0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(1.0, fps_src / FPS_OUT))
    print(f"Video {W0}x{H0} a {fps_src:.2f} fps -> {FPS_OUT} fps (~{total} cuadros)")

    det_pose = crear_detector_pose(a.pose_modelo)
    yolo = YOLO(str(a.yolo_modelo))
    rastreador = RastreadorBalon()
    nucleo = NucleoEnLinea(modelo_mlp)

    escritor = None
    ultimo = dict(elbow=180, knee=180, torso=128, wrist=0, mx=None, my=None)
    ultimo_bx = 128
    filas, tiros = [], []
    aviso, aviso_hasta = None, -1
    n_pose = n_balon = 0
    t0 = time.time()

    with open(ruta_bin, "wb") as fbin:
        for n, fr in leer_30fps(cap, fps_src, a.hasta):
            W = fr.shape[1]
            X = (lambda x: W - x) if espejo else (lambda x: x)

            # --- esqueleto
            pts = detectar_pose(det_pose, fr, n)
            if pts is not None:
                n_pose += 1
                sh = ((X(pts[11][0]) + X(pts[12][0])) / 2, (pts[11][1] + pts[12][1]) / 2)
                hp = ((X(pts[23][0]) + X(pts[24][0])) / 2, (pts[23][1] + pts[24][1]) / 2)
                ultimo = dict(
                    elbow=angulo(pts[L["hombro"]], pts[L["codo"]], pts[L["muneca"]]),
                    knee=angulo(pts[L["cadera"]], pts[L["rodilla"]], pts[L["tobillo"]]),
                    torso=UNIDAD + math.degrees(math.atan2(sh[0] - hp[0], hp[1] - sh[1])),
                    wrist=cal.altura(pts[L["muneca"]][1]),
                    mx=pts[L["muneca"]][0], my=pts[L["muneca"]][1])
            # sin esqueleto: se repite el último cuadro bueno

            # --- balón
            dets = detectar_balones(yolo, fr, a.imgsz, a.conf, dispositivo)
            ancla = (ultimo["mx"], ultimo["my"]) if ultimo["mx"] is not None else None
            balon = rastreador.actualizar(dets, ancla, cal.H)
            if balon is not None:
                if balon[4] == "det":
                    n_balon += 1
                bx = cal.horiz(X(balon[0]))
                by = cal.altura(balon[1])
                ultimo_bx = bx
            else:
                # sin balón: se pone a la altura de la muñeca (sep = 0), así nunca dispara una salida falsa
                bx, by = ultimo_bx, ultimo["wrist"]

            vals = (u8(ultimo["elbow"]), u8(ultimo["knee"]), u8(ultimo["torso"]),
                    u8(ultimo["wrist"]), u8(bx), u8(by))
            fbin.write(to_packet(vals))

            # --- núcleo (mismo que el Arduino) para marcar el video
            ev = nucleo.alimentar(vals)
            if ev and ev[0] == "salida":
                tiros.append(dict(cuadro_salida=ev[1]))
                aviso, aviso_hasta = (f"SALIDA tiro {len(tiros)}", ROJO), n + 20
                print(f"  salida tiro {len(tiros)} en el cuadro {n} ({n / FPS_OUT:.2f} s)")
            elif ev and ev[0] == "resultado":
                tiros[-1].update(feat=ev[2], prob=ev[3])
                k = len(tiros) - 1
                real = ""
                if k < len(etiquetas):
                    real = "  real: " + ("ENTRO" if str(etiquetas[k].get("resultado")) == "1" else "FALLO")
                p = "?" if ev[3] is None else f"{ev[3]}%"
                aviso, aviso_hasta = (f"tiro {k + 1}: prob {p}{real}", AMARILLO), n + 30

            filas.append(dict(cuadro=n, seg=round(n / FPS_OUT, 3),
                              esqueleto=int(pts is not None),
                              balon="" if balon is None else balon[4],
                              codo=vals[0], rodilla=vals[1], tronco=vals[2], muneca=vals[3],
                              balon_x=vals[4], balon_y=vals[5], sep=vals[5] - vals[3],
                              estado=nucleo.estado))

            # --- video de control
            if not a.sin_control:
                dibujar(fr, pts, L, balon, cal, vals, n, nucleo.estado,
                        aviso if n <= aviso_hasta else None)
                if a.escala_control != 1.0:
                    fr = cv2.resize(fr, None, fx=a.escala_control, fy=a.escala_control,
                                    interpolation=cv2.INTER_AREA)
                if escritor is None:
                    escritor = cv2.VideoWriter(str(ruta_control), cv2.VideoWriter_fourcc(*"mp4v"),
                                               FPS_OUT, (fr.shape[1], fr.shape[0]))
                escritor.write(fr)

            if n % 60 == 0 and n:
                v = n / (time.time() - t0)
                print(f"  cuadro {n}/{total}  {v:.1f} fps")

    cap.release()
    det_pose.close()
    if escritor is not None:
        escritor.release()
    dur = time.time() - t0
    n_tot = len(filas)
    if n_tot == 0:
        raise SystemExit("El video no entregó cuadros.")

    # --- comprobación: el núcleo en línea y la referencia tienen que dar lo mismo
    frames = [(f["codo"], f["rodilla"], f["tronco"], f["muneca"], f["balon_x"], f["balon_y"]) for f in filas]
    if modelo_mlp:
        r = ref.run(frames, modelo_mlp)
        hechos = [t for t in tiros if "feat" in t]
        assert len(r) == len(hechos) and all(x[0] == t["feat"] for x, t in zip(r, hechos)), \
            "El núcleo en línea no coincide con hoopsense_ref.run"

    # --- CSV por cuadro
    with open(ruta_cuadros, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)

    # --- CSV por tiro + reporte de los criterios de la guía
    campos = ["tiro", "cuadro_salida", "seg", "codo_carga", "codo_salida", "rodilla_min",
              "tronco", "muneca", "angulo_salida", "vel_x", "vel_y", "prob",
              "resultado", "posicion", "pct_esqueleto", "pct_balon_post", "avisos"]
    print()
    print(" tiro cuadro   seg  codoC codoS rodil tron  mun  ang   vx   vy  prob real  esq% bal%  avisos")
    with open(ruta_tiros, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        for k, t in enumerate(tiros):
            if "feat" not in t:
                continue
            s = t["cuadro_salida"]
            win = filas[max(0, s - ref.W + 1): s + ref.POST + 1]
            post = filas[s + 1: s + ref.POST + 1]
            pct_esq = 100 * sum(x["esqueleto"] for x in win) / max(1, len(win))
            pct_bal = 100 * sum(x["balon"] == "det" for x in post) / max(1, len(post))
            ft = t["feat"]
            et = etiquetas[k] if k < len(etiquetas) else {}
            av = avisos_rango(ft)
            if pct_esq < 95:
                av.append("esqueleto<95%")
            if pct_bal < 90:
                av.append("balon<90%")
            fila = dict(tiro=k + 1, cuadro_salida=s, seg=round(s / FPS_OUT, 2),
                        codo_carga=ft[0], codo_salida=ft[1], rodilla_min=ft[2],
                        tronco=ft[3], muneca=ft[4], angulo_salida=ft[5],
                        vel_x=ft[6], vel_y=ft[7], prob=t["prob"],
                        resultado=et.get("resultado", ""), posicion=et.get("posicion", ""),
                        pct_esqueleto=round(pct_esq), pct_balon_post=round(pct_bal),
                        avisos=" ".join(av))
            w.writerow(fila)
            print(f" {k + 1:4d} {s:6d} {s / FPS_OUT:5.1f}  {ft[0]:5d} {ft[1]:5d} {ft[2]:5d} "
                  f"{ft[3] - 128:+4d} {ft[4]:4d} {ft[5]:4d} {ft[6] - 128:+4d} {ft[7] - 128:+4d} "
                  f"{'' if t['prob'] is None else t['prob']:>5} {fila['resultado']:>4} "
                  f"{pct_esq:5.0f} {pct_bal:4.0f}  {fila['avisos']}")

    n_ok = sum("feat" in t for t in tiros)
    print()
    print(f"Cuadros: {n_tot} | esqueleto en {100 * n_pose / n_tot:.1f} % | "
          f"balón detectado en {100 * n_balon / n_tot:.1f} %")
    print(f"Tiros detectados: {n_ok} | etiquetas en el CSV: {len(etiquetas)}")
    if etiquetas and n_ok != len(etiquetas):
        print("  AVISO: no coincide el número de tiros con las etiquetas. Revisa el video de control "
              "y la columna sep de *_cuadros.csv.")
    print(f"Velocidad: {n_tot / dur:.1f} cuadros/s en este equipo ({dur:.0f} s en total)")
    print(f"Escrito: {ruta_bin} ({n_tot * 8} bytes)")
    print(f"         {ruta_cuadros}")
    print(f"         {ruta_tiros}")
    if not a.sin_control:
        print(f"         {ruta_control}")


if __name__ == "__main__":
    main()