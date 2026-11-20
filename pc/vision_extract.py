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

Clips cortos con el jugador lejos (S02: 2-5 s, 1920x1080, empieza a tirar casi enseguida):
  python pc/vision_extract.py dataset/raw/S02_tiro01.mp4 --recorte-persona --calibracion-flexible
  --recorte-persona       YOLO busca a la persona y MediaPipe trabaja sobre un recorte a su
                          alrededor (sin esto, con el jugador a ~1/4 del alto, casi no hay esqueleto)
  --calibracion-flexible  calibra con los cuadros de pie (rodillas rectas, pies en el piso) de
                          todo el clip, en vez de exigir 10 cuadros en los primeros 2 s
  --calibrar-solo         solo calibra y guarda el JSON (--guardar-calibracion, por defecto
                          dataset/logs/calibracion_<nombre>.json); no procesa el tiro
  --calibracion X.json    reutiliza una calibración guardada (también sirve la de vision_stream.py)
  --reutilizar-calibracion OTRO.mp4   calibra con otro clip de la misma sesión y cámara
  Al reutilizar, x0 (origen de "balón x") se vuelve a medir en el propio clip si hay esqueleto;
  H y piso solo valen si la cámara y el punto de tiro no cambiaron (se avisa si no cuadran).
  --aro auto              decide el lado del aro por hacia dónde mira el tirador (nariz vs orejas)

Paquete (igual que sim.to_packet y hoopsense_core.c):
  0xFF | codo | rodilla | tronco(128+°) | muñeca | balón x | balón y | XOR bytes 1..6

Unidades:
  codo, rodilla    grados (0-180)
  tronco           128 + inclinación en grados (positivo = hacia el aro)
  muñeca, balón y  altura sobre el piso en 1/64 de la altura del jugador (UNIDAD; llega a 3,97 alturas)
  balón x          128 + distancia horizontal desde los pies (calibración), mismo 1/64,
                   positivo hacia el aro (llega a +-1,97 alturas)
  La escala era 1/128 hasta noviembre de 2026: el balón se salía de 0..254 en los 5 cuadros
  tras la salida y vel_x/vel_y quedaban recortadas. UNIDAD y THR vienen de hoopsense_ref.py
  (= HS_UNIDAD y HS_SEP_THR del firmware).
  La "altura del jugador" es la mediana de (tobillos - nariz) en los primeros 2 s, quieto.
  El piso es la mediana de la altura de los tobillos en esos mismos 2 s (cámara fija).

El script es multiplataforma (Mac y Windows) y no abre ningún puerto serial.
"""
import argparse
import csv
import json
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
CLASE_PERSONA = 0                    # "person" en COCO
UNIDAD = ref.UNIDAD                  # unidades por altura del jugador (64)
CENTRO = ref.CENTRO                  # cero de tronco y balón x (128)

LADOS = {
    "derecho":   dict(hombro=12, codo=14, muneca=16, cadera=24, rodilla=26, tobillo=28),
    "izquierdo": dict(hombro=11, codo=13, muneca=15, cadera=23, rodilla=25, tobillo=27),
}
UNIONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
           (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
           (24, 26), (26, 28)]
NARIZ, TOB_I, TOB_D = 0, 27, 28
OREJA_I, OREJA_D = 7, 8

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


# ---------------------------------------------------------------- recorte alrededor del tirador

def _dist_a_caja(x, y, c):
    """Distancia de (x, y) a la caja c = (x1, y1, x2, y2, ...); 0 si está dentro."""
    dx = max(c[0] - x, 0.0, x - c[2])
    dy = max(c[1] - y, 0.0, y - c[3])
    return math.hypot(dx, dy)


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _balon_en_manos(b, p):
    """Balón dentro de la caja de la persona y por encima de las rodillas (uno en el piso no cuenta)."""
    return (_dist_a_caja(b[0], b[1], p) <= 0.15 * (p[2] - p[0]) and
            b[1] <= p[1] + 0.70 * (p[3] - p[1]))


def seguir_personas(personas_por_cuadro, iou_min=0.3, max_hueco=15):
    """Une las cajas de persona de cuadros seguidos por solapamiento (IoU, emparejamiento
    voraz). Devuelve trayectorias {cuadro: caja}."""
    trays, activas = [], []                  # activas: (índice en trays, último cuadro)
    for n, personas in enumerate(personas_por_cuadro):
        activas = [(t, u) for t, u in activas if n - u <= max_hueco]
        pares = sorted(((_iou(p, trays[t][u]), k, t) for k, p in enumerate(personas)
                        for t, u in activas), reverse=True)
        usadas_p, usadas_t = set(), set()
        for v, k, t in pares:
            if v < iou_min:
                break
            if k in usadas_p or t in usadas_t:
                continue
            trays[t][n] = personas[k]
            usadas_p.add(k)
            usadas_t.add(t)
        for k, p in enumerate(personas):
            if k not in usadas_p:
                trays.append({n: p})
                usadas_t.add(len(trays) - 1)
        activas = [(t, max(trays[t])) for t in {t for t, _ in activas} | usadas_t]
    return trays


class Tirador:
    """Quién es el tirador en cada cuadro, a partir de las detecciones de YOLO de todo el clip.

    MediaPipe reduce el cuadro entero a 256 px antes de buscar el cuerpo; si el jugador ocupa
    ~1/4 del alto (S02: cámara lejos, 1920x1080) casi nunca lo encuentra. En un recorte
    alrededor del tirador, el cuerpo llena la entrada y aparece en casi todos los cuadros.

    Tirador = la trayectoria de persona con más cuadros con el balón en las manos (empate o
    ninguna: la que está en más cuadros, luego la más grande). Así no importa que al principio
    otra persona esté más cerca de la cámara o tenga el balón. En los cuadros donde YOLO no lo
    ve se usa su caja más cercana en el tiempo. `otras(n)` son las demás personas del cuadro,
    para taparlas en el recorte (MediaPipe busca una sola pose y se iría con quien pase delante).
    """

    def __init__(self, dets_por_cuadro, margen=1.6):
        self.margen = margen
        self.personas = [p for _, p in dets_por_cuadro]
        trays = seguir_personas(self.personas)
        self.cajas = [None] * len(dets_por_cuadro)
        self.trayectoria = None
        if not trays:
            return

        def puntaje(t):
            manos = sum(any(_balon_en_manos(b, c) for b in dets_por_cuadro[n][0]) for n, c in t.items())
            area = statistics.mean((c[2] - c[0]) * (c[3] - c[1]) for c in t.values())
            return manos, len(t), area
        self.trayectoria = max(trays, key=puntaje)
        cuadros = sorted(self.trayectoria)
        for n in range(len(self.cajas)):
            if n in self.trayectoria:
                self.cajas[n] = self.trayectoria[n]
            else:                                # la más cercana en el tiempo
                m = min(cuadros, key=lambda k: abs(k - n))
                self.cajas[n] = self.trayectoria[m]

    def caja(self, n):
        return self.cajas[n] if 0 <= n < len(self.cajas) else None

    def otras(self, n):
        c = self.caja(n)
        if c is None or n >= len(self.personas):
            return []
        return [p for p in self.personas[n] if p is not c and _iou(p, c) < 0.9]

    def rect(self, n, W, H):
        """Recorte cuadrado (x1, y1, x2, y2) de lado margen x el lado mayor de la caja, dentro del cuadro."""
        c = self.caja(n)
        if c is None:
            return None
        x1, y1, x2, y2 = c[:4]
        lado = min(max(x2 - x1, y2 - y1) * self.margen, W, H)
        a = min(max(0.0, (x1 + x2) / 2 - lado / 2), W - lado)
        b = min(max(0.0, (y1 + y2) / 2 - lado / 2), H - lado)
        return int(a), int(b), int(a + lado), int(b + lado)


def detectar_video(video, yolo, imgsz, conf, dispositivo, hasta_s=None):
    """Primera pasada: YOLO (balones y personas) en cada cuadro a 30 fps."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"No pude abrir {video}")
    fps_src = cap.get(cv2.CAP_PROP_FPS) or FPS_OUT
    out = [detectar_objetos(yolo, fr, imgsz, conf, dispositivo)
           for _, fr in leer_30fps(cap, fps_src, hasta_s=hasta_s)]
    cap.release()
    return out


def tapar_otras(recorte, rect, caja, otras, holgura=0.05):
    """Copia del recorte con las otras personas en gris, salvo donde pisan la caja del tirador."""
    if not otras:
        return recorte
    a, b = rect[0], rect[1]
    h, w = recorte.shape[:2]
    out = recorte.copy()

    def local(c, m=0.0):
        mx, my = m * (c[2] - c[0]), m * (c[3] - c[1])
        return (max(0, int(c[0] - mx) - a), max(0, int(c[1] - my) - b),
                min(w, int(c[2] + mx) - a), min(h, int(c[3] + my) - b))
    for o in otras:
        x1, y1, x2, y2 = local(o)
        if x2 > x1 and y2 > y1:
            out[y1:y2, x1:x2] = 128
    if caja is not None:
        x1, y1, x2, y2 = local(caja, holgura)
        if x2 > x1 and y2 > y1:
            out[y1:y2, x1:x2] = recorte[y1:y2, x1:x2]
    return out


def detectar_pose_recorte(detector, frame_bgr, n, rect, caja=None, otras=()):
    """detectar_pose sobre frame[rect] (con las otras personas tapadas); devuelve los puntos
    en coordenadas del cuadro completo."""
    if rect is None:
        return detectar_pose(detector, frame_bgr, n)
    a, b, c, d = rect
    pts = detectar_pose(detector, tapar_otras(frame_bgr[b:d, a:c], rect, caja, otras), n)
    return None if pts is None else [(x + a, y + b) for x, y in pts]


def leer_poses(video, modelo_pose, hasta_s=None, tirador=None):
    """[(n, W, pts)] de cada cuadro a 30 fps (pts None si no hubo esqueleto) y el tamaño (W, H).
    Con `tirador` (Tirador), la pose se busca en el recorte alrededor del tirador."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"No pude abrir {video}")
    fps_src = cap.get(cv2.CAP_PROP_FPS) or FPS_OUT
    det = crear_detector_pose(modelo_pose)
    out, tam = [], None
    for n, fr in leer_30fps(cap, fps_src, hasta_s=hasta_s):
        tam = (fr.shape[1], fr.shape[0])
        if tirador is not None:
            rect = tirador.rect(n, fr.shape[1], fr.shape[0])
            pts = detectar_pose_recorte(det, fr, n, rect, tirador.caja(n), tirador.otras(n))
        else:
            pts = detectar_pose(det, fr, n)
        out.append((n, fr.shape[1], pts))
    cap.release()
    det.close()
    return out, tam


# ---------------------------------------------------------------- calibración

class Calibracion:
    def __init__(self, H, piso_y, x0):
        self.H = H            # px de la altura del jugador (= UNIDAD unidades)
        self.piso_y = piso_y  # y del piso (tobillos de pie)
        self.x0 = x0          # x de los pies, ya en coordenadas espejadas si el aro está a la izquierda

    def altura(self, y_px):
        return (self.piso_y - y_px) / self.H * UNIDAD

    def horiz(self, x_esp):
        return CENTRO + (x_esp - self.x0) / self.H * UNIDAD

    def y_de_altura(self, u):
        return self.piso_y - u * self.H / UNIDAD


RODILLA_RECTA = 160      # grados: por encima, el jugador está de pie (no cargando el tiro)
TOL_PISO = 0.04          # fracción de la altura: tobillos a esta distancia del piso = apoyado


def medida_pie(pts, W, espejo):
    """(altura nariz-tobillos, y de los tobillos, x de los pies) de un esqueleto."""
    tob_y = (pts[TOB_I][1] + pts[TOB_D][1]) / 2
    tob_x = (pts[TOB_I][0] + pts[TOB_D][0]) / 2
    return tob_y - pts[NARIZ][1], tob_y, (W - tob_x if espejo else tob_x)


def de_pie(pts):
    """Las dos rodillas casi rectas."""
    return min(angulo(pts[23], pts[25], pts[27]), angulo(pts[24], pts[26], pts[28])) >= RODILLA_RECTA


def cuadros_de_pie_apoyado(poses):
    """De los cuadros con esqueleto, los de pie con los tobillos en el piso (descarta la carga
    del tiro, con rodillas dobladas, y el salto, con los tobillos arriba)."""
    rectos = [(n, W, p) for n, W, p in poses if p is not None and de_pie(p)]
    if not rectos:
        return []
    alt = statistics.median(medida_pie(p, W, False)[0] for _, W, p in rectos)
    ys = sorted(medida_pie(p, W, False)[1] for _, W, p in rectos)
    piso = ys[int(0.8 * (len(ys) - 1))]                 # percentil 80 (y crece hacia abajo)
    return [(n, W, p) for n, W, p in rectos if medida_pie(p, W, False)[1] >= piso - TOL_PISO * alt]


def calibrar_poses(poses, espejo, ini_s=0.0, dur_s=2.0, flexible=False, minimo=10):
    """poses: [(n, W, pts)] de leer_poses. Devuelve (Calibracion, info).

    Normal: todos los cuadros con esqueleto entre ini y ini+dur (el jugador quieto al empezar).
    Flexible: los cuadros de pie y apoyado de todo lo leído, estén donde estén."""
    if flexible:
        sel = cuadros_de_pie_apoyado(poses)
        donde = "de pie y apoyado en todo el clip"
    else:
        sel = [(n, W, p) for n, W, p in poses
               if p is not None and ini_s * FPS_OUT <= n < (ini_s + dur_s) * FPS_OUT]
        donde = f"con esqueleto en los primeros {dur_s} s" if ini_s == 0 else \
            f"con esqueleto entre {ini_s} y {ini_s + dur_s} s"
    if len(sel) < minimo:
        con_esq = sum(p is not None for _, _, p in poses)
        sug = ("prueba --recorte-persona, --calibracion-flexible, o --reutilizar-calibracion con "
               "otro clip de la misma cámara") if not flexible else \
            "prueba --recorte-persona o --reutilizar-calibracion con otro clip de la misma cámara"
        raise SystemExit(f"Calibración fallida: solo {len(sel)} cuadros {donde} "
                         f"({con_esq} con esqueleto de {len(poses)} leídos; hacen falta {minimo}). "
                         f"Revisa que se vea el cuerpo completo; {sug}.")
    med = [medida_pie(p, W, espejo) for _, W, p in sel]
    alturas = [m[0] for m in med]
    H = statistics.median(alturas)
    if H <= 0:
        raise SystemExit("Calibración fallida: la nariz quedó debajo de los tobillos.")
    var = statistics.pstdev(alturas) / H * 100
    info = dict(cuadros=len(sel), variacion_pct=round(var, 2),
                modo="flexible" if flexible else "inicio",
                primer_cuadro=sel[0][0], ultimo_cuadro=sel[-1][0])
    return Calibracion(H, statistics.median(m[1] for m in med), statistics.median(m[2] for m in med)), info


def avisar_calibracion(cal, info):
    print(f"Calibración ({info['modo']}): {info['cuadros']} cuadros "
          f"(del {info['primer_cuadro']} al {info['ultimo_cuadro']}), altura {cal.H:.0f} px, "
          f"piso y={cal.piso_y:.0f}, pies x={cal.x0:.0f} (variación {info['variacion_pct']:.1f} %)")
    if info["variacion_pct"] > 4:
        print("  AVISO: la altura varía más de 4 % en la calibración; ¿estabas quieto?")


def calibrar(video, modelo_pose, ini_s, dur_s, espejo, flexible=False, minimo=10, tirador=None):
    """Calibra con un detector aparte (con `tirador`, sobre el recorte alrededor del tirador)."""
    poses, _ = leer_poses(video, modelo_pose, hasta_s=None if flexible else ini_s + dur_s, tirador=tirador)
    cal, info = calibrar_poses(poses, espejo, ini_s, dur_s, flexible, minimo)
    avisar_calibracion(cal, info)
    return cal


def x0_propio(poses, espejo):
    """Mediana de la x de los pies en el propio clip (de pie si hay; si no, cualquier cuadro)."""
    sel = cuadros_de_pie_apoyado(poses) or [(n, W, p) for n, W, p in poses if p is not None]
    if not sel:
        return None, None
    med = [medida_pie(p, W, espejo) for _, W, p in sel]
    return statistics.median(m[2] for m in med), med


# ---------------------------------------------------------------- calibración en JSON
# Mismas claves que vision_stream.cal_a_dict (H, piso_y, x0, espejo) y, además, el tamaño del
# cuadro, para comprobar que es la misma cámara y poder cambiar de lado el aro.

def cal_a_json(cal, espejo, tam=None, **extra):
    d = {"H": cal.H, "piso_y": cal.piso_y, "x0": cal.x0, "espejo": bool(espejo)}
    if tam:
        d["ancho"], d["alto"] = int(tam[0]), int(tam[1])
    d.update(extra)
    return d


def cal_de_json(d, espejo, tam=None):
    """Calibracion desde el dict; ajusta x0 si el aro está al otro lado que al calibrar."""
    cal = Calibracion(float(d["H"]), float(d["piso_y"]), float(d["x0"]))
    if tam and "ancho" in d and (int(d["ancho"]), int(d["alto"])) != (int(tam[0]), int(tam[1])):
        raise SystemExit(f"La calibración es de un video {d['ancho']}x{d['alto']} y este es "
                         f"{tam[0]}x{tam[1]}: los píxeles no son comparables.")
    if bool(d.get("espejo", False)) != bool(espejo):
        if "ancho" not in d:
            raise SystemExit("La calibración se hizo con el aro al otro lado y no guarda el ancho "
                             "del cuadro; vuelve a calibrar con el --aro correcto.")
        cal.x0 = d["ancho"] - cal.x0
    return cal


def guardar_calibracion(ruta, d):
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w") as f:
        json.dump(d, f, indent=2, ensure_ascii=False)
    print(f"Calibración guardada en {ruta}")


def cargar_calibracion(ruta):
    with open(ruta) as f:
        return json.load(f)


# ---------------------------------------------------------------- lado del aro

def detectar_aro(poses, minimo=5):
    """El tirador mira hacia el aro: de perfil, la nariz queda del lado del aro respecto a las
    orejas. Devuelve ("derecha" | "izquierda", fracción de cuadros que votan eso) o None."""
    ds = [p[NARIZ][0] - (p[OREJA_I][0] + p[OREJA_D][0]) / 2 for _, _, p in poses if p is not None]
    if len(ds) < minimo:
        return None
    der = sum(d > 0 for d in ds) / len(ds)
    return ("derecha", der) if der >= 0.5 else ("izquierda", 1 - der)


# ---------------------------------------------------------------- balón

class RastreadorBalon:
    """Elige, entre las detecciones de YOLO, la que sigue el recorrido del balón.

    - Si ya lo venía siguiendo: la detección más cercana a la posición predicha
      (velocidad constante), dentro de una ventana que crece con la velocidad.
    - Si no: la detección más cercana a la muñeca de tiro.
    - Si falta en un cuadro: predice hasta `max_hueco` cuadros y luego lo da por perdido.

    Tres reglas para clips donde YOLO pierde el balón a ratos (S02; cada una se puede apagar):
    seguir_mano: si la última detección estaba en la mano, la predicción acompaña a la muñeca
      (mismo desfase) en vez de seguir a velocidad constante. Sin esto, cuando YOLO pierde el
      balón mientras el jugador lo sube, el balón predicho sigue subiendo, la mano frena en el
      punto de tiro y sep cruza el umbral con un balón inventado: salida falsa, y la salida
      real cuenta como un segundo tiro (14 de los 64 clips de S02).
    reenganchar: recién tomado, el balón tiene velocidad 0 y la predicción se queda quieta; si
      ya salió volando, la siguiente detección cae fuera de la ventana y el balón queda
      "congelado" (vel_x = vel_y = 0). Si nada entra en la ventana y no venía rápido, vale un
      candidato que sube desde la última posición a velocidad de tiro.
    ignorar_piso: al tomar un balón nuevo, descarta los que están muy por debajo de la muñeca
      (rodando o en el piso); si no, se engancha a ese y nunca toma el del tiro (S02_tiro50).
    """

    MANO = 0.30                # alturas: balón a esta distancia de la muñeca = en la mano
    BAJO = 0.35                # alturas: más abajo que esto respecto a la muñeca = no está en la mano
    V_MIN, V_MAX = 0.06, 0.35  # alturas por cuadro: velocidad de un balón en vuelo (~13-80 px a 220 px)

    def __init__(self, max_hueco=4, seguir_mano=True, reenganchar=True, ignorar_piso=True):
        self.pos = None      # (cx, cy) última detección real
        self.tam = None      # (w, h)
        self.vel = (0.0, 0.0)
        self.hueco = 0
        self.max_hueco = max_hueco
        self.seguir_mano, self.reenganchar, self.ignorar_piso = seguir_mano, reenganchar, ignorar_piso
        self.mano = None     # (dx, dy) balón - muñeca en la última detección, si estaba en la mano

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
            if mejor is None and self.reenganchar and not rapido:
                for d in cands:
                    vx, vy = (d[0] - self.pos[0]) / k, (d[1] - self.pos[1]) / k
                    v = math.hypot(vx, vy)
                    if vy < 0 and self.V_MIN * H <= v <= self.V_MAX * H and (mejor is None or v < mejor[0]):
                        mejor = (v, d)
            if mejor:
                elegido = mejor[1]
                self.vel = ((elegido[0] - self.pos[0]) / k, (elegido[1] - self.pos[1]) / k)
        else:
            mejor = None
            for d in cands:
                dist = math.hypot(d[0] - ancla[0], d[1] - ancla[1]) if ancla else -d[4]
                if ancla and dist > 0.6 * H:
                    continue
                if self.ignorar_piso and ancla and d[1] - ancla[1] > self.BAJO * H:
                    continue
                if mejor is None or dist < mejor[0]:
                    mejor = (dist, d)
            if mejor:
                elegido = mejor[1]
                self.vel = (0.0, 0.0)

        if elegido is not None:
            self.pos, self.tam, self.hueco = (elegido[0], elegido[1]), (elegido[2], elegido[3]), 0
            en_mano = ancla and math.hypot(elegido[0] - ancla[0], elegido[1] - ancla[1]) <= self.MANO * H
            self.mano = (elegido[0] - ancla[0], elegido[1] - ancla[1]) if en_mano else None
            return elegido[0], elegido[1], elegido[2], elegido[3], "det"
        if self.pos is not None and self.hueco < self.max_hueco:
            self.hueco += 1
            k = self.hueco
            if self.seguir_mano and self.mano is not None and ancla:
                return (ancla[0] + self.mano[0], ancla[1] + self.mano[1],
                        self.tam[0], self.tam[1], "pred")
            return (self.pos[0] + self.vel[0] * k, self.pos[1] + self.vel[1] * k,
                    self.tam[0], self.tam[1], "pred")
        self.pos, self.hueco, self.vel, self.mano = None, 0, (0.0, 0.0), None
        return None


def detectar_balones(modelo, frame, imgsz, conf, dispositivo):
    r = modelo.predict(frame, imgsz=imgsz, conf=conf, classes=[CLASE_BALON],
                       device=dispositivo, verbose=False)[0]
    out = []
    for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
        out.append(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, c))
    return out


def detectar_objetos(modelo, frame, imgsz, conf, dispositivo, conf_persona=0.25):
    """Una sola pasada de YOLO: balones (cx, cy, w, h, conf) y personas (x1, y1, x2, y2, conf)."""
    r = modelo.predict(frame, imgsz=imgsz, conf=min(conf, conf_persona),
                       classes=[CLASE_BALON, CLASE_PERSONA], device=dispositivo, verbose=False)[0]
    balones, personas = [], []
    for (x1, y1, x2, y2), c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
        if int(k) == CLASE_BALON and c >= conf:
            balones.append(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, c))
        elif int(k) == CLASE_PERSONA and c >= conf_persona:
            personas.append((x1, y1, x2, y2, c))
    return balones, personas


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


def dibujar(img, pts, L, balon, cal, vals, n, estado, aviso, recorte=None):
    import cv2
    h, w = img.shape[:2]
    if recorte is not None:
        cv2.rectangle(img, recorte[:2], recorte[2:], GRIS, 1)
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
    ap.add_argument("--aro", choices=["derecha", "izquierda", "auto"], default="derecha",
                    help="hacia qué lado de la imagen está el aro (auto: según hacia dónde mira el tirador)")
    ap.add_argument("--pose-modelo", type=Path, default=HERE / "models" / "pose_landmarker_lite.task")
    ap.add_argument("--yolo-modelo", type=Path, default=HERE / "models" / "yolov8s.pt",
                    help="pesos de YOLOv8 (por defecto yolov8s, más preciso que yolov8n con desenfoque)")
    ap.add_argument("--imgsz", type=int, default=640, help="tamaño de entrada de YOLO")
    ap.add_argument("--conf", type=float, default=0.10,
                    help="confianza mínima de YOLO para la clase 32 (balón)")
    ap.add_argument("--dispositivo", default="auto", help="auto | mps | cpu | 0 (CUDA)")
    ap.add_argument("--calib-ini", type=float, default=0.0, help="segundo donde empieza la calibración")
    ap.add_argument("--calib-dur", type=float, default=2.0)
    ap.add_argument("--calib-min", type=int, default=10, help="cuadros mínimos para calibrar")
    ap.add_argument("--calibracion-flexible", action="store_true",
                    help="calibrar con los cuadros de pie y apoyado de todo el clip, no solo los primeros 2 s")
    ap.add_argument("--calibracion", type=Path, default=None, metavar="ARCHIVO.json",
                    help="reutilizar una calibración guardada (de --calibrar-solo o de vision_stream.py)")
    ap.add_argument("--reutilizar-calibracion", type=Path, default=None, metavar="OTRO_VIDEO",
                    help="calibrar con otro clip de la misma sesión y cámara")
    ap.add_argument("--calibrar-solo", action="store_true",
                    help="solo calibrar el video y guardar el JSON (no procesa el tiro)")
    ap.add_argument("--guardar-calibracion", type=Path, default=None, metavar="ARCHIVO.json",
                    help="dónde guardar la calibración usada (con --calibrar-solo, por defecto "
                         "dataset/logs/calibracion_<nombre>.json)")
    ap.add_argument("--recorte-persona", action="store_true",
                    help="buscar el esqueleto en un recorte alrededor del tirador (jugador lejos/pequeño)")
    ap.add_argument("--hasta", type=float, default=None, help="procesar solo los primeros N segundos")
    ap.add_argument("--escala-control", type=float, default=0.5, help="tamaño del video de control")
    ap.add_argument("--sin-control", action="store_true", help="no escribir el video de control")
    ap.add_argument("--dataset", type=Path, default=None, help="carpeta dataset/ (por defecto, la del video)")
    a = ap.parse_args()

    import cv2
    import mediapipe as mp
    from ultralytics import YOLO

    if a.calibracion and a.reutilizar_calibracion:
        raise SystemExit("Usa --calibracion o --reutilizar-calibracion, no los dos.")
    for v in (a.video, a.reutilizar_calibracion, a.calibracion):
        if v is not None and not v.exists():
            raise SystemExit(f"No existe {v}")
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

    L = LADOS[a.lado]
    dispositivo = elegir_dispositivo(a.dispositivo)
    print(f"MediaPipe {mp.__version__} | YOLO {a.yolo_modelo.name} en {dispositivo} | "
          f"brazo {a.lado} | aro: {a.aro}" + (" | recorte alrededor del tirador" if a.recorte_persona else ""))
    yolo = YOLO(str(a.yolo_modelo))

    def preparar_tirador(video, hasta_s):
        """Con --recorte-persona: primera pasada de YOLO y elección del tirador."""
        if not a.recorte_persona:
            return None, None
        dets = detectar_video(video, yolo, a.imgsz, a.conf, dispositivo, hasta_s)
        t = Tirador(dets)
        if t.trayectoria is None:
            print(f"  AVISO: YOLO no vio ninguna persona en {Path(video).name}; sin recorte.")
            return dets, None
        print(f"Tirador en {Path(video).name}: presente en {len(t.trayectoria)} de {len(dets)} cuadros "
              f"(personas distintas vistas: {len(seguir_personas(t.personas))})")
        return dets, t

    dets_video, tirador = preparar_tirador(a.video, a.hasta)

    # --- calibración (y lado del aro)
    calibra_propio = not a.calibracion and not a.reutilizar_calibracion
    if calibra_propio and not a.calibracion_flexible:
        hasta_propio = a.calib_ini + a.calib_dur
        if a.hasta is not None:
            hasta_propio = min(hasta_propio, a.hasta)
    else:
        hasta_propio = a.hasta              # flexible o para medir x0: todo lo que se va a procesar
    poses_propias, tam = leer_poses(a.video, a.pose_modelo, hasta_s=hasta_propio, tirador=tirador)
    if tam is None:
        raise SystemExit("El video no entregó cuadros.")

    lado_visto = detectar_aro(poses_propias)
    if a.aro == "auto":
        if lado_visto is None:
            raise SystemExit("--aro auto: no hay esqueleto suficiente para saber hacia dónde mira el "
                             "tirador; indica --aro derecha o --aro izquierda.")
        aro = lado_visto[0]
        print(f"Aro detectado a la {aro} (el tirador mira hacia ese lado en el "
              f"{100 * lado_visto[1]:.0f} % de los cuadros)")
    else:
        aro = a.aro
        if lado_visto and lado_visto[0] != aro and lado_visto[1] >= 0.8:
            print(f"  AVISO: el tirador mira hacia la {lado_visto[0]} en el {100 * lado_visto[1]:.0f} % "
                  f"de los cuadros, pero --aro {aro}. ¿Falta --aro {lado_visto[0]}?")
    espejo = aro == "izquierda"

    if calibra_propio:
        cal, info = calibrar_poses(poses_propias, espejo, a.calib_ini, a.calib_dur,
                                   a.calibracion_flexible, a.calib_min)
        info["origen"] = a.video.name
        avisar_calibracion(cal, info)
    else:
        if a.calibracion:
            d = cargar_calibracion(a.calibracion)
            cal = cal_de_json(d, espejo, tam)
            info = {k: v for k, v in d.items()
                    if k not in ("H", "piso_y", "x0", "espejo", "ancho", "alto", "aro")}
            info.setdefault("origen", a.calibracion.name)
            print(f"Calibración cargada de {a.calibracion} (origen {info['origen']}): "
                  f"altura {cal.H:.0f} px, piso y={cal.piso_y:.0f}")
        else:
            hasta_otro = None if a.calibracion_flexible else a.calib_ini + a.calib_dur
            _, tirador_otro = preparar_tirador(a.reutilizar_calibracion, hasta_otro)
            poses_otro, tam_otro = leer_poses(a.reutilizar_calibracion, a.pose_modelo,
                                              hasta_s=hasta_otro, tirador=tirador_otro)
            if tam_otro != tam:
                raise SystemExit(f"{a.reutilizar_calibracion.name} es {tam_otro} y {a.video.name} es "
                                 f"{tam}: los píxeles no son comparables.")
            cal, info = calibrar_poses(poses_otro, espejo, a.calib_ini, a.calib_dur,
                                       a.calibracion_flexible, a.calib_min)
            info["origen"] = a.reutilizar_calibracion.name
            print(f"Calibrando con {a.reutilizar_calibracion.name}:")
            avisar_calibracion(cal, info)
        # x0 es solo el origen de "balón x": se mide en el propio clip para que no se sature.
        # H y piso_y dependen de la cámara y de dónde está parado el jugador: se comparan.
        x0, med = x0_propio(poses_propias, espejo)
        if x0 is None:
            print("  AVISO: sin esqueleto en este clip; se deja x0 de la calibración.")
        else:
            info["x0_origen"] = cal.x0
            cal.x0 = x0
            alt = statistics.median(m[0] for m in med)
            piso = statistics.median(m[1] for m in med)
            print(f"  x0 medido en este clip: {x0:.0f} px | aquí altura {alt:.0f} px, "
                  f"piso y={piso:.0f} ({len(med)} cuadros)")
            if abs(alt - cal.H) > 0.10 * cal.H or abs(piso - cal.piso_y) > 0.10 * cal.H:
                print("  AVISO: la altura o el piso de este clip difieren más de 10 % de la "
                      "calibración; ¿se movió la cámara o tiró desde otra distancia?")

    if a.calibrar_solo or a.guardar_calibracion:
        ruta_cal = a.guardar_calibracion or (ds / "logs" / f"calibracion_{nombre}.json")
        guardar_calibracion(ruta_cal, cal_a_json(cal, espejo, tam, aro=aro, **info))
    if a.calibrar_solo:
        return

    try:
        modelo_mlp = ref.load_model()
        if ref.aviso_escala(modelo_mlp):
            print(ref.aviso_escala(modelo_mlp))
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
    rastreador = RastreadorBalon()
    nucleo = NucleoEnLinea(modelo_mlp)

    escritor = None
    ultimo = dict(elbow=180, knee=180, torso=CENTRO, wrist=0, mx=None, my=None)
    ultimo_bx = CENTRO
    filas, tiros = [], []
    aviso, aviso_hasta = None, -1
    n_pose = n_balon = 0
    t0 = time.time()

    with open(ruta_bin, "wb") as fbin:
        for n, fr in leer_30fps(cap, fps_src, a.hasta):
            W = fr.shape[1]
            X = (lambda x: W - x) if espejo else (lambda x: x)

            # --- YOLO: con --recorte-persona ya se corrió en la primera pasada (mismos cuadros)
            if dets_video is not None and n < len(dets_video):
                dets = dets_video[n][0]
            else:
                dets = detectar_balones(yolo, fr, a.imgsz, a.conf, dispositivo)

            # --- esqueleto (con --recorte-persona, en el recorte alrededor del tirador)
            rect = tirador.rect(n, W, fr.shape[0]) if tirador is not None else None
            if rect is not None:
                pts = detectar_pose_recorte(det_pose, fr, n, rect, tirador.caja(n), tirador.otras(n))
            else:
                pts = detectar_pose(det_pose, fr, n)
            if pts is not None:
                n_pose += 1
                sh = ((X(pts[11][0]) + X(pts[12][0])) / 2, (pts[11][1] + pts[12][1]) / 2)
                hp = ((X(pts[23][0]) + X(pts[24][0])) / 2, (pts[23][1] + pts[24][1]) / 2)
                ultimo = dict(
                    elbow=angulo(pts[L["hombro"]], pts[L["codo"]], pts[L["muneca"]]),
                    knee=angulo(pts[L["cadera"]], pts[L["rodilla"]], pts[L["tobillo"]]),
                    torso=CENTRO + math.degrees(math.atan2(sh[0] - hp[0], hp[1] - sh[1])),
                    wrist=cal.altura(pts[L["muneca"]][1]),
                    mx=pts[L["muneca"]][0], my=pts[L["muneca"]][1])
            # sin esqueleto: se repite el último cuadro bueno

            # --- balón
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
                        aviso if n <= aviso_hasta else None, rect)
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