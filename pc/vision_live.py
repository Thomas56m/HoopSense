import sys, time, math, os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hoopsense_ref import UNIDAD      # misma escala que los paquetes (1/64 de la altura)

print("MediaPipe", mp.__version__)

opciones = vision.PoseLandmarkerOptions(
    base_options=mp_python.BaseOptions(
        model_asset_path="pc/models/pose_landmarker_lite.task"),
    running_mode=vision.RunningMode.VIDEO)
detector = vision.PoseLandmarker.create_from_options(opciones)

LADOS = {
    "derecho":   dict(hombro=12, codo=14, muneca=16, cadera=24, rodilla=26, tobillo=28),
    "izquierdo": dict(hombro=11, codo=13, muneca=15, cadera=23, rodilla=25, tobillo=27),
}
lado = "derecho"
UNIONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
           (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
           (24, 26), (26, 28)]

def angulo(a, b, c):
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))

def inclinacion_tronco(hombro, cadera):
    dx = hombro[0] - cadera[0]
    dy = cadera[1] - hombro[1]
    return math.degrees(math.atan2(abs(dx), dy))

backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
cam = None
for i in range(4):
    c = cv2.VideoCapture(i, backend)
    t = time.time()
    ok = False
    while time.time() - t < 3 and not ok:
        ok, _ = c.read()
    print("camara", i, "->", "FUNCIONA" if ok else "no entrega imagen")
    if ok:
        cam = c
        break
    c.release()
if cam is None:
    raise SystemExit("Ninguna camara entrego imagen (revisa permisos)")

def texto(img, s, y, color=(255, 255, 0)):
    cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

t0 = time.time()
n = 0
fps = 0.0
fallos = 0
ultimo_ts = -1
altura_px = None
calib_ini = None
muestras = []
mensaje = "Pulsa c con los brazos abajo y quieto"

while True:
    ok, frame = cam.read()
    if not ok:
        fallos += 1
        if fallos > 30:
            break
        continue
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    ts_ms = max(int((time.time() - t0) * 1000), ultimo_ts + 1)
    ultimo_ts = ts_ms
    res = detector.detect_for_video(imagen, ts_ms)

    n += 1
    fps = n / (time.time() - t0)
    texto(frame, f"{fps:.1f} fps | lado: {lado}", 30)

    if res.pose_landmarks:
        h, w = frame.shape[:2]
        lm = res.pose_landmarks[0]
        pts = [(p.x * w, p.y * h) for p in lm]
        for a, b in UNIONES:
            cv2.line(frame, (int(pts[a][0]), int(pts[a][1])),
                     (int(pts[b][0]), int(pts[b][1])), (0, 255, 0), 2)
        for k in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
            cv2.circle(frame, (int(pts[k][0]), int(pts[k][1])), 5, (0, 0, 255), -1)

        L = LADOS[lado]
        codo = angulo(pts[L["hombro"]], pts[L["codo"]], pts[L["muneca"]])
        rodilla = angulo(pts[L["cadera"]], pts[L["rodilla"]], pts[L["tobillo"]])
        tronco = inclinacion_tronco(pts[L["hombro"]], pts[L["cadera"]])
        texto(frame, f"codo {codo:.0f}  rodilla {rodilla:.0f}  tronco {tronco:.0f} grados", 60)

        if calib_ini is not None:
            tobillo_y = (pts[27][1] + pts[28][1]) / 2
            muestras.append(tobillo_y - pts[0][1])
            restante = 2 - (time.time() - calib_ini)
            mensaje = f"Calibrando, quieto... {max(restante, 0):.1f}s"
            if restante <= 0:
                if len(muestras) >= 10:
                    altura_px = float(np.median(muestras))
                    mensaje = f"Calibrado: {altura_px:.0f} px (nariz a tobillos)"
                else:
                    mensaje = "Calibracion fallida, pulsa c otra vez"
                calib_ini = None

        if altura_px:
            tobillo_y = (pts[27][1] + pts[28][1]) / 2
            muneca_u = (tobillo_y - pts[L["muneca"]][1]) / altura_px * UNIDAD
            texto(frame, f"muneca {muneca_u:.0f} (1/{UNIDAD} de la altura)", 90)
    else:
        texto(frame, "No se ve el cuerpo", 60, (0, 0, 255))

    texto(frame, mensaje, frame.shape[0] - 40, (0, 255, 255))
    texto(frame, "c calibrar | d cambiar lado | q salir", frame.shape[0] - 10, (200, 200, 200))
    cv2.imshow("HoopSense vision en vivo", frame)

    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord("q"):
        break
    elif tecla == ord("c"):
        calib_ini = time.time()
        muestras = []
    elif tecla == ord("d"):
        lado = "izquierdo" if lado == "derecho" else "derecho"

cam.release()
cv2.destroyAllWindows()
print(f"Promedio: {fps:.1f} fps")
