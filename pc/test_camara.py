import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

print("MediaPipe", mp.__version__)

opciones = vision.PoseLandmarkerOptions(
    base_options=mp_python.BaseOptions(
        model_asset_path="pc/models/pose_landmarker_lite.task"),
    running_mode=vision.RunningMode.VIDEO)
detector = vision.PoseLandmarker.create_from_options(opciones)

UNIONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
           (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
           (24, 26), (26, 28)]

# Buscar sola la primera camara que entregue imagen
cam = None
for i in range(4):
    c = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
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

t0 = time.time()
n = 0
fps = 0.0
fallos = 0
ultimo_ts = -1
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

    if res.pose_landmarks:
        h, w = frame.shape[:2]
        pts = [(int(p.x * w), int(p.y * h)) for p in res.pose_landmarks[0]]
        for a, b in UNIONES:
            cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
        for k in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
            cv2.circle(frame, pts[k], 5, (0, 0, 255), -1)

    n += 1
    fps = n / (time.time() - t0)
    cv2.putText(frame, f"{fps:.1f} fps", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
    cv2.imshow("HoopSense - prueba (q para salir)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
print(f"Promedio: {fps:.1f} fps")
