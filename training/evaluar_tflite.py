"""Evalúa el archivo TensorFlow Lite int8 ya exportado (training/hoopsense_int8.tflite) sobre la
MISMA prueba que training/evaluar.py, sin reentrenar ni escribir ningún artefacto del modelo.

    python training/evaluar_tflite.py
    python training/evaluar_tflite.py --salida training/evaluacion_tflite   # guarda .md y .json

Usa el intérprete de TensorFlow Lite (tf.lite.Interpreter) o, si TensorFlow no está instalado,
el de LiteRT (pip install ai-edge-litert), que es el mismo intérprete publicado aparte.
La entrada se cuantiza igual que en train_model.tflite_int8: x = (f - 128) / 32, luego
q = round(x / escala + punto_cero). Reporta las mismas métricas que evaluar.py (exactitud con
intervalo de Wilson, F1 macro, F1 de anotados, AUC, matriz de confusión) y el acuerdo de clase
del .tflite con el firmware (pc/model.json, bit a bit igual al Arduino) y con float32.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "pc"))
sys.path.insert(0, HERE)
import train_model as TM    # noqa: E402
import evaluar as EV        # noqa: E402


def interprete(ruta):
    try:
        import tensorflow as tf
        return tf.lite.Interpreter(model_path=ruta), "tensorflow " + tf.__version__
    except ImportError:
        from ai_edge_litert.interpreter import Interpreter
        import ai_edge_litert
        return Interpreter(model_path=ruta), "ai-edge-litert " + getattr(ai_edge_litert, "__version__", "?")


def puntajes_tflite(X, ruta):
    interp, motor = interprete(ruta)
    interp.allocate_tensors()
    ent, sal = interp.get_input_details()[0], interp.get_output_details()[0]
    (si, zi), (so, zo) = ent["quantization"], sal["quantization"]
    out = []
    for fila in ((np.asarray(X, float) - 128) * TM.SX):
        q = np.clip(np.round(fila / si + zi), -128, 127).astype(np.int8)[None, :]
        interp.set_tensor(ent["index"], q)
        interp.invoke()
        out.append((int(interp.get_tensor(sal["index"])[0, 0]) - zo) * so)
    return np.array(out), motor


def main(argv=None):
    ap = argparse.ArgumentParser(description="Métricas del .tflite int8 exportado")
    ap.add_argument("--tflite", default=os.path.join(HERE, "hoopsense_int8.tflite"))
    ap.add_argument("--modelo-float", default=os.path.join(HERE, "modelo_float.json"))
    ap.add_argument("--modelo-int8", default=os.path.join(ROOT, "pc", "model.json"))
    ap.add_argument("--umbral", type=float, default=0.5)
    ap.add_argument("--salida", default=None, help="prefijo para guardar .md y .json (opcional)")
    a = ap.parse_args(argv)

    W, m, fl = EV.cargar_modelos(a.modelo_float, a.modelo_int8)
    part = fl.get("particion", {})
    patron = part.get("csv") or os.path.join(ROOT, "dataset", "features", "*_tiros.csv")
    if not os.path.exists(os.path.dirname(patron)):
        patron = os.path.join(ROOT, "dataset", "features", "*_tiros.csv")
    X, y, grupos, _, _ = EV.leer_tiros(patron)
    tr, te = TM.separar(X, y, grupos, part.get("frac_prueba", 0.25), part.get("seed", 0),
                        part.get("tirador_prueba"))
    Xte, yte = X[te], y[te]

    p_tfl, motor = puntajes_tflite(Xte, a.tflite)
    p_fw = EV.puntajes_int8(Xte, m)
    p_fl = EV.puntajes_float(Xte, W)
    res = {"tflite_int8": EV.evaluar(yte, p_tfl, a.umbral),
           "int8_firmware": EV.evaluar(yte, p_fw, a.umbral),
           "float32": EV.evaluar(yte, p_fl, a.umbral)}
    c_tfl = p_tfl >= a.umbral
    acuerdo_fw = float((c_tfl == (p_fw >= a.umbral)).mean())
    acuerdo_fl = float((c_tfl == (p_fl >= a.umbral)).mean())
    bytes_tfl = os.path.getsize(a.tflite)

    nombres = [("TFLite int8 (.tflite)", "tflite_int8"), ("MLP int8 (firmware)", "int8_firmware"),
               ("MLP float32", "float32")]
    tabla = EV.tabla_md([(n, res[k]) for n, k in nombres])
    print(f"Prueba: {len(yte)} tiros ({int(yte.sum())} anotados) | intérprete: {motor} | "
          f".tflite: {bytes_tfl} bytes")
    print(tabla)
    print(f"\nAcuerdo de clase TFLite vs firmware: {100 * acuerdo_fw:.1f} % "
          f"({int(round(acuerdo_fw * len(yte)))}/{len(yte)})")
    print(f"Acuerdo de clase TFLite vs float32:  {100 * acuerdo_fl:.1f} % "
          f"({int(round(acuerdo_fl * len(yte)))}/{len(yte)})")

    if a.salida:
        with open(a.salida + ".json", "w") as f:
            json.dump({"n_prueba": len(yte), "umbral": a.umbral, "interprete": motor,
                       "tflite_bytes": bytes_tfl, "acuerdo_tflite_firmware": acuerdo_fw,
                       "acuerdo_tflite_float32": acuerdo_fl, "resultados": res}, f, indent=2)
        with open(a.salida + ".md", "w") as f:
            f.write(f"# TFLite int8 sobre la prueba\n\nPrueba: {len(yte)} tiros. Umbral {a.umbral}. "
                    f"Intérprete: {motor}. Archivo: {bytes_tfl} bytes.\n\n{tabla}\n\n"
                    f"Acuerdo de clase TFLite vs firmware: {100 * acuerdo_fw:.1f} %\n"
                    f"Acuerdo de clase TFLite vs float32: {100 * acuerdo_fl:.1f} %\n")
        print(f"Guardado {a.salida}.md y .json")


if __name__ == "__main__":
    main()
