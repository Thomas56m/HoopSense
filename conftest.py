# pc/test_camara.py no es una prueba unitaria: es un script manual que abre la cámara
# con MediaPipe y corre en un ciclo infinito. Se excluye para que `python -m pytest`
# no lo ejecute al recolectar las pruebas. Para usarlo: python pc/test_camara.py
collect_ignore = ["pc/test_camara.py"]
