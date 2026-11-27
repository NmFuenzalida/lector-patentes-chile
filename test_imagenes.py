"""Modo de prueba: corre el pipeline COMPLETO (detección + OCR) sobre una
imagen o una carpeta de imagenes, sin depender de la camara.

Sirve para validar que detección + OCR funcionan antes de ir al stream en vivo.

Uso:
    python test_imagenes.py                 # usa la carpeta por defecto
    python test_imagenes.py samples_autos   # una carpeta
    python test_imagenes.py foto.jpg        # una sola imagen
"""

import glob
import os
import sys

import cv2
import supervision as sv

import config
import pipeline

CARPETA_DEFAULT = "samples_autos"
DIR_OUT = os.path.join(config.DIR_SALIDAS, "test")

_box = sv.BoxAnnotator()
_label = sv.LabelAnnotator()


def procesar_imagen(ruta):
    img = cv2.imread(ruta)
    nombre = os.path.basename(ruta)
    if img is None:
        print(f"  [!] no se pudo abrir: {nombre}")
        return
    detecciones = pipeline.detectar(img)
    if len(detecciones) == 0:
        print(f"{nombre[:30]:32} sin placas detectadas")
        return

    etiquetas = []
    for i in range(len(detecciones)):
        xyxy = detecciones.xyxy[i]
        conf_det = detecciones.confidence[i]
        recorte = pipeline.recortar(img, xyxy)
        texto, conf_ocr, valida = pipeline.leer_placa(recorte)
        marca = "OK" if valida else "??"
        print(f"{nombre[:30]:32} [{marca}] {str(texto):10} det={conf_det:.2f} ocr={conf_ocr:.2f}")
        etiquetas.append(f"{texto} ({conf_ocr:.2f})")

    anotada = _box.annotate(img.copy(), detecciones)
    anotada = _label.annotate(anotada, detecciones, labels=etiquetas)
    os.makedirs(DIR_OUT, exist_ok=True)
    cv2.imwrite(os.path.join(DIR_OUT, nombre), anotada)


def main():
    objetivo = sys.argv[1] if len(sys.argv) > 1 else CARPETA_DEFAULT
    if os.path.isdir(objetivo):
        rutas = []
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            rutas += glob.glob(os.path.join(objetivo, ext))
        rutas.sort()
    else:
        rutas = [objetivo]
    print(f"Procesando {len(rutas)} imagen(es) de '{objetivo}'...\n")
    for r in rutas:
        procesar_imagen(r)
    print(f"\nImagenes anotadas guardadas en: {DIR_OUT}")


if __name__ == "__main__":
    main()
