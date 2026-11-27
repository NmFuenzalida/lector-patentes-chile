"""Nucleo del ALPR: detección de la placa (Roboflow local) + OCR (PaddleOCR).

Estas funciones las usan tanto test_imagenes.py (modo prueba) como
alpr.py (stream en vivo). Los modelos pesados se cargan una sola vez (lazy).
"""

import os
import re

import config

# IMPORTANTE: el cache de PaddleOCR debe vivir en una ruta SIN tildes.
# Hay que fijarlo ANTES de importar paddleocr.
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", config.PADDLE_CACHE_DIR)
os.makedirs(config.PADDLE_CACHE_DIR, exist_ok=True)

import cv2
import numpy as np
import supervision as sv
from inference import get_model
from paddleocr import PaddleOCR

# --- Carga perezosa de modelos (se inicializan en el primer uso) ---
_modelo = None
_ocr = None

# Palabras que el OCR suele leer en la placa pero NO son la patente.
_PALABRAS_IGNORADAS = {"CHILE"}


def get_modelo():
    """Modelo de detección de placa, corriendo en LOCAL via Roboflow inference."""
    global _modelo
    if _modelo is None:
        _modelo = get_model(model_id=config.MODEL_ID, api_key=os.getenv("ROBOFLOW_API_KEY"))
    return _modelo


def get_ocr():
    """Lector OCR.

    - use_textline_orientation / doc_*: off (placa = 1 linea horizontal).
    - enable_mkldnn=False: evita un bug de oneDNN en paddlepaddle 3.x sobre CPU.
    """
    global _ocr
    if _ocr is None:
        _ocr = PaddleOCR(
            lang="en",
            use_textline_orientation=False,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            enable_mkldnn=False,
        )
    return _ocr


# --- Validación de formato de patente chilena ---
# Moderna: 4 letras + 2 numeros (BBBB12). Antigua: 2 letras + 4 numeros (BB1234).
# Motos: 3 letras + 2/3 numeros. Cubrimos el rango con un patron flexible.
_RE_PATENTE = re.compile(r"^[A-Z]{2,4}\d{2,4}$")


def limpiar_texto(texto: str) -> str:
    """Deja solo letras y numeros, en mayuscula."""
    return "".join(c for c in texto.upper() if c.isalnum())


def es_patente_valida(texto: str) -> bool:
    return bool(texto) and bool(_RE_PATENTE.match(texto))


def nitidez(frame) -> float:
    """Mide la nitidez de un frame (varianza del Laplaciano).

    Mas alto = mas nitido. Sirve para elegir, entre varios frames, el menos
    borroso (combate el motion blur).
    """
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gris, cv2.CV_64F).var()


def detectar(frame) -> sv.Detections:
    """Detecta placas en un frame BGR (numpy). Devuelve sv.Detections."""
    modelo = get_modelo()
    resultado = modelo.infer(frame, confidence=config.CONFIDENCE)[0]
    return sv.Detections.from_inference(resultado)


def recortar(frame, xyxy):
    """Recorta la región de la caja (xyxy) del frame, con limites seguros."""
    x1, y1, x2, y2 = (max(0, int(v)) for v in xyxy)
    return frame[y1:y2, x1:x2]


def leer_placa(recorte_bgr):
    """OCR sobre el recorte de una placa.

    El OCR puede devolver varios fragmentos (la patente + "CHILE", etc.).
    Estrategia: limpiar cada fragmento y preferir el que tenga formato de
    patente; si ninguno valida, devolver el de mayor confianza (sin "CHILE").

    Devuelve (texto, confianza, es_valida). Si no lee nada, (None, 0.0, False).
    """
    if recorte_bgr is None or recorte_bgr.size == 0:
        return None, 0.0, False
    ocr = get_ocr()
    salida = ocr.predict(recorte_bgr)
    if not salida:
        return None, 0.0, False
    res = salida[0]
    textos = res.get("rec_texts", [])
    scores = res.get("rec_scores", [])

    candidatos = []
    for t, s in zip(textos, scores):
        limpio = limpiar_texto(t)
        if limpio:
            candidatos.append((limpio, float(s)))
    if not candidatos:
        return None, 0.0, False

    # 1) Preferir fragmentos con formato de patente valido (mayor confianza).
    validos = [(t, s) for t, s in candidatos if es_patente_valida(t)]
    if validos:
        texto, conf = max(validos, key=lambda x: x[1])
        return texto, conf, True

    # 2) Sin formato valido: descartar palabras conocidas y tomar el mejor.
    filtrados = [(t, s) for t, s in candidatos if t not in _PALABRAS_IGNORADAS]
    pool = filtrados or candidatos
    texto, conf = max(pool, key=lambda x: x[1])
    return texto, conf, False
