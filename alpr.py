"""Stream RTSP en vivo: captura, reconexión automatica y lectura de patentes.

Procesa el video cuando hay movimiento, muestra las detecciones y evita
registrar de nuevo una patente dentro del intervalo de deduplicación.

Salir: tecla 'q' sobre la ventana de video.
"""

import os

# RTSP sobre TCP (mas estable que UDP). Debe fijarse ANTES de abrir cv2.VideoCapture.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import threading
import time
from collections import deque
from datetime import datetime

import cv2
import supervision as sv

import config
import db
import pipeline

_box = sv.BoxAnnotator()
_label = sv.LabelAnnotator()


class CamaraRTSP:
    """Lee el stream en un hilo aparte y guarda siempre el ULTIMO frame.

    Asi el procesamiento nunca arrastra frames viejos (evita el lag tipico de
    RTSP en OpenCV) y se reconecta solo si el stream se cae.
    """

    def __init__(self, url):
        self.url = url
        self.frame = None
        self.activo = True
        self.lock = threading.Lock()
        self.hilo = threading.Thread(target=self._loop, daemon=True)
        self.hilo.start()

    def _abrir(self):
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _loop(self):
        cap = self._abrir()
        while self.activo:
            ok, frame = cap.read()
            if not ok:
                print("[!] Stream caido. Reconectando en 3s...")
                cap.release()
                time.sleep(3)
                cap = self._abrir()
                continue
            with self.lock:
                self.frame = frame
        cap.release()

    def leer(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def cerrar(self):
        self.activo = False
        self.hilo.join(timeout=2)


def procesar(frame):
    """Detecta placas y hace OCR.

    Devuelve (detecciones, etiquetas, lecturas) donde cada lectura aceptada es
    (texto, conf_ocr, conf_det, recorte).
    """
    detecciones = pipeline.detectar(frame)
    etiquetas, lecturas = [], []
    for i in range(len(detecciones)):
        recorte = pipeline.recortar(frame, detecciones.xyxy[i])
        texto, conf, _ = pipeline.leer_placa(recorte)
        conf_det = float(detecciones.confidence[i])
        if texto and conf >= config.OCR_MIN_CONF:
            etiquetas.append(f"{texto} ({conf:.2f})")
            lecturas.append((texto, conf, conf_det, recorte))
        else:
            etiquetas.append("?")
    return detecciones, etiquetas, lecturas


def jpg_bytes(img):
    """Codifica una imagen BGR a bytes JPEG (para guardar como BLOB en la BD)."""
    ok, buf = cv2.imencode(".jpg", img)
    return buf.tobytes() if ok else None


def guardar_captura(patente, frame_anotado):
    """Guarda el frame completo anotado en disco. Devuelve la ruta."""
    os.makedirs(config.DIR_CAPTURAS, exist_ok=True)
    nombre = f"{datetime.now():%Y%m%d_%H%M%S}_{patente}.jpg"
    ruta = os.path.join(config.DIR_CAPTURAS, nombre)
    cv2.imwrite(ruta, frame_anotado)
    return ruta


def hay_movimiento(bg, frame):
    """True si el frame tiene movimiento relevante. Descarta sombras (MOG2=127)."""
    mascara = bg.apply(frame)
    _, mascara = cv2.threshold(mascara, 200, 255, cv2.THRESH_BINARY)
    return cv2.countNonZero(mascara) > config.AREA_MINIMA_MOVIMIENTO


def main():
    if not config.RTSP_URL:
        raise SystemExit("Configura RTSP_URL en .env para abrir la camara.")
    print("Conectando a la camara RTSP...")
    db.init_db()
    cam = CamaraRTSP(config.RTSP_URL)
    bg = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
    buffer = deque(maxlen=config.FRAMES_BUFFER_NITIDEZ)
    ultimo_proceso = 0.0
    ultima_vez = {}  # patente -> epoch de su ultimo registro (deduplicación)
    detecciones = sv.Detections.empty()
    etiquetas = []
    try:
        while True:
            frame = cam.leer()
            if frame is None:
                time.sleep(0.1)
                continue

            buffer.append(frame)
            movimiento = hay_movimiento(bg, frame)

            ahora = time.time()
            if movimiento and (ahora - ultimo_proceso) >= config.MIN_SEGUNDOS_ENTRE_PROCESOS:
                ultimo_proceso = ahora
                # de los frames recientes, procesar el MENOS borroso
                mejor = max(buffer, key=pipeline.nitidez)
                detecciones, etiquetas, lecturas = procesar(mejor)
                anotada = None  # frame completo anotado (se genera solo si hay que guardar)
                for texto, conf, conf_det, recorte in lecturas:
                    # deduplicación: no re-registrar la misma patente dentro del cooldown
                    if ahora - ultima_vez.get(texto, 0) < config.COOLDOWN_PATENTE_SEG:
                        continue
                    ultima_vez[texto] = ahora
                    if anotada is None:
                        anotada = _box.annotate(mejor.copy(), detecciones)
                        anotada = _label.annotate(anotada, detecciones, labels=etiquetas)
                    ruta_captura = guardar_captura(texto, anotada)
                    db.guardar_lectura(texto, conf, conf_det,
                                       recorte_img=jpg_bytes(recorte),
                                       ruta_captura=ruta_captura)
                    total = db.contar_apariciones(texto)
                    print(f"[REGISTRADA] {texto}  conf={conf:.2f}  (aparicion #{total})  cap={ruta_captura}")

            vis = frame.copy()
            if len(detecciones):
                vis = _box.annotate(vis, detecciones)
                vis = _label.annotate(vis, detecciones, labels=etiquetas)
            estado = "MOVIMIENTO" if movimiento else "quieto"
            color = (0, 255, 0) if movimiento else (180, 180, 180)
            cv2.putText(vis, estado, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            cv2.imshow("ALPR - patentes (q para salir)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.cerrar()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
