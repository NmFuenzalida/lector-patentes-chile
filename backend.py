"""Backend FastAPI del ALPR.

Corre el pipeline ALPR en un hilo en segundo plano (captura RTSP -> movimiento ->
detección -> OCR -> guardado en BD) y expone:
  - Video en vivo anotado (MJPEG):   GET /video
  - Estadisticas del dashboard:      GET /api/stats
  - Lista/busqueda de lecturas:      GET /api/lecturas?patente=&fecha=&limit=
  - Conteo de una patente:           GET /api/patentes/{patente}/apariciones
  - Recorte de la placa (BLOB):      GET /api/lecturas/{id}/recorte
  - Foto completa (captura):         GET /api/lecturas/{id}/captura
  - Documentacion interactiva:       GET /docs

Arrancar:
  .venv\\Scripts\\python.exe -m uvicorn backend:app --host 127.0.0.1 --port 8000

OJO: corre UNA conexion a la camara. No ejecutes alpr.py (ventana de escritorio)
y backend.py al mismo tiempo, o la camara puede rechazar la segunda conexion.
"""

import os

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import threading
import time
from collections import deque
from contextlib import asynccontextmanager

import cv2
import supervision as sv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse

import config
import db
import pipeline
from alpr import CamaraRTSP, guardar_captura, hay_movimiento, jpg_bytes, procesar

_box = sv.BoxAnnotator()
_label = sv.LabelAnnotator()

# Estado compartido entre el hilo del ALPR y los endpoints.
_estado = {"frame_jpg": None, "activo": True, "movimiento": False}
_lock = threading.Lock()


def _anotar(frame, detecciones, etiquetas, movimiento):
    vis = frame
    if len(detecciones):
        vis = _box.annotate(frame.copy(), detecciones)
        vis = _label.annotate(vis, detecciones, labels=etiquetas)
    txt = "MOVIMIENTO" if movimiento else "quieto"
    color = (0, 255, 0) if movimiento else (180, 180, 180)
    cv2.putText(vis, txt, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    return vis


def _worker():
    """Bucle del ALPR (igual que alpr.main pero headless: publica el frame en memoria)."""
    cam = CamaraRTSP(config.RTSP_URL)
    bg = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
    buffer = deque(maxlen=config.FRAMES_BUFFER_NITIDEZ)
    ultimo_proceso = 0.0
    ultima_vez = {}
    detecciones = sv.Detections.empty()
    etiquetas = []
    while _estado["activo"]:
        frame = cam.leer()
        if frame is None:
            time.sleep(0.1)
            continue

        buffer.append(frame)
        movimiento = hay_movimiento(bg, frame)
        ahora = time.time()
        if movimiento and (ahora - ultimo_proceso) >= config.MIN_SEGUNDOS_ENTRE_PROCESOS:
            ultimo_proceso = ahora
            mejor = max(buffer, key=pipeline.nitidez)
            detecciones, etiquetas, lecturas = procesar(mejor)
            anotada = None
            for texto, conf, conf_det, recorte in lecturas:
                if ahora - ultima_vez.get(texto, 0) < config.COOLDOWN_PATENTE_SEG:
                    continue
                ultima_vez[texto] = ahora
                if anotada is None:
                    anotada = _anotar(mejor, detecciones, etiquetas, True)
                ruta = guardar_captura(texto, anotada)
                db.guardar_lectura(texto, conf, conf_det,
                                   recorte_img=jpg_bytes(recorte), ruta_captura=ruta)

        vis = _anotar(frame, detecciones, etiquetas, movimiento)
        ok, buf = cv2.imencode(".jpg", vis)
        if ok:
            with _lock:
                _estado["frame_jpg"] = buf.tobytes()
                _estado["movimiento"] = movimiento
    cam.cerrar()


@asynccontextmanager
async def lifespan(app):
    db.init_db()
    if config.RTSP_URL:
        _estado["activo"] = True
        hilo = threading.Thread(target=_worker, daemon=True)
        hilo.start()
    try:
        yield
    finally:
        _estado["activo"] = False


app = FastAPI(title="ALPR Patentes API", version="1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


@app.get("/api/stats")
def stats():
    return db.estadisticas()


@app.get("/api/lecturas")
def lecturas(patente: str | None = None, fecha: str | None = None, limit: int = 50):
    return db.buscar(patente=patente, fecha=fecha, limit=limit)


@app.get("/api/patentes/{patente}/apariciones")
def apariciones(patente: str):
    return {"patente": patente.upper(), "apariciones": db.contar_apariciones(patente.upper())}


@app.get("/api/lecturas/{id_lectura}/recorte")
def recorte(id_lectura: int):
    data = db.recorte_de(id_lectura)
    if not data:
        raise HTTPException(404, "Recorte no encontrado")
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/lecturas/{id_lectura}/captura")
def captura(id_lectura: int):
    filas = db.buscar(limit=1000000)
    fila = next((f for f in filas if f["id"] == id_lectura), None)
    if not fila or not fila.get("ruta_captura") or not os.path.exists(fila["ruta_captura"]):
        raise HTTPException(404, "Captura no encontrada")
    return FileResponse(fila["ruta_captura"], media_type="image/jpeg")


def _mjpeg():
    while True:
        with _lock:
            frame = _estado["frame_jpg"]
        if frame is not None:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        time.sleep(0.04)


@app.get("/video")
def video():
    """Stream MJPEG del video en vivo anotado (usar en un <img src='/video'>)."""
    if not config.RTSP_URL:
        raise HTTPException(503, "Configura RTSP_URL para ver el video en vivo")
    return StreamingResponse(
        _mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame"
    )
