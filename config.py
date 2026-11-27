"""Configuracion central del lector de patentes (ALPR).

Aqui van los parametros ajustables. Configura la URL de la camara y la
API key en el archivo .env (ver .env.example).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

# --- Camara ---
RTSP_URL = os.getenv("RTSP_URL", "").strip()
NOMBRE_CAMARA = os.getenv("NOMBRE_CAMARA", "camara1")

# --- Modelo de Roboflow (detección de la placa) ---
# model_id con formato "proyecto/version"
MODEL_ID = "patentes-chile-75aam/3"
CONFIDENCE = 0.40            # umbral minimo de confianza de la detección (0-1)
OCR_MIN_CONF = 0.50          # confianza minima del OCR para aceptar una lectura

# --- Control de procesamiento (para no saturar) ---
# Solo procesamos cuando hay movimiento, y como maximo 1 vez cada N segundos.
MIN_SEGUNDOS_ENTRE_PROCESOS = 1.0
AREA_MINIMA_MOVIMIENTO = 1500   # pixeles de movimiento para disparar el proceso
FRAMES_BUFFER_NITIDEZ = 6       # frames recientes entre los que se elige el mas nitido

# --- Deduplicación (no leer 50 veces la misma patente) ---
COOLDOWN_PATENTE_SEG = 30       # no repetir la misma patente dentro de esta ventana

# --- Cache de modelos de PaddleOCR ---
# En Windows, usa una ruta sin tildes para evitar problemas al cargar los modelos.
PADDLE_CACHE_DIR = os.getenv("PADDLE_PDX_CACHE_HOME", r"C:\Users\Public\pdx_cache")

# --- Rutas de salida ---
DIR_SALIDAS = "salidas"
DIR_CAPTURAS = "salidas/capturas"   # frame completo anotado de cada lectura
DB_PATH = "salidas/patentes.db"     # base de datos SQLite (incluye el recorte como BLOB)
