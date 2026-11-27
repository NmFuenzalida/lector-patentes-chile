"""Persistencia de las lecturas de patentes en SQLite.

SQLite es una base de datos SQL en UN SOLO archivo (sin servidor). Toda la
logica de guardado/consulta vive aqui, asi migrar a la nube mas adelante
(Postgres / Supabase) solo implica reescribir este modulo, no el resto del codigo.

Tabla `lecturas`:
    id, patente, confianza_ocr, confianza_det, camara, fecha_hora, fecha, hora,
    recorte_img (BLOB: el JPEG del recorte de la placa), ruta_captura (frame completo en disco)
"""

import os
import sqlite3
from datetime import datetime

import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS lecturas (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    patente         TEXT    NOT NULL,
    confianza_ocr   REAL,
    confianza_det   REAL,
    camara          TEXT,
    fecha_hora      TEXT    NOT NULL,   -- ISO 8601 (ordenable)
    fecha           TEXT    NOT NULL,   -- YYYY-MM-DD (agrupar por dia)
    hora            TEXT    NOT NULL,   -- HH:MM:SS
    recorte_img     BLOB,              -- JPEG del recorte de la placa
    ruta_captura    TEXT               -- frame completo anotado, en disco
);
CREATE INDEX IF NOT EXISTS idx_patente ON lecturas(patente);
CREATE INDEX IF NOT EXISTS idx_fecha   ON lecturas(fecha);
"""


def _conectar():
    os.makedirs(os.path.dirname(config.DB_PATH), exist_ok=True)
    con = sqlite3.connect(config.DB_PATH)
    con.executescript(_SCHEMA)  # CREATE IF NOT EXISTS: garantiza que la tabla exista
    return con


def init_db():
    """Crea la tabla y los indices si no existen. Llamar al arrancar."""
    _conectar().close()


def guardar_lectura(patente, confianza_ocr, confianza_det, recorte_img=None,
                    ruta_captura=None, camara=None):
    """Inserta una lectura con la fecha/hora actual. Devuelve el id nuevo.

    `recorte_img`: bytes del JPEG del recorte (se guarda como BLOB).
    `ruta_captura`: ruta del frame completo guardado en disco.
    """
    ahora = datetime.now()
    con = _conectar()
    cur = con.execute(
        "INSERT INTO lecturas "
        "(patente, confianza_ocr, confianza_det, camara, fecha_hora, fecha, hora, recorte_img, ruta_captura) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            patente,
            round(float(confianza_ocr), 3),
            round(float(confianza_det), 3),
            camara if camara is not None else config.NOMBRE_CAMARA,
            ahora.isoformat(timespec="seconds"),
            ahora.strftime("%Y-%m-%d"),
            ahora.strftime("%H:%M:%S"),
            sqlite3.Binary(recorte_img) if recorte_img is not None else None,
            ruta_captura,
        ),
    )
    con.commit()
    nuevo_id = cur.lastrowid
    con.close()
    return nuevo_id


def recorte_de(id_lectura):
    """Devuelve los bytes (JPEG) del recorte de una lectura, o None."""
    con = _conectar()
    fila = con.execute(
        "SELECT recorte_img FROM lecturas WHERE id = ?", (id_lectura,)
    ).fetchone()
    con.close()
    return bytes(fila[0]) if fila and fila[0] is not None else None


def contar_apariciones(patente):
    """Cuantas veces se ha registrado una patente (para la interfaz)."""
    con = _conectar()
    (n,) = con.execute(
        "SELECT COUNT(*) FROM lecturas WHERE patente = ?", (patente,)
    ).fetchone()
    con.close()
    return n


def ultimas(limite=20):
    """Ultimas lecturas registradas (para mostrar en la interfaz)."""
    return buscar(limit=limite)


def buscar(patente=None, fecha=None, limit=50):
    """Busca lecturas con filtros opcionales. Devuelve lista de dicts (sin el BLOB)."""
    con = _conectar()
    con.row_factory = sqlite3.Row
    sql = (
        "SELECT id, patente, confianza_ocr, confianza_det, camara, "
        "fecha_hora, fecha, hora, ruta_captura FROM lecturas WHERE 1=1"
    )
    params = []
    if patente:
        sql += " AND patente LIKE ?"
        params.append(f"%{patente.upper()}%")
    if fecha:
        sql += " AND fecha = ?"
        params.append(fecha)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    filas = con.execute(sql, params).fetchall()
    con.close()
    return [dict(f) for f in filas]


def estadisticas():
    """Resumen para los 'cards' del dashboard: total, patentes unicas, lecturas de hoy."""
    con = _conectar()
    total = con.execute("SELECT COUNT(*) FROM lecturas").fetchone()[0]
    unicas = con.execute("SELECT COUNT(DISTINCT patente) FROM lecturas").fetchone()[0]
    hoy = con.execute(
        "SELECT COUNT(*) FROM lecturas WHERE fecha = date('now','localtime')"
    ).fetchone()[0]
    con.close()
    return {"total": total, "patentes_unicas": unicas, "hoy": hoy}
