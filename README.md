# Lector de patentes chilenas

Este proyecto partió en junio de 2026 como un experimento de una tarde para aprender visión por computador. Tenía una webcam guardada y quería darle una segunda vida con una aplicación que pudiera leer patentes chilenas. Me imaginaba que, más adelante, podría servir en la portería de un condominio para consultar el historial de paso de un vehículo.

Las pruebas del prototipo se hicieron con una cámara IP por RTSP. Alcancé a obtener una lectura en vivo, guardar registros en SQLite y exponerlos mediante una API. La conexión directa de una webcam USB y el panel web quedaron pendientes.

## Cómo funciona

1. **Elegir un fotograma.** OpenCV detecta movimiento y selecciona el fotograma más nítido de los últimos capturados. La conexión RTSP se reintenta si se cae. [Captura y procesamiento de video](alpr.py)
2. **Detectar la placa y leer los caracteres.** El detector preentrenado de Roboflow localiza la placa. PaddleOCR lee el recorte y el código prioriza el texto que coincide con un patrón de patente. El registro en vivo usa un umbral de confianza y todavía puede aceptar lecturas fuera del patrón. [Detección y OCR](pipeline.py)
3. **Registrar y consultar.** El código espera 30 segundos antes de volver a guardar la misma lectura. SQLite conserva la fecha, las dos puntuaciones de confianza y el recorte. La captura completa queda en disco. FastAPI expone el video anotado, el historial y el conteo de apariciones. [Persistencia](db.py) · [API](backend.py)

El aprendizaje principal fue separar la detección de la lectura. El primer modelo responde dónde está la placa, el segundo intenta leerla y el código decide cuándo guardar el resultado. La inferencia se ejecuta localmente. El detector es **Patentes Chile**, de Pablo Delgadillo, versión `patentes-chile-75aam/3`. [Modelo y atribución en Roboflow Universe](https://universe.roboflow.com/pablo-delgadillo/patentes-chile-75aam)

## Ejemplo con datos ficticios

Imagina que un auto pasa frente a la cámara y el OCR lee **ZXZZ00**. Si se capta la misma patente unos segundos después, se conserva una sola lectura. Si vuelve a pasar fuera del intervalo de 30 segundos y se detecta de nuevo, queda un segundo registro. Una persona en portería podría consultar la patente y revisar el recorte de cada lectura.

```text
GET /api/patentes/ZXZZ00/apariciones
{"patente":"ZXZZ00","apariciones":2}

GET /api/lecturas?patente=ZXZZ00
GET /api/lecturas/2/recorte
```

Las respuestas ilustran el recorrido. La base local empieza vacía.

## Probar en local

El entorno de desarrollo fue **Windows con Python 3.12 y CPU**. Ejecuta estos comandos en PowerShell desde la carpeta del repositorio.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps opencv-contrib-python==4.10.0.84
Copy-Item .env.example .env
```

El último paso de instalación deja activa la variante de OpenCV con soporte para la ventana de escritorio, ya que varias dependencias instalan variantes que comparten el módulo `cv2`.

- **Explorar la API sin cámara.** Deja `RTSP_URL` vacía y ejecuta el siguiente comando. Abre [la documentación interactiva](http://127.0.0.1:8000/docs) para consultar estadísticas o lecturas.

  ```powershell
  .\.venv\Scripts\python.exe -m uvicorn backend:app --host 127.0.0.1 --port 8000
  ```

- **Procesar una foto propia.** Configura `ROBOFLOW_API_KEY` en `.env`. El primer uso necesita acceso a los pesos de Roboflow y PaddleOCR. Usa una ruta de caché sin tildes si PaddleOCR tiene problemas al cargar sus modelos.

  ```powershell
  .\.venv\Scripts\python.exe test_imagenes.py "C:\ruta\foto.jpg"
  ```

  Las imágenes anotadas se guardan en `salidas/test/`.

- **Probar una cámara IP.** Configura también `RTSP_URL` en `.env`. Usa el comando de la API para ver el flujo en `/video` o ejecuta `.\.venv\Scripts\python.exe alpr.py` para abrir la ventana de OpenCV y salir con `q`. Usa un modo a la vez si la cámara limita las conexiones simultáneas.

La API del prototipo carece de autenticación. Ejecútala en `127.0.0.1` al probarla. Usa imágenes propias o autorizadas. Las capturas y las lecturas se guardan localmente.

## Dónde quedó

En una comprobación con una placa sintética, el OCR confundió dos ceros con la letra O y aun así devolvió una confianza alta. Quedaron pendientes una evaluación sistemática de la lectura con distintas distancias e iluminación y la validación en una portería.
