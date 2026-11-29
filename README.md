# Asistente de Reabastecimiento (MVP)

Asistente web que le dice a un negocio **qué productos reabastecer y cuántas unidades pedir**.
Combina un **modelo de Machine Learning** (scikit-learn), que decide qué productos necesitan
reposición, con un **modelo de lenguaje** (Google Gemini), que responde en lenguaje natural
a la pregunta del usuario.

> Es un MVP: los datos de stock y ventas son **simulados** (no hay base de datos conectada).

---

## 1. Cómo se usa

### Primera vez (en cada computadora)

1. Instalar Python 3.10 o superior (en Windows, tildar *"Add Python to PATH"*).
2. En la carpeta del proyecto, instalar las dependencias:
   ```bash
   python -m pip install -r requirements.txt
   ```
3. Crear el archivo de configuración a partir de la plantilla:
   ```bash
   copy .env.example .env        # Windows
   cp .env.example .env          # Mac / Linux
   ```
4. Abrir `.env` y pegar la API key de Gemini (se crea gratis en https://aistudio.google.com/apikey):
   ```
   GEMINI_API_KEY=AIzaSy...
   ```
   El archivo `.env` **no se sube a GitHub** (está en `.gitignore`).

### Cada vez que se quiera usar

1. Levantar el servidor y dejar la terminal abierta:
   ```bash
   python stockAiServ.py
   ```
   Debe aparecer `Running on http://127.0.0.1:5000`.
2. Abrir en el navegador **http://127.0.0.1:5000/test**
   (también funciona abriendo `templates/test_ai.html` con doble clic).
3. Escribir un **Cliente ID** (ej. `cliente1`) y una pregunta (ej. *¿Qué productos necesito
   reabastecer esta semana?*) y presionar **Preguntar**.
4. Para apagar el servidor: `Ctrl + C` en la terminal.

### Configuración opcional (`.env`)

| Variable | Para qué sirve | Valor por defecto |
|---|---|---|
| `GEMINI_API_KEY` | API key de Google Gemini (**obligatoria**) | — |
| `GEMINI_MODEL` | Modelo(s) preferido(s), separados por coma | `gemini-3.8-flash` |

---

## 2. Arquitectura

```
 Navegador (test_ai.html)
        │  POST /preguntar/<cliente_id>   {"pregunta": "..."}
        ▼
 Servidor Flask (stockAiServ.py)
        │
        ├─ 1. generar_datos_cliente()        → tabla de stock simulada del cliente
        ├─ 2. obtener_modelo_para_cliente()  → RandomForest (carga o entrena modelos/modelo_<cliente>.pkl)
        ├─ 3. obtener_informe_restock()      → qué reabastecer y cuánto pedir
        └─ 4. responder_con_gemini()         → Gemini redacta la respuesta
        │
        ▼
 JSON {"respuesta": "...", "tabla": [...]}  → se muestra en la página
```

### Archivos

| Archivo | Qué hace |
|---|---|
| `stockAiServ.py` | Servidor Flask: datos, modelo de ML, informe y conexión con Gemini |
| `templates/test_ai.html` | Interfaz web (formulario + respuesta) |
| `modelos/modelo_<cliente>.pkl` | Modelo entrenado de cada cliente (se genera solo) |
| `requirements.txt` | Dependencias de Python |
| `.env.example` | Plantilla de configuración (el `.env` real no se sube) |
| `_redisconnect.py`, `test_redis.py`, `limpiezaRedis.py` | Pruebas de conexión a una base Redis Cloud. **No los usa el servidor** y esa base ya no existe |

---

## 3. Cómo funciona el código (`stockAiServ.py`)

### 3.1 Configuración (inicio del archivo)
- `load_dotenv(...)` lee el archivo `.env` y carga `GEMINI_API_KEY` (y opcionalmente `GEMINI_MODEL`).
- Si falta la key, el servidor no arranca y muestra un mensaje explicando qué hacer.
- `app = Flask(__name__)` crea el servidor web; `CORS(app)` permite que la página funcione
  aunque se abra como archivo (`file://`).
- `gemini_client = genai.Client(...)` crea el cliente de Gemini con un **timeout de 60 s**.

### 3.2 Datos simulados — `generar_datos_cliente(cliente_id)`
- Usa el ID del cliente como **semilla** del generador aleatorio
  (`zlib.crc32("cliente1")`), así cada cliente tiene datos distintos pero **siempre los mismos**.
- Genera 10 productos fijos (Mouse, Teclado, Monitor, …) con:
  - `stock_actual`: entero entre 5 y 49
  - `ventas_ultimos_7_dias`: entero entre 3 y 29
- Calcula la etiqueta `reabastecer = stock_actual < ventas_ultimos_7_dias`
  (el stock no alcanza para otra semana igual). Es la "respuesta correcta" para entrenar al modelo.

### 3.3 Modelo de ML — `obtener_modelo_para_cliente(cliente_id, df)`
- Busca `modelos/modelo_<cliente>.pkl`.
  - Si existe y es compatible → lo carga.
  - Si no existe o es de otra versión de scikit-learn → entrena un **RandomForestClassifier**
    con las columnas `stock_actual` y `ventas_ultimos_7_dias` para predecir `reabastecer`,
    y lo guarda.
- Cada cliente tiene su propio modelo.

### 3.4 Informe — `obtener_informe_restock(df, model)` y `calcular_cantidad_a_pedir(...)`
- El modelo predice qué productos reabastecer.
- Para cada uno calcula cuánto pedir:
  **`cantidad = ventas × 2 × 1.2 − stock`** (cubrir 2 semanas de ventas + 20 % de margen,
  menos lo que ya hay; nunca negativo).
- Devuelve un texto tipo: `- Router: pedir 47 unidades (stock: 5, ventas: 22)`.

### 3.5 Agente de IA — `responder_con_gemini(pregunta, tabla, informe)`
- Arma un *prompt* con: rol de experto en stock + tabla de inventario + informe del modelo + pregunta.
- Lo envía a Gemini con una estrategia de **tolerancia a fallos**:
  1. Prueba los modelos de `GEMINI_MODEL` (por defecto `gemini-3.8-flash`), hasta **3 intentos**
     si Gemini está saturado (error 503) o con límite de uso (429), esperando entre intentos.
  2. Si fallan, `obtener_modelos_alternativos()` pide a Google la **lista de modelos disponibles
     para la key**, se queda con los de texto y prueba hasta 6, **alternando familias**
     (flash → flash-lite → pro). Si responde uno alternativo, se aclara al final de la respuesta.
  3. Si la key es inválida (400/401/403) no sigue probando.
  4. Si ningún modelo responde, devuelve igual el **informe del modelo de ML** con un aviso.
     Así la demo nunca queda sin respuesta.

### 3.6 Rutas web
- `POST /preguntar/<cliente_id>`: recibe `{"pregunta": "..."}`, ejecuta los pasos 3.2 → 3.5 y
  responde `{"respuesta": "...", "tabla": [...]}`.
- `GET /test`: sirve la página `test_ai.html`.

### 3.7 La página — `templates/test_ai.html`
- Formulario con Cliente ID y pregunta.
- Al presionar **Preguntar** hace un `fetch` al servidor y muestra la respuesta.
- Si se abrió con doble clic (`file://`), envía la consulta a `http://127.0.0.1:5000`.
- Muestra "Consultando..." mientras espera y un mensaje claro si el servidor no responde.

---

## 4. Limitaciones conocidas (MVP)

- **Datos simulados**: no hay base de datos; el siguiente paso sería reemplazar
  `generar_datos_cliente` por una consulta a una base con el stock y las ventas reales.
- **Modelo con pocos datos**: se entrena con 10 productos por cliente, por lo que puede
  equivocarse en casos cercanos. Además aprende una regla que podría calcularse directamente;
  con datos reales podría incorporar más variables (estacionalidad, tiempos de entrega, etc.).
- **Dependencia de Gemini**: en el plan gratuito los modelos pueden estar saturados (503);
  por eso existen los reintentos, los modelos alternativos y el informe de respaldo.
- Si cambian los datos de un cliente, hay que **borrar su `.pkl`** para que se reentrene.

---

## 5. Cambios realizados para volver a ponerlo en funcionamiento

El proyecto original había dejado de funcionar. Estos fueron los problemas y sus soluciones:

| # | Problema | Solución |
|---|---|---|
| 1 | La página mostraba *"Error al consultar el agente"* al abrirla con doble clic: no llegaba al servidor | El HTML detecta `file://` y apunta a `http://127.0.0.1:5000`; muestra el error real y "Consultando..." |
| 2 | La API key de Gemini estaba escrita en el código (y ya no era válida) | Se lee desde el archivo `.env` (con `python-dotenv`), que no se sube a GitHub. Plantilla en `.env.example` |
| 3 | El modelo `gemini-1.5-pro` fue retirado y luego `gemini-2.5-flash` dejó de estar disponible | Modelo por defecto `gemini-3.8-flash`, configurable con `GEMINI_MODEL` |
| 4 | La librería `google-generativeai` dejó de tener soporte y la consulta quedaba colgada | Migración a la librería oficial actual `google-genai`, con timeout de 60 s |
| 5 | Gemini respondía 503 (modelo saturado) | Reintentos automáticos, modelos alternativos detectados automáticamente y respaldo con el informe local |
| 6 | El `.pkl` guardado con scikit-learn 1.7 generaba advertencias en versiones nuevas | Si el `.pkl` es de otra versión, se reentrena y se vuelve a guardar |
| 7 | Los datos de un cliente cambiaban en cada reinicio (`hash()` de Python es aleatorio por ejecución) | Semilla fija con `zlib.crc32(cliente_id)` |
| 8 | No había lista de dependencias | Se agregó `requirements.txt` y `.gitignore` |

### Pendientes recomendados
- La contraseña de Redis sigue escrita en `_redisconnect.py`; si se vuelve a usar Redis,
  moverla al `.env` y cambiarla.
- La respuesta de Gemini viene en Markdown (`**negritas**`) y la página la muestra como texto plano.
