import os
import time
import zlib
import warnings
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from sklearn.ensemble import RandomForestClassifier
import joblib
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Cargar variables desde el archivo .env que está junto a este script (no se sube a GitHub)
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# ================
# CONFIGURACIÓN FLASK
# ================
app = Flask(__name__)
CORS(app)

# ========================
# CONFIGURAR GEMINI API
# ========================
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise EnvironmentError(
        "⚠️ Falta GEMINI_API_KEY. Copiá .env.example como .env y poné tu API key ahí."
    )
# Modelos preferidos, separados por coma. Ej: set GEMINI_MODEL=gemini-3.8-flash,otro-modelo
# Si todos fallan, se prueban automáticamente otros modelos Gemini disponibles para la API key.
GEMINI_MODELS = [m.strip() for m in os.environ.get("GEMINI_MODEL", "gemini-3.8-flash").split(",") if m.strip()]
MAX_MODELOS_ALTERNATIVOS = 6
_modelos_alternativos = None


def obtener_modelos_alternativos():
    """Pide a Google la lista de modelos Gemini de texto disponibles para esta key (se calcula una sola vez)."""
    global _modelos_alternativos
    if _modelos_alternativos is not None:
        return _modelos_alternativos

    excluir = ("embedding", "tts", "image", "audio", "live", "vision", "robotics", "computer-use")
    candidatos = []
    try:
        for m in gemini_client.models.list():
            nombre = (m.name or "").removeprefix("models/")
            acciones = m.supported_actions or []
            if not nombre.startswith("gemini") or "generateContent" not in acciones:
                continue
            if any(x in nombre for x in excluir) or nombre in GEMINI_MODELS:
                continue
            candidatos.append(nombre)
    except Exception as e:
        print(f"No se pudo obtener la lista de modelos de Gemini: {e}")
        return []

    def familia(nombre):
        if "lite" in nombre:
            return "flash-lite"
        if "flash" in nombre:
            return "flash"
        if "pro" in nombre:
            return "pro"
        return "otro"

    # Dentro de cada familia: versiones estables antes que preview/exp, y las más nuevas primero
    candidatos.sort(reverse=True)
    candidatos.sort(key=lambda n: 1 if ("preview" in n or "exp" in n) else 0)
    grupos = {}
    for nombre in candidatos:
        grupos.setdefault(familia(nombre), []).append(nombre)

    # Alternar entre familias (flash, flash-lite, pro, ...): si una familia está saturada, la otra quizás no
    orden_familias = ["flash", "flash-lite", "pro", "otro"]
    elegidos = []
    while len(elegidos) < MAX_MODELOS_ALTERNATIVOS and any(grupos.get(f) for f in orden_familias):
        for f in orden_familias:
            if grupos.get(f) and len(elegidos) < MAX_MODELOS_ALTERNATIVOS:
                elegidos.append(grupos[f].pop(0))
    _modelos_alternativos = elegidos
    print(f"Modelos alternativos de Gemini: {_modelos_alternativos}")
    return _modelos_alternativos
# timeout en milisegundos: si Gemini no responde en 60 s, se devuelve un error en vez de quedar trabado
gemini_client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60_000))

# ===========================
# DATOS FAKE POR CLIENTE
# ===========================
def generar_datos_cliente(cliente_id):
    np.random.seed(zlib.crc32(cliente_id.encode()))  # semilla fija: mismos datos en cada ejecución
    productos = [
        "Mouse", "Teclado", "Monitor", "Auriculares", "Laptop",
        "Tablet", "Impresora", "Router", "Webcam", "Disco externo"
    ]
    df = pd.DataFrame({
        "producto": productos,
        "stock_actual": np.random.randint(5, 50, size=len(productos)),
        "ventas_ultimos_7_dias": np.random.randint(3, 30, size=len(productos)),
    })
    df["reabastecer"] = df["stock_actual"] < df["ventas_ultimos_7_dias"]
    return df

# ===========================
# MODELO POR CLIENTE
# ===========================
def obtener_modelo_para_cliente(cliente_id, df_cliente):
    modelo_path = f"modelos/modelo_{cliente_id}.pkl"
    model = None
    if os.path.exists(modelo_path):
        try:
            with warnings.catch_warnings():
                # pkl guardado con otra versión de scikit-learn: tratarlo como error y reentrenar
                warnings.simplefilter("error")
                model = joblib.load(modelo_path)
        except Exception:
            model = None
    if model is None:
        X = df_cliente[["stock_actual", "ventas_ultimos_7_dias"]]
        y = df_cliente["reabastecer"]
        model = RandomForestClassifier()
        model.fit(X, y)
        os.makedirs("modelos", exist_ok=True)
        joblib.dump(model, modelo_path)
    return model

# ========================
# INFORME RESTOCK
# ========================
def calcular_cantidad_a_pedir(stock, ventas):
    proyeccion = int(ventas * 2 * 1.2)
    return max(0, proyeccion - stock)

def obtener_informe_restock(df_cliente, model):
    X = df_cliente[["stock_actual", "ventas_ultimos_7_dias"]]
    predicciones = model.predict(X)
    df_cliente["prediccion_restock"] = predicciones

    sugerencias = df_cliente[df_cliente["prediccion_restock"] == True]
    if sugerencias.empty:
        return "No hay productos que necesiten reabastecimiento por el momento."

    detalles = "📦 Productos sugeridos para reabastecer:\n"
    for _, row in sugerencias.iterrows():
        cantidad = calcular_cantidad_a_pedir(row["stock_actual"], row["ventas_ultimos_7_dias"])
        detalles += f"- {row['producto']}: pedir {cantidad} unidades (stock: {row['stock_actual']}, ventas: {row['ventas_ultimos_7_dias']})\n"
    return detalles

# ========================
# AGENTE GEMINI
# ========================
def responder_con_gemini(pregunta_usuario, tabla, info_restock):
    try:
        prompt = f"""
Sos un experto en gestión de stock y reabastecimiento.
Respondé la siguiente pregunta basada en la información que te doy.

Datos de inventario:
{tabla}

Informe de restock:
{info_restock}

Pregunta del usuario:
{pregunta_usuario}
        """.strip()

    except Exception as e:
        return f"⚠️ Error al armar la consulta: {e}"

    ultimo_error = None

    def probar(modelo, intentos):
        nonlocal ultimo_error
        for intento in range(intentos):
            try:
                response = gemini_client.models.generate_content(model=modelo, contents=prompt)
                return response.text
            except Exception as e:
                ultimo_error = e
                print(f"Gemini falló con {modelo}: error {getattr(e, 'code', '') or e}")
                if getattr(e, "code", None) in (400, 401, 403):
                    raise  # API key inválida o sin permisos: otro modelo no lo arregla
                if getattr(e, "code", None) == 404 and _modelos_alternativos and modelo in _modelos_alternativos:
                    _modelos_alternativos.remove(modelo)  # modelo retirado: no volver a probarlo
                # 503 (saturado) o 429 (límite de uso): esperar y reintentar; otros errores: pasar al siguiente modelo
                if getattr(e, "code", None) in (429, 503) and intento < intentos - 1:
                    time.sleep(2 * (intento + 1))
                    continue
                return None
        return None

    try:
        # 1) Modelos preferidos, con reintentos
        for modelo in GEMINI_MODELS:
            texto = probar(modelo, intentos=3)
            if texto:
                return texto
        # 2) Otros modelos Gemini disponibles para la key, un intento cada uno
        for modelo in obtener_modelos_alternativos():
            texto = probar(modelo, intentos=1)
            if texto:
                return f"{texto}\n\n(Respondido con el modelo alternativo {modelo})"
    except Exception:
        pass  # error de key/permisos: se informa abajo

    # Si Gemini no está disponible, igual se devuelve el informe calculado por el modelo de ML
    return (
        f"⚠️ Gemini no está disponible en este momento (error {getattr(ultimo_error, 'code', '') or ultimo_error}).\n\n"
        f"Informe generado por el modelo local:\n{info_restock}"
    )

# ========================
# RUTA PRINCIPAL
# ========================
@app.route('/preguntar/<cliente_id>', methods=['POST'])
def preguntar(cliente_id):
    data = request.get_json()
    pregunta = data.get("pregunta", "")

    if not pregunta:
        return jsonify({"error": "Falta el campo 'pregunta'."}), 400

    df_cliente = generar_datos_cliente(cliente_id)
    model = obtener_modelo_para_cliente(cliente_id, df_cliente)
    info = obtener_informe_restock(df_cliente, model)

    # ✅ Convertir a tabla para mostrar al usuario o agente
    tabla_dict = df_cliente[["producto", "stock_actual", "ventas_ultimos_7_dias"]].to_dict(orient="records")

    respuesta = responder_con_gemini(pregunta, tabla=tabla_dict, info_restock=info)

    return jsonify({
        "respuesta": respuesta,
        "tabla": tabla_dict
    })

# ========================
# INICIO
# ========================

@app.route("/test")
def test():
    return render_template("test_ai.html")


if __name__ == '__main__':
    app.run(debug=True)
