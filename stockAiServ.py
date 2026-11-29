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
    raise EnvironmentError("⚠️ Falta la variable de entorno GEMINI_API_KEY.")
# Se pueden poner varios modelos separados por coma; si uno está saturado se prueba el siguiente.
# Ej: set GEMINI_MODEL=gemini-3.8-flash,otro-modelo
GEMINI_MODELS = [m.strip() for m in os.environ.get("GEMINI_MODEL", "gemini-3.8-flash").split(",") if m.strip()]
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
    for modelo in GEMINI_MODELS:
        for intento in range(3):
            try:
                response = gemini_client.models.generate_content(model=modelo, contents=prompt)
                return response.text
            except Exception as e:
                ultimo_error = e
                # 503 (saturado) o 429 (límite de uso): esperar y reintentar; otros errores: no tiene sentido reintentar
                if getattr(e, "code", None) in (429, 503):
                    time.sleep(2 * (intento + 1))
                    continue
                break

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
