# 1. Importaciones
from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# 2. Carga
try:
    # Carga el archivo .joblib de tu disco duro/servidor
    MODELO = joblib.load("modelo_fraude.joblib")
    print("Modelo cargado exitosamente para predicciones.")
except Exception as e:
    # Si la carga falla (ej. el archivo no está), el servidor avisa
    print(f"Error cargando el modelo: {e}")
    MODELO = None

@app.route('/predict_fraude', methods=['POST'])
def predict():
    """Endpoint para recibir una transacción y predecir si es fraudulenta."""

    if MODELO is None:
        return jsonify({'error': 'Modelo no disponible en el servidor.'}), 500

    # 1. Recibir datos del usuario
    try:
        data = request.get_json(force=True) # Espera un JSON con Time, V1, V2... Amount
    except:
        return jsonify({'error': 'Formato JSON inválido.'}), 400

    # 2. Transformar los datos
    try:
        # Convierte el JSON (que es un diccionario) en un DataFrame
        input_df = pd.DataFrame([data]) 
        
        # 3. Predecir
        prediccion = MODELO.predict(input_df)
        probabilidad = MODELO.predict_proba(input_df)[0][1] # Probabilidad de ser Fraude
            
        # 4. Devolver el resultado
        resultado = {
            'prediction': int(prediccion[0]), 
            'is_fraud': bool(prediccion[0]),
            'probability_of_fraud': float(probabilidad)
        }
        return jsonify(resultado)

    except Exception as e:
        # Maneja errores si faltan columnas o el JSON está incompleto
        return jsonify({'error': f'Error en el procesamiento: {e}'}), 400

# Línea de ejecución (solo para pruebas locales)
if __name__ == '__main__':
    app.run(debug=True)
