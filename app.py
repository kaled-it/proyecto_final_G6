import pandas as pd
import joblib
from flask import Flask, request, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_marshmallow import Marshmallow
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# ==============================================================================
# CONFIGURACIÓN DE LA BASE DE DATOS (MySQL)
# Usuario 'root', Clave 'root', Base de datos 'db_proyecto_g6'
# ==============================================================================
# Usamos pymysql como driver de conexión
app.config['SQLALCHEMY_DATABASE_URI'] = 'mysql+pymysql://root:root@localhost/db_proyecto_g6'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
ma = Marshmallow(app)

# ==============================================================================
# 1. MODELO DE BASE DE DATOS (Tabla SQLAlchemy)
# ==============================================================================
class HistorialMigracion(db.Model):
    __tablename__ = 'historial_predicciones'
    
    id = db.Column(db.Integer, primary_key=True)
    sexo = db.Column(db.String(50), nullable=False)
    edad = db.Column(db.Integer, nullable=False)
    departamento = db.Column(db.String(100), nullable=False)
    nacionalidad = db.Column(db.String(100), nullable=False)
    estado_civil = db.Column(db.String(50), nullable=False)
    macro_calidad = db.Column(db.String(100), nullable=False) # Guardará el resultado de la IA

    def __init__(self, sexo, edad, departamento, nacionalidad, estado_civil, macro_calidad):
        self.sexo = sexo
        self.edad = edad
        self.departamento = departamento
        self.nacionalidad = nacionalidad
        self.estado_civil = estado_civil
        self.macro_calidad = macro_calidad

# ==============================================================================
# 2. ESQUEMAS DE SERIALIZACIÓN (Marshmallow)
# ==============================================================================
# ==============================================================================
# 2. ESQUEMAS DE SERIALIZACIÓN (Marshmallow)
# ==============================================================================
class HistorialSchema(ma.Schema):
    id = ma.Integer()
    sexo = ma.String()
    edad = ma.Integer()
    departamento = ma.String()
    nacionalidad = ma.String()
    estado_civil = ma.String()
    macro_calidad = ma.String()

historial_schema = HistorialSchema()
historiales_schema = HistorialSchema(many=True)

# Crear las tablas automáticamente si no existen
with app.app_context():
    db.create_all()
    print('✅ Tablas en base de datos MySQL verificadas/creadas')

# ==============================================================================
# 3. CARGA DEL MODELO DE MACHINE LEARNING Y LÓGICA PREDICTIVA
# ==============================================================================
# Mueve los archivos .pkl que descargaste de Colab a una carpeta 'model' en tu proyecto
try:
    modelo_gb = joblib.load('./model/modelo_final_api.pkl')
    columnas_modelo = joblib.load('./model/columnas_final_api.pkl')
    print('✅ Modelo ML cargado correctamente')
except Exception as e:
    print(f'⚠️ Error al cargar modelo ML: {e}')

def predecir_macro_calidad(sexo, edad, departamento, nacionalidad, estado_civil):
    """ Función que transforma los inputs y ejecuta el modelo """
    
    # 1. Convertir los datos a un DataFrame de 1 sola fila
    input_data = pd.DataFrame([{
        'SEXO': sexo,
        'EDAD': edad,
        'DEPARTAMENTO_BENEFICIARIO': departamento,
        'NACIONALIDAD': nacionalidad,
        'ESTADO_CIVIL': estado_civil
    }])

    # 2. Replicar el Feature Engineering (Igual que en el entrenamiento)
    input_data['PERFIL_SOCIAL'] = input_data['NACIONALIDAD'] + "_" + input_data['ESTADO_CIVIL']
    input_data['PERFIL_DEMO'] = input_data['SEXO'] + "_" + input_data['EDAD'].astype(str)

    # 3. Convertir texto a columnas dummy (0s y 1s)
    input_encoded = pd.get_dummies(input_data)

    # 4. ALINEACIÓN CRUCIAL: Como el usuario envía solo 1 fila, get_dummies creará pocas columnas.
    # Reindex fuerza a que el dataframe tenga todas las columnas del entrenamiento, rellenando con 0 las que faltan.
    input_alineado = input_encoded.reindex(columns=columnas_modelo, fill_value=0)

    # 5. Ejecutar predicción
    prediccion = modelo_gb.predict(input_alineado)
    return prediccion[0]

# ==============================================================================
# 4. RUTAS (ENDPOINTS) DE LA API
# ==============================================================================

@app.route('/api/predecir', methods=['POST'])
def predecir_y_guardar():
    try:
        # Recibir JSON desde el frontend (Django u otro)
        datos = request.json
        sexo = datos['sexo'].upper()
        edad = int(datos['edad'])
        departamento = datos['departamento'].upper()
        nacionalidad = datos['nacionalidad'].upper()
        estado_civil = datos['estado_civil'].upper()

        # Obtener predicción de la Inteligencia Artificial
        resultado_prediccion = predecir_macro_calidad(sexo, edad, departamento, nacionalidad, estado_civil)

        # Registrar en la base de datos MySQL
        nuevo_registro = HistorialMigracion(
            sexo, edad, departamento, nacionalidad, estado_civil, resultado_prediccion
        )
        db.session.add(nuevo_registro)
        db.session.commit()

        # Devolver respuesta de éxito y el resultado de la IA
        return jsonify({
            "mensaje": "Predicción procesada y almacenada.",
            "prediccion": resultado_prediccion,
            "datos_guardados": historial_schema.dump(nuevo_registro)
        }), 201

    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/api/historial', methods=['GET'])
def obtener_historial():
    """ Devuelve todos los registros analizados históricamente """
    todos_los_registros = HistorialMigracion.query.all()
    return jsonify(historiales_schema.dump(todos_los_registros)), 200

if __name__ == '__main__':
    app.run(debug=True, port=5000)