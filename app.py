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
# ==============================================================================
app.config['SQLALCHEMY_DATABASE_URI'] = 'mysql+pymysql://root:root@localhost/db_proyecto_g6'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
ma = Marshmallow(app)

# ==============================================================================
# 1. MODELO DE BASE DE DATOS (Tabla V3 - Simplificada sin Región)
# ==============================================================================
class HistorialMigracionV3(db.Model):
    __tablename__ = 'historial_v3' 
    
    id = db.Column(db.Integer, primary_key=True)
    sexo = db.Column(db.String(50))
    departamento = db.Column(db.String(100))
    nacionalidad_input = db.Column(db.String(100))
    estado_civil = db.Column(db.String(50))
    
    # Solo nuestras 2 predicciones activas
    pred_macro_calidad = db.Column(db.String(100))
    pred_edad = db.Column(db.String(100))

# ==============================================================================
# 2. ESQUEMAS DE SERIALIZACIÓN (Marshmallow)
# ==============================================================================
class HistorialSchema(ma.Schema):
    id = ma.Integer()
    sexo = ma.String()
    departamento = ma.String()
    nacionalidad_input = ma.String()
    estado_civil = ma.String()
    pred_macro_calidad = ma.String()
    pred_edad = ma.String()

historial_schema = HistorialSchema()
historiales_schema = HistorialSchema(many=True)

with app.app_context():
    db.create_all()
    print('✅ Tabla historial_v3 creada en MySQL (Sin Región)')

# ==============================================================================
# 3. CARGA DE LOS 2 MODELOS ACTIVOS
# ==============================================================================
try:
    # Especialista 1: Trámite (Macro Calidad)
    modelo_calidad = joblib.load('./model/modelo_final_api.pkl')
    cols_calidad = joblib.load('./model/columnas_final_api.pkl')

    # Especialista 2: Edad
    modelo_edad = joblib.load('./model/modelo_edad_api.pkl')
    cols_edad = joblib.load('./model/columnas_edad_api.pkl')
    print('✅ Los 2 Modelos de ML (Trámite y Edad) fueron cargados correctamente')
except Exception as e:
    print(f'⚠️ Error al cargar modelos: {e}')

# ==============================================================================
# 4. RUTAS (ENDPOINTS) DE LA API
# ==============================================================================

@app.route('/api/perfilador', methods=['POST'])
def generar_perfil_migratorio():
    try:
        datos = request.json
        sexo = datos.get('sexo', '').upper()
        departamento = datos.get('departamento', '').upper()
        nacionalidad = datos.get('nacionalidad', '').upper()
        estado_civil = datos.get('estado_civil', '').upper()

        edad_base = "MAYOR DE EDAD" 

        # --- PREDICCIÓN 1: TRÁMITE (MACRO CALIDAD) ---
        df_calidad = pd.DataFrame([{
            'SEXO': sexo, 'EDAD': edad_base, 'DEPARTAMENTO_BENEFICIARIO': departamento,
            'NACIONALIDAD': nacionalidad, 'ESTADO_CIVIL': estado_civil,
            'PERFIL_SOCIAL': f"{nacionalidad}_{estado_civil}",
            'PERFIL_DEMO': f"{sexo}_{edad_base}"
        }])
        df_cal_enc = pd.get_dummies(df_calidad).reindex(columns=cols_calidad, fill_value=0)
        resultado_calidad = modelo_calidad.predict(df_cal_enc)[0]

        # --- PREDICCIÓN 2: EDAD (MAYOR/MENOR) ---
        df_edad = pd.DataFrame([{
            'SEXO': sexo, 'DEPARTAMENTO_BENEFICIARIO': departamento,
            'NACIONALIDAD': nacionalidad, 'ESTADO_CIVIL': estado_civil,
            'MACRO_CALIDAD': resultado_calidad, 'PERFIL_SOCIAL': f"{nacionalidad}_{estado_civil}"
        }])
        df_edad_enc = pd.get_dummies(df_edad).reindex(columns=cols_edad, fill_value=0)
        resultado_edad = modelo_edad.predict(df_edad_enc)[0]

        # Guardar en BD
        nuevo_registro = HistorialMigracionV3(
            sexo=sexo, departamento=departamento, 
            nacionalidad_input=nacionalidad, estado_civil=estado_civil,
            pred_macro_calidad=resultado_calidad, 
            pred_edad=resultado_edad
        )
        db.session.add(nuevo_registro)
        db.session.commit()

        # Respuesta JSON
        return jsonify({
            "mensaje": "Perfil Migratorio analizado con éxito.",
            "perfil_ia": {
                "1_motivo_estimado": resultado_calidad,
                "2_clasificacion_edad": resultado_edad
            },
            "datos_auditados": historial_schema.dump(nuevo_registro)
        }), 201

    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/api/historial', methods=['GET'])
def obtener_historial():
    registros = HistorialMigracionV3.query.all()
    return jsonify(historiales_schema.dump(registros)), 200

if __name__ == '__main__':
    app.run(debug=True, port=5000)