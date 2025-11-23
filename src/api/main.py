from fastapi import FastAPI, HTTPException, BackgroundTasks
# Agregar la raíz del proyecto al PYTHONPATH
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "..")))
from src.train.preprocessing import DataProcessor
from src.predictor.engine import ExperimentEngine  # moved to src.predictor
from src.api.schemas import SensorData
from src.config import RAW_DATA_FILE, BEST_MODEL_FILE
from src.db import init_db, save_analysis
from src.db import list_recent, get_stats
from src.models.maintenance import MaintenanceForecaster
import pandas as pd 
app = FastAPI(title="Ship AI Experimentation Platform", version="1.0")

@app.get("/")
def root():
    return {"message": "Bienvenido a Ship AI Experimentation Platform"}


@app.get('/estadisticas')
def estadisticas():
    try:
        stats = get_stats()
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

processor = DataProcessor()
# Ahora usamos el motor de experimentos
experiment_engine = ExperimentEngine() 
maintenance_engine = MaintenanceForecaster()
# Simulación de Base de Datos en Memoria (En prod usarías PostgreSQL/TimeScaleDB)
# Guardamos el historial de Health Index por 'engine_id' (asumiremos ID=1 por ahora)
history_buffer = {
    "timestamps": [], # Horas relativas: 0, 1, 2
    "health_scores": []
}
def run_training_task():
    """Tarea en segundo plano para no bloquear la API"""
    try:
        X, y = processor.get_train_data(RAW_DATA_FILE)
        experiment_engine.run_experiments(X, y)
        print("Experimentos finalizados. Nuevos modelos en producción.")
    except Exception as e:
        print(f"Error en entrenamiento: {e}")

# Inicializar DB (tablas) al arrancar la app
try:
    init_db()
    print("DB inicializada")
except Exception as e:
    print(f"No se pudo inicializar la DB: {e}")

@app.post("/train/experiments")
def trigger_experiments(background_tasks: BackgroundTasks):
    """
    Lanza una batería de experimentos.
    MLflow registrará XGBoost, Random Forest y Ridge.
    El mejor modelo reemplazará automáticamente al actual.
    """
    background_tasks.add_task(run_training_task)
    return {"message": "Experimentos iniciados en background. Revisa MLflow UI."}


@app.get("/train/status")
def train_status():
    """Estado simple del entrenamiento: comprobar existencia del artifact del mejor modelo."""
    try:
        if os.path.exists(BEST_MODEL_FILE):
            return {"status": "finished"}
        return {"status": "running_or_not_ready"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/train/run_now")
def run_training_now():
    """Ejecuta el entrenamiento de forma síncrona y devuelve resultado o error (útil para depuración)."""
    try:
        X, y = processor.get_train_data(RAW_DATA_FILE)
        resid_stats = experiment_engine.run_experiments(X, y)
        # Comprobar existencia del artifact
        ready = os.path.exists(BEST_MODEL_FILE)
        return {"status": "finished" if ready else "saved_but_not_found", "resid_stats_keys": list(resid_stats.keys())}
    except Exception as e:
        # Devolver traza corta para debugging
        raise HTTPException(status_code=500, detail=f"Error en entrenamiento: {str(e)}")

@app.post("/analyze_full")
def analyze_with_maintenance(telemetry: SensorData):
    """
    Endpoint completo: 
    1. Detecta anomalías actuales (físicas + IA).
    2. Calcula Índice de Salud Unificado.
    3. Predice Tiempo de Mantenimiento (RUL).
    """
    try:
        # 1. Obtener Diagnóstico de Sensores (Paso previo)
        input_dict = telemetry.dict()
        # ... (feature engineering igual que antes) ...
        input_dict['is_port'] = 1 if input_dict.get('Puerto') else 0
        input_dict['is_sailing'] = 1 if input_dict.get('Navegando_A') else 0

        anomaly_result = experiment_engine.predict_anomalies(input_dict)
        # Try to ensure artifacts are loaded and capture debug info if results empty
        model_load_error = None
        try:
            try:
                experiment_engine._load_artifacts()
            except Exception:
                # _load_artifacts may raise if files missing; ignore here, we'll collect debug info
                pass
        except Exception as e:
            model_load_error = str(e)
        
        # 2. Calcular Índice de Salud Instantáneo
        current_health = maintenance_engine.calculate_health_index(anomaly_result["details"])
        
        # 3. Actualizar Historial (Simulación de paso de tiempo)
        # En producción, esto se lee de DB. Aquí simulamos que cada request es +1 hora
        if len(history_buffer["timestamps"]) > 50: # Mantener ventana móvil
            history_buffer["timestamps"].pop(0)
            history_buffer["health_scores"].pop(0)
            
        new_time = history_buffer["timestamps"][-1] + 1 if history_buffer["timestamps"] else 0
        history_buffer["timestamps"].append(new_time)
        history_buffer["health_scores"].append(current_health)
        
        # 4. Predecir Mantenimiento
        rul_prediction = maintenance_engine.predict_rul(
            history_buffer["health_scores"], 
            history_buffer["timestamps"]
        )
        
        # 5. Construir Respuesta Unificada
        response = {
            "timestamp": str(pd.Timestamp.now()),
            "engine_status": anomaly_result["overall_status"], # Normal / Warning / Critical
            "maintenance_forecast": {
                "hours_until_failure": rul_prediction["rul_hours"],
                "health_condition": rul_prediction["status"],
                "current_degradation_level": f"{current_health:.2f} / 5.0"
            },
            "sensor_analysis": anomaly_result["details"]
        }
        
        # Añadir información de debugging si no hay detalles por sensor
        try:
            details_empty = not bool(anomaly_result.get('details'))
        except Exception:
            details_empty = True

        debug_info = {
            'best_model_file_exists': os.path.exists(BEST_MODEL_FILE),
            'loaded_model_keys': list(getattr(experiment_engine, 'production_models', {}).keys()),
            'resid_stats_keys': list(getattr(experiment_engine, 'resid_stats', {}).keys()),
            'model_load_error': model_load_error
        }

        if details_empty:
            response['debug'] = debug_info

        # Persistir input y resultado en la base de datos
        try:
            save_analysis(input_dict, response)
        except Exception as e:
            print(f"Warning: No se pudo guardar el análisis en DB: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
        return response
    
@app.get('/clasificaciones')
def get_clasificaciones(limit: int = 50):
    """Devuelve los últimos análisis registrados en la DB en el formato del modelo."""
    try:
        rows = list_recent(limit)
        # rows ya contienen: id, timestamp, engine_status, hours_until_failure, health_condition, result
        # Para compatibilidad con la UI, devolveremos una lista de dicts con campos clave
        out = []
        for r in rows:
            item = {
                'id': r.get('id'),
                'timestamp': r.get('timestamp'),
                'engine_status': r.get('engine_status'),
                'maintenance_forecast': r.get('result', {}).get('maintenance_forecast') if r.get('result') else None,
                'sensor_analysis': r.get('result', {}).get('sensor_analysis') if r.get('result') else None
            }
            out.append(item)
        return out
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    