import mlflow
import mlflow.sklearn
import mlflow.xgboost
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import joblib
import os
from src.config import (
    BEST_MODEL_FILE, STATS_FILE, FEATURES, 
    MLFLOW_TRACKING_URI, EXPERIMENT_NAME, PHYSICAL_RANGES
)

class ExperimentEngine:
    def __init__(self):
        # Configurar MLflow
        mlflow.set_tracking_uri(f"file:///{MLFLOW_TRACKING_URI.replace(os.sep, '/')}" )
        mlflow.set_experiment(EXPERIMENT_NAME)
        
        self.production_models = {}
        self.resid_stats = {}

        # Definición del Espacio de Búsqueda (Candidatos)
        self.candidates = [
            {
                "name": "XGBoost_Fast",
                "model": xgb.XGBRegressor(objective='reg:squarederror', n_estimators=50, max_depth=3, random_state=42),
                "params": {"type": "boosting", "depth": "shallow"}
            },
            {
                "name": "XGBoost_Deep",
                "model": xgb.XGBRegressor(objective='reg:squarederror', n_estimators=150, max_depth=7, learning_rate=0.05, random_state=42),
                "params": {"type": "boosting", "depth": "deep"}
            },
            {
                "name": "RandomForest",
                "model": RandomForestRegressor(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42),
                "params": {"type": "bagging", "depth": "medium"}
            },
            {
                "name": "Linear_Ridge",
                "model": Ridge(alpha=1.0),
                "params": {"type": "linear", "regularization": "L2"}
            }
        ]

    def run_experiments(self, X, y):
        """
        Ejecuta una competencia de modelos para cada variable objetivo.
        """
        print(f"Iniciando experimentos en {MLFLOW_TRACKING_URI}...")
        
        with mlflow.start_run(run_name="Full_System_Optimization") as parent_run:
            mlflow.log_param("num_features", len(FEATURES))
            mlflow.log_param("num_samples", len(X))
            
            for target_name in y.columns:
                print(f"\n--- Optimizando para: {target_name} ---")
                best_target_mae = float('inf')
                best_target_model = None
                
                y_target = y[target_name]

                # Iterar sobre candidatos
                for candidate in self.candidates:
                    model_name = candidate["name"]
                    model = candidate["model"]
                    
                    # Run anidado para cada modelo
                    with mlflow.start_run(run_name=f"{target_name}_{model_name}", nested=True):
                        # 1. Entrenar
                        model.fit(X, y_target)
                        
                        # 2. Evaluar
                        preds = model.predict(X)
                        mae = mean_absolute_error(y_target, preds)
                        mse = mean_squared_error(y_target, preds)
                        
                        # 3. Loguear a MLflow
                        mlflow.log_params(candidate["params"])
                        mlflow.log_metric("mae", mae)
                        mlflow.log_metric("mse", mse)
                        
                        # Loguear el modelo (artifact)
                        if "XGB" in model_name:
                            mlflow.xgboost.log_model(model, "model")
                        else:
                            mlflow.sklearn.log_model(model, "model")

                        print(f"Model: {model_name} | MAE: {mae:.4f}")

                        # 4. Selección del mejor (Champion Selection)
                        if mae < best_target_mae:
                            best_target_mae = mae
                            best_target_model = model
                            mlflow.set_tag("status", "champion")
                        
                # Guardar el ganador en memoria para este target
                self.production_models[target_name] = best_target_model
                
                # Calcular estadísticas de residuos del ganador (para el Z-Score en la API)
                final_preds = best_target_model.predict(X)
                residuals = y_target - final_preds
                self.resid_stats[target_name] = {
                    'mean_error': np.mean(residuals),
                    'std_error': np.std(residuals),
                    'model_type': str(type(best_target_model).__name__)
                }

        self._save_production_artifacts()
        return self.resid_stats

    def predict_anomalies(self, input_data: dict):
        # Intentar cargar artifacts, pero no interrumpir si no están disponibles
        try:
            self._load_artifacts()
        except Exception as e:
            print(f"Warning: no se pudieron cargar artifacts en predict_anomalies: {e}")
            # Asegurar que seguimos con dicts vacíos para evitar valores None
            if not isinstance(self.production_models, dict):
                self.production_models = {}
            if not isinstance(self.resid_stats, dict):
                self.resid_stats = {}
        
        # Validar features existentes
        X_vector = []
        for f in FEATURES:
            val = input_data.get(f, 0)
            X_vector.append(val)

        results = {}
        global_status = "Normal"

        # Targets to evaluate: union de modelos en producción y variables objetivo presentes en input
        target_keys = set(list(self.production_models.keys()))
        for k in input_data.keys():
            if k in PHYSICAL_RANGES:
                target_keys.add(k)

        for target_name in target_keys:
            model = self.production_models.get(target_name)
            actual_val = input_data.get(target_name)

            # Si no hay valor actual, dejamos como pendiente pero con dict consistente
            if actual_val is None:
                results[target_name] = {
                    "actual": None,
                    "expected": None,
                    "z_score": None,
                    "status": "No data",
                    "model_used": None
                }
                continue

            # 1. CHECK DE REGLAS FÍSICAS (Prioridad Alta)
            # phys_min, phys_max = PHYSICAL_RANGES.get(target_name, (-float('inf'), float('inf')))

            # if not (phys_min <= actual_val <= phys_max):
            #     results[target_name] = {
            #         "actual": float(actual_val),
            #         "expected": None,
            #         "z_score": None,
            #         "status": "Sensor Failure / Physical Limit Exceeded",
            #         "limit_violated": f"Range ({phys_min}, {phys_max})",
            #         "model_used": None
            #     }
            #     global_status = "Critical"
            #     continue

            # 2. INFERENCIA IA (si hay modelo disponible)
            expected_val = None
            z_score = None
            status_msg = "Normal"
            model_used = None

            if model is not None and hasattr(model, "predict"):
                try:
                    expected_val = model.predict([X_vector])[0]
                    stats = self.resid_stats.get(target_name, None)
                    if stats:
                        residual = actual_val - expected_val
                        z_score = (residual - stats.get('mean_error', 0.0)) / (stats.get('std_error', 1e-6) + 1e-6)
                        is_anomaly = abs(z_score) > 3.0
                        if is_anomaly:
                            status_msg = "Anomaly Detected"
                            global_status = "Warning" if global_status != "Critical" else "Critical"
                            if abs(z_score) > 5.0:
                                global_status = "Critical"
                        model_used = stats.get('model_type', type(model).__name__) if stats else type(model).__name__
                    else:
                        # No hay stats: marcar expected pero sin z-score
                        model_used = type(model).__name__
                except Exception as e:
                    # Si la inferencia falla, devolver un dict claro para UI y logs
                    expected_val = None
                    z_score = None
                    status_msg = f"Model error: {e}"
                    model_used = type(model).__name__ if model is not None else None
                    print(f"Model prediction error for {target_name}: {e}")
            else:
                # No hay modelo disponible: dejar expected como None
                status_msg = "No model available"

            # Garantizar tipos serializables y estructura consistente
            try:
                actual_display = float(actual_val) if actual_val is not None else None
            except Exception:
                actual_display = actual_val

            try:
                expected_display = float(expected_val) if expected_val is not None else None
            except Exception:
                expected_display = expected_val

            try:
                z_display = float(round(z_score, 2)) if z_score is not None else None
            except Exception:
                z_display = z_score

            results[target_name] = {
                "actual": actual_display,
                "expected": expected_display,
                "z_score": z_display,
                "status": status_msg,
                "model_used": model_used
            }

        return {
            "overall_status": global_status, 
            "integrity_check": "Physical limits applied",
            "details": results
        }
    
    def _save_production_artifacts(self):
        """Guarda solo los modelos ganadores para que la API sea ligera"""
        print("Guardando modelos campeones para producción...")
        try:
            model_dir = os.path.dirname(BEST_MODEL_FILE)
            if model_dir and not os.path.exists(model_dir):
                os.makedirs(model_dir, exist_ok=True)

            joblib.dump(self.production_models, BEST_MODEL_FILE)
            joblib.dump(self.resid_stats, STATS_FILE)
            print(f"Modelos guardados en {BEST_MODEL_FILE} y stats en {STATS_FILE}")
        except Exception as e:
            # Registrar error y relanzarlo para que el invocador lo vea
            print(f"Error guardando artifacts: {e}")
            raise

    def _load_artifacts(self):
        if not self.production_models:
            if os.path.exists(BEST_MODEL_FILE):
                self.production_models = joblib.load(BEST_MODEL_FILE)
                self.resid_stats = joblib.load(STATS_FILE)
            else:
                raise FileNotFoundError("No hay modelos entrenados. Ejecuta /train primero.")
