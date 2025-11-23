import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = os.path.join(PACKAGE_ROOT, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
# Cambiamos el directorio de modelos al folder raíz `models` según solicitud
MODEL_DIR = os.path.join(PACKAGE_ROOT, "models")

# Directorio para MLflow (local, basado en archivos)
MLFLOW_TRACKING_URI = os.path.join(PACKAGE_ROOT, "mlruns")
EXPERIMENT_NAME = "Ship_Engine_Optimization"

os.makedirs(MODEL_DIR, exist_ok=True)

FEATURES = [
    'KW', 'RPM', 'Temp_Aire', 'Presion_Combustible', 
    'Voltaje_Bateria', 'Frecuencia', 'is_port', 'is_sailing'
]

# Reglas de Negocio / Límites Físicos (Hard Limits)
# Todo lo que esté fuera de esto se considera error de sensor o estado imposible
PHYSICAL_RANGES = {
    "RPM": (1790, 1912),
    "Presion_Aceite": (40, 88),
    "Presion_Combustible": (25, 60), # Nota: Fabricante dice max 45, pero datos permiten hasta 60
    "Temp_Exosto": (220, 360),
    "Temp_Aceite": (40, 105),
    "Temp_Agua": (35, 95),
    "Temp_Aire": (0, 95),
    "Voltaje_Bateria": (23, 27),
    "Amperios": (0, 426),
    "KW": (0, 260),
    "Frecuencia": (59, 60.8)
}

TARGETS = ['Temp_Exosto', 'Presion_Aceite', 'Temp_Agua']

RAW_DATA_FILE = os.path.join(RAW_DATA_DIR, "df_gg1_minuta.csv")
print(RAW_DATA_FILE)
# Guardaremos el "mejor modelo" actual aquí para que la API lo consuma rápido
BEST_MODEL_FILE = os.path.join(MODEL_DIR, "production_models.joblib")
STATS_FILE = os.path.join(MODEL_DIR, "resid_stats.joblib")

# SQLite DB file para almacenar inputs y resultados de análisis
DB_FILE = os.path.join(DATA_DIR, "analyses.db")
os.makedirs(DATA_DIR, exist_ok=True)