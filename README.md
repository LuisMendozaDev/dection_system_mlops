# 🚢 Detección de Anomalías en Motores Diésel Marinos - Sistema MLOps

Sistema completo de **Machine Learning Operations (MLOps)** para predicción y detección de anomalías en motores generadores diésel marinos.

## 📋 Características

### 🤖 Machine Learning
- ✅ **Detección de Anomalías**: Identifica comportamientos anómalos en múltiples variables del motor
- ✅ **Predicción de Vida Útil**: Estima horas hasta fallos usando modelos de regresión
- ✅ **Análisis de Importancia**: Determina qué variables son más relevantes para cada predicción
- ✅ **PyCaret & XGBoost**: Entrenamiento automático y comparación de modelos

### 📊 Monitoreo de Drift
- ✅ **Data Drift Detection**: Detecta cambios en distribución de features (PSI, KL Divergence)
- ✅ **Concept Drift**: Identifica cambios en relación features→target
- ✅ **Performance Drift**: Monitorea degradación de métricas (MSE, MAE)
- ✅ **EvidentlyAI**: Integración completa para análisis de drift

### 🔄 CI/CD Pipeline
- ✅ **GitHub Actions CI**: Linting, tests, validación de datos, entrenamiento automático
- ✅ **GitHub Actions CD**: Despliegue canary en Kubernetes con rollback automático
- ✅ **Airflow CT**: Continuous Training diario con detección de drift y reentrenamiento

### 🚀 Infraestructura
- ✅ **Kubernetes**: Deployment con auto-scaling y health checks
- ✅ **Istio**: Canary deployment con traffic splitting (10%-90%-100%)
- ✅ **Docker**: Imagen optimizada multi-stage
- ✅ **MLflow**: Tracking de experimentos y registry de modelos

### 📈 Observabilidad
- ✅ **Prometheus**: Colección de métricas (latencia, error rate, drift)
- ✅ **Grafana**: Dashboards en tiempo real
- ✅ **Alerting**: Alertas automáticas para drift y degradación

## 📁 Estructura del Proyecto

Ver `docs/ARCHITECTURE.md` para diagrama completo.

## 🛠️ Instalación Rápida

### Desarrollo Local

```bash
git clone https://github.com/<user>/anomaly-detection.git
cd ship-generator-engine

python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate

pip install -r requirements.txt
pip install pycaret[full] evidently  # Necesarios para ML y monitoreo

pytest tests/ -v  # Ejecutar tests

uvicorn src.api.main:app --reload  # API en http://localhost:8000
streamlit run src/ui/streamlit_app.py  # UI en http://localhost:8501
```

### Docker Compose

```bash
docker-compose up -d
# API en http://localhost:8000
# Streamlit en http://localhost:8501
# MLflow en http://localhost:5000
```

### Kubernetes (Producción)

Ver `docs/DEPLOYMENT_GUIDE.md` para guía completa.

## 📊 Casos de Uso

### 1. Análisis de Anomalías en Tiempo Real

```bash
curl -X POST http://localhost:8000/analyze_full \
  -H "Content-Type: application/json" \
  -d '{
    "sensor_data": {
      "RPM": 1500,
      "Presion_Aceite": 40,
      "Temp_Agua": 85,
      "KW": 200
    }
  }'
```

### 2. Entrenar Modelos Automáticamente

Streamlit UI → Botón "Train Model" entrena nuevos modelos

### 3. Monitorear Drift

Airflow DAG ejecuta diariamente → detecta drift → retrain si necesario

## 📚 Documentación

- **[ARCHITECTURE.md](docs/ARCHITECTURE.md)**: Diagrama completo de arquitectura MLOps (Mermaid)
- **[MLOPS_INTEGRATION.md](docs/MLOPS_INTEGRATION.md)**: Integración entre componentes
- **[DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md)**: Guía de deployment en K8s

## 🔄 Flujos Automatizados

### CI: Entrenamiento Automático

```
git push → GitHub CI → Lint → Tests → Train → Docker Build → MLflow
```

### CD: Despliegue Canary

```
tag v1.0.0 → CD → Canary (10%) → Shadow → Stable (100%) → K8s
```

### CT: Continuous Training

```
Airflow Daily → Drift Detection → Retrain → MLflow → CD Trigger
```

## 🎯 Variables Monitoreadas

```
RPM, Presion_Aceite, Presion_Combustible, Temp_Exosto,
Temp_Aceite, Temp_Agua, Temp_Aire, Voltaje_Bateria,
Amperios, KW, Frecuencia
```

## 🚀 Ejecución Local

### 1. Iniciar el servidor FastAPI

Ejecuta el siguiente comando para iniciar el servidor backend:

```bash
uvicorn src.api.main:app --reload
```

El servidor estará disponible en [http://127.0.0.1:8000](http://127.0.0.1:8000).

### 2. Documentación de la API

Puedes acceder a la documentación interactiva de la API en:

- Swagger UI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Redoc: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

### 3. Iniciar la interfaz de usuario (Streamlit)

Ejecuta el siguiente comando para iniciar la interfaz de usuario:

```bash
streamlit run src/ui/streamlit_app.py
```

La interfaz estará disponible en [http://localhost:8501](http://localhost:8501).

## Estructura del Proyecto

```
ship-generator-engine/
├── data/                # Directorios para datos
├── docs/                # Documentación adicional
├── notebooks/           # Jupyter Notebooks para análisis
├── reports/             # Reportes generados
├── src/                 # Código fuente
│   ├── api/             # Implementación de la API
│   ├── data/            # Preprocesamiento de datos
│   ├── models/          # Modelos de predicción
│   ├── ui/              # Interfaz de usuario (Streamlit)
├── requirements.txt     # Dependencias del proyecto
├── Dockerfile           # Configuración para contenedores Docker
```

## Notas adicionales

- Asegúrate de que el archivo `mlruns` esté configurado correctamente para MLflow.
- Si tienes problemas con las rutas en Windows, verifica que las barras estén correctamente configuradas (`/` en lugar de `\`).

## Contribuciones

Si deseas contribuir a este proyecto, por favor abre un issue o envía un pull request.

## Licencia

Este proyecto está bajo la licencia MIT.

