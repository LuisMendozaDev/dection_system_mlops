# Arquitectura MLOps: Sistema de Detección de Anomalías en Motores Diésel Marinos

## 1. Visión General

Este proyecto implementa un sistema completo de MLOps (Machine Learning Operations) para la predicción y detección de anomalías en motores generadores diésel marinos. La arquitectura integra ingesta de datos, almacenamiento, entrenamiento, inferencia, monitoreo y despliegue automático.

## 2. Diagrama Arquitectónico (Mermaid)

```mermaid
graph TB
    subgraph "Data Ingestion"
        SENSORS["🔌 Sensores del Motor<br/>(RPM, Temp, Presión)"]
        KAFKA["Kafka/MQTT<br/>Real-time Stream"]
        SENSORS -->|Pub/Sub| KAFKA
    end
    
    subgraph "Data Lake & Feature Store"
        RAW_DATA["Data Lake<br/>(S3/MinIO)<br/>Raw Data"]
        FEATURE_STORE["Feature Store<br/>(BigQuery/TimescaleDB)<br/>Processed Features"]
        KAFKA -->|Batch/Stream| RAW_DATA
        RAW_DATA -->|Feature Eng| FEATURE_STORE
    end
    
    subgraph "Training Pipeline (CI/Airflow)"
        DATA_PREP["Data Prep<br/>Validation"]
        TRAIN["Model Training<br/>(PyCaret/XGBoost)"]
        EVAL["Evaluation<br/>(MSE, MAE, R²)"]
        COMPARE["Compare vs Baseline<br/>(MLflow)"]
        REGISTER["Register Model<br/>MLflow Staging"]
        DATA_PREP --> TRAIN --> EVAL --> COMPARE --> REGISTER
    end
    
    subgraph "Drift Monitoring (CT)"
        DRIFT_CHECK["EvidentlyAI<br/>Drift Detection"]
        CONCEPT_DRIFT["Concept Drift<br/>(> 0.2)"]
        DATA_DRIFT["Data Drift<br/>(> 0.1)"]
        PERF_DRIFT["Performance Drift<br/>(MSE +30%)"]
        TRIGGER_RETRAIN["Trigger Retraining<br/>if Thresholds Exceeded"]
        DRIFT_CHECK --> CONCEPT_DRIFT & DATA_DRIFT & PERF_DRIFT --> TRIGGER_RETRAIN
    end
    
    subgraph "Model Registry & MLflow"
        MLFLOW["MLflow Tracking Server<br/>(Experiments, Runs, Artifacts)"]
        REGISTRY["Model Registry<br/>(Development/Staging/Production)"]
        MLFLOW --> REGISTRY
    end
    
    subgraph "Inference & API"
        PROD_MODEL["Production Model<br/>(BEST_MODEL_FILE)"]
        FASTAPI["FastAPI Service<br/>/analyze_full<br/>/predict<br/>/train"]
        CACHE["Cache Layer<br/>(Redis)"]
        REGISTRY -->|Load| PROD_MODEL
        PROD_MODEL --> FASTAPI
        FASTAPI --> CACHE
    end
    
    subgraph "Monitoring & Observability"
        PROMETHEUS["Prometheus<br/>(Metrics Scraper)"]
        GRAFANA["Grafana<br/>(Dashboards)"]
        ALERT["Alerting<br/>(Rules)"]
        FASTAPI -->|/metrics| PROMETHEUS
        PROMETHEUS --> GRAFANA & ALERT
    end
    
    subgraph "Deployment (CD/Kubernetes)"
        DOCKER["Docker Image<br/>(GHCR/Docker Hub)"]
        K8S_CANARY["Kubernetes Canary<br/>(10-20% traffic)"]
        K8S_SHADOW["Shadow Deployment<br/>(Mirror traffic)"]
        K8S_PROD["Production Pods<br/>(80-90% traffic)"]
        DOCKER --> K8S_CANARY
        K8S_CANARY -.->|Traffic Split| K8S_SHADOW & K8S_PROD
    end
    
    subgraph "CI/CD Pipeline (GitHub Actions)"
        GITHUB["GitHub Repository"]
        CI["CI Pipeline<br/>(Lint, Test, Validate)"]
        CD["CD Pipeline<br/>(Build, Push, Deploy)"]
        GITHUB -->|on: push/PR| CI
        CI -->|on: release| CD
        CD --> DOCKER
    end
    
    FEATURE_STORE -.->|Train Data| TRAIN
    FEATURE_STORE -.->|Prod Data| FASTAPI
    FEATURE_STORE -.->|Baseline Data| DRIFT_CHECK
    TRIGGER_RETRAIN -.->|Activate| TRAIN
    CD -.->|Deploy| K8S_PROD

    style SENSORS fill:#e1f5ff
    style KAFKA fill:#e1f5ff
    style RAW_DATA fill:#fff3e0
    style FEATURE_STORE fill:#fff3e0
    style DATA_PREP fill:#f3e5f5
    style TRAIN fill:#f3e5f5
    style EVAL fill:#f3e5f5
    style COMPARE fill:#f3e5f5
    style REGISTER fill:#f3e5f5
    style MLFLOW fill:#c8e6c9
    style FASTAPI fill:#bbdefb
    style PROMETHEUS fill:#ffe0b2
    style GRAFANA fill:#ffe0b2
    style DOCKER fill:#ffccbc
    style K8S_PROD fill:#ffccbc
```

## 3. Componentes Principales

### 3.1 Data Ingestion Layer
- **Sensores Físicos**: RPM, Presión de Aceite, Presión de Combustible, Temperaturas (Escape, Aceite, Agua, Aire), KW, Amperios, Frecuencia, Voltaje de Batería
- **Protocolo**: Kafka/MQTT para streaming en tiempo real
- **Frecuencia**: Datos cada 1-5 minutos

### 3.2 Data Lake & Feature Store
- **Almacenamiento Crudo**: S3/MinIO (datos sin procesar con timestamp)
- **Feature Store**: TimescaleDB o BigQuery (features pre-calculadas)
- **Características Computadas**:
  - Factor de Carga (KW / Potencia_Max)
  - Deltas temporales (dKW, dRPM, dAmperios)
  - Promedios móviles (5/10 min)
  - Interacciones (KW × RPM, Voltaje × Amperios)

### 3.3 Training Pipeline (CI con GitHub Actions)
- **Triggers**: Push a `main`, creación de PR, o manual
- **Pasos**:
  1. Lint (flake8, black)
  2. Tests unitarios (pytest)
  3. Validación de datos (Pandera schemas)
  4. Entrenamiento automático
  5. Evaluación (MSE, MAE, R²)
  6. Comparación vs modelo baseline
  7. Si mejora: registro en MLflow "Staging"
  8. Construcción de imagen Docker

### 3.4 Continuous Training (CT con Airflow)
- **Ejecuta diariamente** (airflow DAG)
- **Detección de Drift**:
  - Data Drift > 0.1 (PSI sobre features)
  - Concept Drift > 0.2 (cambio en distribución de predicciones)
  - Performance Drift: MSE aumenta > 30%
- **Acciones**:
  - Si algún drift excede threshold → reentrenamiento automático
  - Evaluación del nuevo modelo
  - Registro en MLflow
  - Activación del pipeline CD si aprobado

### 3.5 Drift Monitoring (EvidentlyAI)
- **Monitoreo Continuo**: Input drift, target drift, concept drift, performance drift
- **Métricas**:
  - PSI (Population Stability Index)
  - Kullback-Leibler Divergence
  - Predicción drift (diferencia en distribución de anomalías)
- **Exportación**: Prometheus metrics para visualización en Grafana

### 3.6 Model Registry (MLflow)
- **Estados**: Development → Staging → Production
- **Tracking**: Parámetros, métricas, artifacts (modelos, resid_stats)
- **Versionado**: Cada run tiene ID único, permite rollback

### 3.7 Inference & API (FastAPI)
- **Endpoints**:
  - `POST /analyze_full`: análisis con forecast de mantenimiento
  - `POST /predict`: predicción pura
  - `POST /train/run_now`: entrenamiento sincrónico (dev)
  - `GET /metrics`: métricas Prometheus
- **Caching**: Redis para predicciones frecuentes (mismo input)

### 3.8 Deployment (CD con Kubernetes)
- **Estrategia Canary**: 10-20% tráfico a nueva versión, 80-90% a versión estable
- **Estrategia Shadow**: Mirror de tráfico a versión canary (sin impacto en usuarios)
- **Rollout**: Gradual con health checks, rollback automático si falla

### 3.9 Observability (Prometheus + Grafana)
- **Métricas**:
  - Latencia de API
  - Tasa de error
  - Drift scores (PSI, KL divergence)
  - Métricas del modelo (MSE, MAE)
  - Health checks (modelos cargados)
- **Dashboards**: Grafana con alertas automáticas

## 4. Flujo de Datos End-to-End

1. **Ingesta**: Sensores → Kafka → Data Lake (S3/MinIO)
2. **Preparación**: Feature engineering → Feature Store (TimescaleDB)
3. **Entrenamiento**: CI (GitHub Actions) + CT (Airflow) entrenan modelos, MLflow registra
4. **Evaluación**: Drift monitoring con EvidentlyAI detecta degradación
5. **Inferencia**: API FastAPI carga modelo de MLflow, predice
6. **Observabilidad**: Prometheus rasguña métricas, Grafana visualiza
7. **Despliegue**: CD automático en Kubernetes con canary deployment

## 5. Stack Tecnológico

| Componente          | Tecnología              |
|---------------------|-------------------------|
| Data Ingestion      | Kafka, MQTT             |
| Data Lake           | S3, MinIO               |
| Feature Store       | TimescaleDB, BigQuery   |
| Training            | PyCaret, XGBoost        |
| Model Tracking      | MLflow                  |
| Drift Monitoring    | EvidentlyAI             |
| API                 | FastAPI                 |
| Cache               | Redis                   |
| Orchestration       | Airflow                 |
| CI/CD               | GitHub Actions          |
| Container Registry  | GHCR, Docker Hub        |
| Deployment          | Kubernetes              |
| Service Mesh        | Istio (para canary)     |
| Observability       | Prometheus + Grafana    |
| Alerting            | Grafana/AlertManager    |

## 6. Consideraciones de Seguridad

- **Secrets**: GitHub Secrets para credenciales, Kubernetes Secrets para API keys
- **RBAC**: Kubernetes RBAC para acceso a pods
- **Auditoría**: MLflow tracking UI + Prometheus metricas para auditoría
- **Encriptación**: TLS para comunicación entre servicios

## 7. Escalabilidad

- **Horizontal**: Kubernetes auto-scaling basado en CPU/memoria
- **Vertical**: Feature store optimizado para queries frecuentes
- **Caché**: Redis para predicciones frecuentes
- **Batch**: Predicciones batch nightly para análisis histórico

