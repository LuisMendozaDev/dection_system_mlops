# MLOps Integration & Implementation Guide

## Visión General

Se ha construido una arquitectura **completa y profesional de MLOps** para un sistema de predicción y detección de anomalías en motores diésel marinos. Esta guía explica qué se hizo, cómo se integra con el código existente y cómo fluyen los datos y procesos entre componentes.

---

## 1. Qué Se Construyó

### 1.1 Documentación & Arquitectura

**Archivo**: `docs/ARCHITECTURE.md`

- **Diagrama Mermaid**: Visualización completa del flujo de datos, desde ingesta de sensores hasta despliegue en Kubernetes
- **Componentes**: 9 capas arquitectónicas (ingesta, almacenamiento, entrenamiento, monitoreo, inferencia, observabilidad, despliegue)
- **Stack Tecnológico**: Kafka, S3, TimescaleDB, PyCaret, MLflow, FastAPI, Airflow, EvidentlyAI, Prometheus, Grafana, Kubernetes, GitHub Actions

---

### 1.2 Monitoreo de Drift

**Archivo**: `src/monitoring/drift_monitor.py`

**Funcionalidad:**
- **DriftMonitor**: Clase central que detecta:
  - **Data Drift** (PSI & KL Divergence): cambios en distribución de features
  - **Concept Drift**: cambios en relación features→target
  - **Performance Drift**: degradación de métricas (MSE, MAE)
  
- **Thresholds Configurables**:
  ```python
  DRIFT_THRESHOLDS = {
      'data_drift': 0.1,        # PSI > 0.1 = drift
      'concept_drift': 0.2,     # Score > 0.2 = drift
      'performance_drift': 0.3, # 30% aumento en MSE
  }
  ```

- **Features Monitoreados**:
  ```
  RPM, Presion_Aceite, Presion_Combustible, Temp_Exosto, Temp_Aceite,
  Temp_Agua, Temp_Aire, Voltaje_Bateria, Amperios, KW, Frecuencia
  ```

- **Exportación**:
  - JSON: reportes completos
  - Prometheus: métricas para Grafana
  - Alertas automáticas cuando thresholds se exceden

- **Integración con Código Existente**:
  ```python
  # En src/api/main.py o scripts de Airflow:
  from src.monitoring.drift_monitor import DriftMonitor
  
  monitor = DriftMonitor(reference_data=datos_baseline)
  report = monitor.generate_drift_report(current_data)
  
  # Exportar a Prometheus para Grafana
  monitor.export_prometheus_metrics(report, '/metrics/drift.txt')
  ```

---

### 1.3 Pipeline CI (GitHub Actions)

**Archivo**: `.github/workflows/ci.yml`

**Stages (en orden)**:

1. **Lint & Code Quality** (flake8, black, isort)
2. **Unit Tests** (pytest con cobertura)
3. **Data Validation** (Pandera, Great Expectations)
4. **Model Training** (PyCaret, XGBoost)
5. **Evaluation** (MSE, MAE, R²)
6. **Comparison vs Baseline** (comparar con modelo en producción)
7. **Docker Build & Push** (GHCR/Docker Hub)
8. **Security Scan** (Trivy)

**Triggers**:
- Push a `main` o `develop`
- Pull requests
- Manual (`workflow_dispatch`)

**Resultado**:
- Si todo pasa: imagen Docker lista en GHCR
- Si modelo mejora baseline: registro automático en MLflow "Staging"

---

### 1.4 Pipeline CD (GitHub Actions + Kubernetes)

**Archivo**: `.github/workflows/cd.yml`

**Estrategia Canary Deployment** (3 fases):

1. **Deploy Canary (10% tráfico)**
   - Nueva versión en `api-canary` pod
   - Istio VirtualService envía 10% tráfico a canary, 90% a stable
   - Health checks de 5 minutos
   - Colección de métricas (Prometheus)

2. **Deploy Shadow (Mirror Traffic)**
   - Copia del nuevo deployment
   - Recibe 100% mirror del tráfico (no afecta usuarios)
   - Evaluación offline de performance

3. **Rollout Stable (100% tráfico)**
   - Si canary y shadow sanos: gradual roll de 0% → 100%
   - Limpieza de pods old canary/shadow
   - Verificación final de salud en producción

**Automatic Rollback**:
- Si cualquier stage falla: automáticamente `kubectl rollout undo`
- Notificaciones Slack

---

### 1.5 Manifiestos Kubernetes

**Archivo**: `k8s/deployment.yml` y `k8s/virtualservice.yml`

**Componentes Kubernetes**:

- **Namespace**: `anomaly-detection`
- **Deployments**: 
  - `api-stable` (3 replicas)
  - `api-canary` (1 replica)
  - `api-shadow` (1 replica)
- **Service**: `api-service` (ClusterIP, puerto 80)
- **Ingress**: `api-ingress` (TLS, rate limiting)
- **PVC**: Models (10Gi), Data (50Gi)
- **HPA**: Auto-scaling CPU 70%, memory 80%
- **ServiceAccount & RBAC**: Control de acceso
- **Istio VirtualService**: Traffic splitting canary
- **Istio DestinationRule**: Connection pools, outlier detection
- **PrometheusRule**: Alerting (error rate, latency, drift)

---

### 1.6 DAG de Airflow (Continuous Training)

**Archivo**: `airflow/dags/ct_dag.py`

**Ejecución**: Diariamente a las 2 AM

**Tasks en orden**:

```
┌─────────────────────────────────────────┐
│ load_production_data + load_baseline_data│
└────────────────────┬────────────────────┘
                     ↓
        ┌────────────────────────┐
        │   detect_drift         │
        └────────────┬───────────┘
                     ↓
        ┌────────────────────────┐
        │  decide_retrain        │
        └────────┬───────────────┘
                 ↓
        ┌────────────────────────┐
        │  retrain_model         │
        │  evaluate_model        │
        └────────┬───────────────┘
                 ↓
        ┌────────────────────────┐
        │ compare_with_baseline  │
        └────────┬───────────────┘
                 ↓
     ┌───────────┴───────────┐
     ↓                       ↓
register_model_mlflow  trigger_cd_pipeline
     └───────────┬───────────┘
                 ↓
         ┌──────────────────┐
         │  send_report     │
         └──────────────────┘
```

**Lógica de Decisión**:

1. **Detecta drift** usando `DriftMonitor`
   - Data drift PSI > 0.1?
   - Concept drift > 0.2?
   - Performance drift > 30%?

2. **Si drift → retrain**:
   - Entrena nuevos modelos (targets: Temp_Agua, Temp_Exosto, Temp_Aceite)
   - Evalúa vs baseline
   - Si mejora → registro en MLflow
   - Triggerear CD pipeline (que a su vez despliega en K8s)

3. **Notificaciones**:
   - Slack con resumen de drift y decisión

---

## 2. Cómo Se Integra con Código Existente

### 2.1 Flujo de Datos End-to-End

```
┌─────────────────────────────────────────────────────────────┐
│                    EXISTING CODE (src/)                     │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  src/api/main.py (FastAPI)                                   │
│  ├─ POST /analyze_full: recibe datos sensor                 │
│  ├─ Llama → src/predictor/engine.py (predict_anomalies)     │
│  ├─ Retorna → anomaly scores + maintenance forecast        │
│  └─ Persiste en DB (src/db.py)                             │
│                                                               │
│  src/predictor/engine.py (ExperimentEngine)                  │
│  ├─ Carga modelos: BEST_MODEL_FILE, STATS_FILE             │
│  ├─ predict_anomalies() → anomaly detection                │
│  └─ run_experiments() → entrenamiento (PyCaret)            │
│                                                               │
│  src/models/maintenance.py                                   │
│  ├─ calculate_health_index()                                │
│  └─ predict_rul() → predicción de vida útil                │
│                                                               │
└─────────────────────────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│              NEW MLOps COMPONENTS                            │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  src/monitoring/drift_monitor.py ← NUEVO                    │
│  ├─ Detecta drift en datos y predictions                   │
│  └─ Exporta a Prometheus/Grafana                           │
│                                                               │
│  .github/workflows/ci.yml ← NUEVO                           │
│  ├─ Entrena automáticamente en cada push                    │
│  └─ Compara vs baseline en MLflow                          │
│                                                               │
│  .github/workflows/cd.yml ← NUEVO                           │
│  ├─ Despliega a K8s con canary strategy                     │
│  └─ Health checks + rollback automático                    │
│                                                               │
│  airflow/dags/ct_dag.py ← NUEVO                            │
│  ├─ Ejecuta diariamente                                     │
│  ├─ Detecta drift + retrain automático                      │
│  └─ Triggerear CD si modelo aprobado                        │
│                                                               │
│  k8s/*.yml ← NUEVO                                          │
│  ├─ Deployment en K8s + Istio canary                        │
│  └─ Auto-scaling + observability                            │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 Integración con src/config.py

El código MLOps usa configuraciones ya existentes:

```python
# src/config.py (EXISTENTE)
MODEL_DIR = "./models"
BEST_MODEL_FILE = "./models/production_models.joblib"
STATS_FILE = "./models/resid_stats.joblib"
DB_FILE = "./data/analyses.db"
FEATURES = ['KW', 'RPM', 'Temp_Aire', 'Voltaje_Bateria', ...]
TARGETS = ['Temp_Exosto', 'Presion_Aceite', 'Temp_Agua', ...]
MLFLOW_TRACKING_URI = "./mlruns"
```

Estos se utilizan en:
- CI/CD: para rutas de modelos y configuración
- Airflow DAG: para features/targets a entrenar
- Drift Monitor: para variables a monitorear

---

### 2.3 Integración con src/api/main.py

**Cambios necesarios para integración** (opcionales, mejoras):

```python
# En src/api/main.py, agregar endpoint para drift metrics:

from src.monitoring.drift_monitor import DriftMonitor

@app.get("/drift-metrics")
async def get_drift_metrics():
    """Retorna métricas de drift actual en formato Prometheus."""
    # Cargar datos recientes
    df_current = load_current_data()  # Últimas 24h
    df_baseline = load_baseline_data()  # Últimos 30 días
    
    monitor = DriftMonitor(reference_data=df_baseline)
    report = monitor.generate_drift_report(df_current)
    
    return {
        "data_drift": report['data_drift_psi']['_aggregate'],
        "concept_drift": report['concept_drift'].get('concept_drift', 0.0),
        "performance_drift": report['performance_drift'].get('performance_drift', 0.0),
        "alerts": report.get('alerts', []),
    }
```

---

## 3. Comunicación Entre Componentes

### 3.1 Flujo de Entrenamiento (CI)

```
Developer push → GitHub
        ↓
CI Pipeline (ci.yml)
├─ Lint + Test + Data Validation
├─ Train Models (PyCaret)
├─ Evaluate vs Baseline (MLflow)
└─ Build Docker Image
        ↓
MLflow Registry (nuevo modelo registrado como "Staging")
        ↓
Si mejora:
└─ Imagen Docker lista en GHCR
        ↓
Manual trigger CD (o automático)
```

### 3.2 Flujo de Monitoreo (CT)

```
Airflow DAG (ct_dag.py) - ejecuta diariamente
├─ Load production data
├─ Detect Drift (usando DriftMonitor)
│  ├─ Data drift > 0.1? → Alert
│  ├─ Concept drift > 0.2? → Alert
│  └─ Performance drift > 30%? → Alert
├─ Si drift detectado:
│  ├─ Retrain (usando ExperimentEngine)
│  ├─ Evaluate
│  ├─ Compare vs Baseline
│  └─ Register in MLflow (si aprobado)
└─ Trigger CD Pipeline (deploy)
        ↓
GitHub Actions CD
├─ Deploy Canary (10% tráfico)
├─ Health checks
├─ Deploy Shadow
├─ Rollout Stable (100%)
└─ Notificar Slack
```

### 3.3 Flujo de Inferencia (Runtime)

```
Usuario/Sistema → POST /analyze_full
        ↓
src/api/main.py
├─ Valida entrada (SensorData)
├─ Llama ExperimentEngine.predict_anomalies()
│  └─ Carga BEST_MODEL_FILE (joblib)
├─ Calcula anomaly scores
├─ Predice RUL (maintenance)
├─ Persiste en DB (análisis)
└─ Retorna JSON
        ↓
[OPCIONAL] Exportar métricas a Prometheus
├─ Latencia API
├─ Error rate
├─ Anomaly score distribution
└─ Drift metrics (si availa]
```

### 3.4 Flujo de Despliegue (CD)

```
Canary Deployment (10% tráfico)
├─ Deploy api-canary pod
├─ Istio VS → 10% tráfico a canary, 90% a stable
├─ Recolectar métricas 5 min
├─ Health check: latencia < 1s, error rate < 5%
└─ Si sano:
        ↓
Shadow Deployment (100% mirror)
├─ Deploy api-shadow pod
├─ Mirror 100% del tráfico sin impactar usuarios
├─ Validar predicciones offline
└─ Si sano:
        ↓
Stable Rollout (100% tráfico)
├─ Gradualmente: 0% → 100% tráfico a new stable
├─ Limpieza de canary/shadow
├─ Verificación final
└─ Notificación éxito
        ↓
Si falla:
└─ kubectl rollout undo → versión anterior
```

---

## 4. Directorios & Archivos Creados

```
ship-generator-engine/
├── .github/workflows/
│   ├── ci.yml                          ← Pipeline de entrenamiento
│   └── cd.yml                          ← Pipeline de despliegue
│
├── k8s/
│   ├── deployment.yml                  ← K8s manifests (pods, services, PVC)
│   └── virtualservice.yml              ← Istio canary + alerting rules
│
├── airflow/dags/
│   └── ct_dag.py                       ← DAG para Continuous Training
│
├── src/monitoring/
│   └── drift_monitor.py                ← Módulo de detección de drift
│
├── docs/
│   └── ARCHITECTURE.md                 ← Documentación completa (ACTUALIZADO)
│
└── Dockerfile                          ← Optimizado para FastAPI (ACTUALIZADO)
```

---

## 5. Variables & Secretos Necesarios

### 5.1 GitHub Secrets (para CI/CD)

```
GHCR_TOKEN           # Token para pushear a GHCR
GH_TOKEN             # Token para trigger CD desde Airflow
KUBE_CONFIG          # Base64 encoded kubeconfig
SLACK_WEBHOOK        # Para notificaciones
```

### 5.2 Environment Variables (Kubernetes)

```
MODEL_DIR=/app/models
BEST_MODEL_FILE=/app/models/production_models.joblib
MLFLOW_TRACKING_URI=http://mlflow-service:5000
LOG_LEVEL=INFO
```

### 5.3 Airflow Variables

```
GH_TOKEN             # Para trigger CD workflow
GH_REPO              # owner/repo
SLACK_WEBHOOK_CT     # Para notificaciones de CT DAG
```

---

## 6. Monitoreo & Observabilidad

### 6.1 Métricas Prometheus

Endpoints/métricas disponibles:

```
# Aplicación (src/api/main.py)
/metrics             → Latencia, error rate, anomaly distribution

# Drift Monitoring (src/monitoring/drift_monitor.py)
drift_data_drift_psi          → PSI score
drift_concept_drift_score     → Concept drift
drift_performance_drift_mse_change → Performance degradation
drift_alerts_count            → Número de alertas

# Kubernetes (PrometheusRule en virtualservice.yml)
http_requests_total           → Request count
http_request_duration_seconds → Latencia
```

### 6.2 Dashboards Grafana

Propuestos:
- **Overview**: Latencia, error rate, disponibilidad
- **Drift**: PSI, concept drift, performance degradation
- **Models**: MSE, MAE, R² por target
- **Deployment**: Canary traffic %, pod status

### 6.3 Alertas

En Grafana/PrometheusRule:
- APIHighErrorRate (> 5%)
- APIHighLatency (P99 > 1s)
- DataDriftDetected (PSI > 0.1)
- ConceptDriftDetected (score > 0.2)
- PerformanceDegradation (MSE + 30%)

---

## 7. Próximos Pasos & Recomendaciones

### 7.1 Para Puesta en Producción

1. **Configurar secretos** en GitHub y Kubernetes
2. **Crear kubeconfig** para tu cluster K8s
3. **Instalar Istio** en el cluster (para canary deployment)
4. **Instalar Prometheus** + **Grafana** en K8s
5. **Configurar MLflow** (tracking server en K8s o S3 backend)
6. **Instalar Airflow** (helm chart recomendado)
7. **Setup data lake** (S3, MinIO, BigQuery, TimescaleDB)

### 7.2 Mejoras Futuras

1. **Feature Store**: Usar Feast o similar para centralizar features
2. **Data Versioning**: DVC o MLflow para versionado de datos
3. **Model Registry**: Política de staging/production automática
4. **A/B Testing**: Shadow deployment con splitting más granular
5. **SLA Monitoring**: Custom metrics para SLOs específicos del negocio

---

## 8. Referencias

- **Archivos principales**:
  - `docs/ARCHITECTURE.md`: Documentación completa de la arquitectura
  - `src/monitoring/drift_monitor.py`: Módulo de drift con todas las métricas
  - `.github/workflows/ci.yml`: Pipeline de CI completo
  - `.github/workflows/cd.yml`: Pipeline de CD con canary
  - `k8s/deployment.yml`: Manifiestos de Kubernetes
  - `airflow/dags/ct_dag.py`: DAG de Continuous Training

- **Stack de tecnologías**:
  - MLOps: MLflow, Airflow, DVC
  - ML: PyCaret, XGBoost, scikit-learn
  - Infra: Kubernetes, Istio, Docker
  - Monitoring: Prometheus, Grafana, EvidentlyAI
  - CI/CD: GitHub Actions

---

## Resumen

Se ha construido un **sistema completo y profesional de MLOps** que:

✅ Automatiza entrenamiento (CI)
✅ Detecta drift en producción (CT + EvidentlyAI)
✅ Despliega modelos de forma segura (CD + Canary)
✅ Monitorea performance en tiempo real (Prometheus + Grafana)
✅ Maneja alertas y rollbacks automáticos
✅ Se integra seamlessly con el código existente

La arquitectura es **escalable, observable y robusta**, lista para producción en un ambiente de Kubernetes.
