# Guía Rápida de Deployment - MLOps Anomaly Detection

## Pre-requisitos

- Cluster Kubernetes (1.24+) con 4+ CPU, 8GB RAM
- Docker instalado
- `kubectl` configurado
- Helm (para instalar componentes)
- GitHub repo (para CI/CD)

---

## Paso 1: Preparar Secretos y Configuración

### 1.1 GitHub Secrets

En tu repo, ir a Settings → Secrets and variables → Actions → New repository secret:

```bash
# Crear token GHCR (personal access tokens → classic)
GH_TOKEN=ghp_xxxxxxxxxxxx

# Base64 encoded kubeconfig
KUBE_CONFIG=$(base64 < ~/.kube/config)  # en Linux/Mac
# O en Windows: certutil -encode ~/.kube/config kube64.txt

# Slack webhook para notificaciones
SLACK_WEBHOOK=https://hooks.slack.com/services/xxx/yyy/zzz
```

### 1.2 Kubernetes Secrets

```bash
# Crear namespace
kubectl create namespace anomaly-detection

# Crear secrets en K8s
kubectl create secret generic api-secrets \
  --from-literal=MLFLOW_TRACKING_URI=http://mlflow-service:5000 \
  -n anomaly-detection

# Si usas registry privado
kubectl create secret docker-registry ghcr-secret \
  --docker-server=ghcr.io \
  --docker-username=<github-user> \
  --docker-password=<GHCR-TOKEN> \
  -n anomaly-detection
```

---

## Paso 2: Instalar Componentes en K8s

### 2.1 Istio (para Canary Deployment)

```bash
# Instalar Istio
curl -L https://istio.io/downloadIstio | sh -
cd istio-*
export PATH=$PWD/bin:$PATH

istioctl install --set profile=demo -y
kubectl label namespace anomaly-detection istio-injection=enabled
```

### 2.2 Prometheus + Grafana

```bash
# Usar Helm
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo update

# Instalar Prometheus + Grafana stack
helm install prometheus-stack prometheus-community/kube-prometheus-stack \
  --namespace monitoring --create-namespace \
  -f - <<EOF
prometheus:
  prometheusSpec:
    serviceMonitorSelectorNilUsesHelmValues: false
    podMonitorSelectorNilUsesHelmValues: false
grafana:
  adminPassword: admin
  ingress:
    enabled: true
    hosts:
      - grafana.local
EOF
```

### 2.3 MLflow

```bash
# Opción simple: Pod de MLflow en K8s
kubectl apply -f - -n anomaly-detection <<EOF
apiVersion: apps/v1
kind: Deployment
metadata:
  name: mlflow
spec:
  replicas: 1
  selector:
    matchLabels:
      app: mlflow
  template:
    metadata:
      labels:
        app: mlflow
    spec:
      containers:
      - name: mlflow
        image: ghcr.io/mlflow/mlflow:v2.0.0
        ports:
        - containerPort: 5000
        command:
          - mlflow
          - server
          - --host
          - "0.0.0.0"
          - --backend-store-uri
          - "sqlite:////data/mlflow.db"
          - --default-artifact-root
          - "/data/artifacts"
        volumeMounts:
        - name: data
          mountPath: /data
      volumes:
      - name: data
        persistentVolumeClaim:
          claimName: mlflow-pvc
---
apiVersion: v1
kind: Service
metadata:
  name: mlflow-service
spec:
  ports:
  - port: 5000
  selector:
    app: mlflow
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: mlflow-pvc
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 10Gi
EOF
```

---

## Paso 3: Desplegar la Aplicación

### 3.1 Construir imagen Docker

```bash
# En local o en GitHub Actions
docker build -t ghcr.io/<username>/anomaly-detection:latest .
docker push ghcr.io/<username>/anomaly-detection:latest
```

### 3.2 Desplegar en K8s

```bash
# Aplicar ConfigMap
kubectl apply -f k8s/deployment.yml -n anomaly-detection

# Verificar deployment
kubectl get deployments -n anomaly-detection
kubectl get pods -n anomaly-detection
kubectl get svc -n anomaly-detection

# Ver logs
kubectl logs -f deployment/api-stable -n anomaly-detection
```

### 3.3 Verificar Health

```bash
# Port forward
kubectl port-forward svc/api-service 8000:80 -n anomaly-detection &

# Test API
curl http://localhost:8000/health
curl http://localhost:8000/metrics | head -20
```

---

## Paso 4: Configurar Airflow (Continuous Training)

### 4.1 Instalar Airflow con Helm

```bash
helm repo add apache-airflow https://airflow.apache.org
helm repo update

helm install airflow apache-airflow/airflow \
  --namespace airflow --create-namespace \
  --set airflow.config.core.load_examples=false \
  --set dags.persistence.enabled=true \
  --set dags.persistence.size=20Gi
```

### 4.2 Copiar DAG

```bash
# Copiar ct_dag.py a volumen de Airflow
kubectl cp airflow/dags/ct_dag.py \
  airflow/airflow-scheduler-0:/opt/airflow/dags/ \
  -n airflow
```

### 4.3 Configurar Airflow Variables

```bash
# Port forward a Airflow UI
kubectl port-forward svc/airflow-webserver 8080:8080 -n airflow &

# Acceder: http://localhost:8080
# Admin → Variables → Add:
# - GH_TOKEN: <token>
# - GH_REPO: user/repo
# - SLACK_WEBHOOK_CT: <webhook>
```

---

## Paso 5: Configurar Grafana Dashboards

### 5.1 Acceder a Grafana

```bash
# Port forward
kubectl port-forward -n monitoring svc/prometheus-stack-grafana 3000:80 &

# Acceder: http://localhost:3000
# Usuario: admin, Password: admin
```

### 5.2 Añadir Data Source (Prometheus)

1. Configuración → Data Sources → Add Prometheus
2. URL: `http://prometheus-stack-kube-prom-prometheus:9090`
3. Guardar

### 5.3 Crear Dashboard de Drift

En Grafana:
1. Create → Dashboard → Add Panel
2. Prometheus queries:
   ```
   # Drift metrics
   drift_data_drift_psi
   drift_concept_drift_score
   drift_performance_drift_mse_change
   
   # API metrics
   rate(http_requests_total[5m])
   histogram_quantile(0.99, http_request_duration_seconds_bucket)
   ```

---

## Paso 6: Testar Pipeline CI

```bash
# Hacer cambio en código, push a main
git add .
git commit -m "test ci pipeline"
git push origin main

# Verificar en GitHub
# Actions → ci.yml workflow

# Si todo pasa:
# → Imagen Docker en GHCR
# → Modelo en MLflow (si mejoró baseline)
```

---

## Paso 7: Testar Pipeline CD

```bash
# Crear tag (simula release)
git tag -a v1.0.0 -m "Release v1.0.0"
git push origin v1.0.0

# Verificar en GitHub
# Actions → cd.yml workflow

# Monitorear deployment
kubectl get pods -w -n anomaly-detection
kubectl describe pod <pod-name> -n anomaly-detection
```

---

## Troubleshooting

### Pod no inicia

```bash
# Ver logs
kubectl logs <pod-name> -n anomaly-detection

# Describir
kubectl describe pod <pod-name> -n anomaly-detection

# Si error de imagen:
kubectl get events -n anomaly-detection --sort-by='.lastTimestamp'
```

### Drift monitor no funciona

```bash
# Verificar si EvidentlyAI está instalado
kubectl exec -it <pod-name> -n anomaly-detection -- \
  python -c "import evidently; print('OK')"

# Si falta: pip install evidently
```

### Airflow DAG no ejecuta

```bash
# Port forward a Airflow
kubectl port-forward -n airflow svc/airflow-webserver 8080:80

# Ver logs en UI: Admin → Log
# O directamente:
kubectl logs -f deployment/airflow-scheduler -n airflow
```

### Métricas Prometheus no aparecen

```bash
# Verificar scrape config
kubectl port-forward -n monitoring svc/prometheus-stack-kube-prom-prometheus 9090:9090 &

# Acceder: http://localhost:9090
# Status → Targets

# Si en "down": revisar pod logs y network policies
```

---

## Comandos Útiles

```bash
# Ver estado del sistema
kubectl get all -n anomaly-detection
kubectl top nodes
kubectl top pods -n anomaly-detection

# Port forwards
kubectl port-forward svc/api-service 8000:80 -n anomaly-detection &
kubectl port-forward -n monitoring svc/prometheus-stack-grafana 3000:80 &
kubectl port-forward -n airflow svc/airflow-webserver 8080:80 &

# Logs en tiempo real
kubectl logs -f deployment/api-stable -n anomaly-detection
kubectl logs -f deployment/airflow-scheduler -n airflow

# Restart deployment
kubectl rollout restart deployment/api-stable -n anomaly-detection

# Ver Prometheus queries
curl http://localhost:9090/api/v1/query?query=drift_data_drift_psi

# Limpiar
kubectl delete namespace anomaly-detection
```

---

## URLs Importantes

Una vez todo está corriendo:

- **API**: http://api.anomaly-detection.local/docs
- **Grafana**: http://grafana.local (admin/admin)
- **Prometheus**: http://prometheus.local
- **Airflow**: http://airflow.local
- **MLflow**: http://mlflow.anomaly-detection.local

---

## Próximos Pasos

1. **Validar CI**: Push de cambio, verificar que pase tests y entrene modelo
2. **Validar CD**: Tag v1.0.0, verificar canary deployment
3. **Validar CT**: Ejecutar DAG de Airflow manualmente para verificar drift detection
4. **Configurar alertas**: Setup canales Slack, emails
5. **Monitoreo**: Crear dashboards en Grafana

---

**¡Sistema MLOps listo para producción!**
