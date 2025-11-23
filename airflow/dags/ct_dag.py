"""
Airflow DAG para Continuous Training (CT)

Pipeline diario que:
1. Detecta drift en datos
2. Reentrana modelo si drift excede thresholds
3. Evalúa nuevo modelo
4. Registra en MLflow
5. Activa CD pipeline si es aprobado
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.models import Variable
from airflow.exceptions import AirflowException
import logging
import pandas as pd
import numpy as np
from pathlib import Path
import json

# Importar módulos del proyecto
import sys
sys.path.insert(0, '/home/airflow/gitsync/deteccion_anomalias/ship-generator-engine')

from src.monitoring.drift_monitor import DriftMonitor
from src.predictor.engine import ExperimentEngine
from src.data.preprocessing import DataProcessor
from src.config import FEATURES, TARGETS, MODEL_DIR, MLFLOW_TRACKING_URI

logger = logging.getLogger(__name__)

# ============ CONFIGURACIÓN ============
DEFAULT_ARGS = {
    'owner': 'data-science-team',
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
    'email_on_failure': True,
    'email': ['data-team@company.com'],
    'start_date': datetime(2024, 1, 1),
}

DRIFT_THRESHOLDS = {
    'data_drift': 0.1,
    'concept_drift': 0.2,
    'performance_drift': 0.3,  # 30%
}

# ============ DAG DEFINITION ============
dag = DAG(
    'continuous_training_pipeline',
    default_args=DEFAULT_ARGS,
    description='Detección de drift y reentrenamiento automático',
    schedule_interval='0 2 * * *',  # Ejecutar a las 2 AM diariamente
    catchup=False,
    tags=['ml-ops', 'continuous-training', 'drift-detection'],
)

# ============ TASK FUNCTIONS ============

def load_production_data(**context):
    """Cargar datos de producción del día anterior."""
    logger.info("Cargando datos de producción...")
    
    # En producción: descargar de data lake / feature store
    # Simulación: cargar último CSV disponible
    data_dir = Path('/mnt/data/processed')
    
    try:
        csv_files = sorted(data_dir.glob('datos_*.csv'))
        if not csv_files:
            raise FileNotFoundError("No data files found")
        
        latest_file = csv_files[-1]
        df = pd.read_csv(latest_file)
        
        logger.info(f"Cargado {latest_file} con {len(df)} muestras")
        
        # Guardar en XCom para tasks posteriores
        context['ti'].xcom_push(key='current_data_shape', value=df.shape)
        context['ti'].xcom_push(key='current_data_file', value=str(latest_file))
        
        return {
            'status': 'success',
            'n_rows': len(df),
            'n_cols': len(df.columns),
            'file': str(latest_file),
        }
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise


def load_baseline_data(**context):
    """Cargar datos de baseline (últimas 30 días o equivalente)."""
    logger.info("Cargando datos de baseline...")
    
    try:
        # En producción: descargar de feature store con rango de fechas
        data_dir = Path('/mnt/data/processed')
        csv_files = sorted(data_dir.glob('datos_*.csv'))
        
        # Cargar últimos 30 días (o máximo disponible)
        dfs = []
        for f in csv_files[-30:]:
            dfs.append(pd.read_csv(f))
        
        baseline_df = pd.concat(dfs, ignore_index=True).drop_duplicates()
        logger.info(f"Baseline: {len(baseline_df)} muestras")
        
        context['ti'].xcom_push(key='baseline_data_shape', value=baseline_df.shape)
        return {'status': 'success', 'n_rows': len(baseline_df)}
    except Exception as e:
        logger.error(f"Error loading baseline: {e}")
        return {'status': 'error', 'message': str(e)}


def detect_drift(**context):
    """Detectar drift usando EvidentlyAI y DriftMonitor."""
    logger.info("Detectando drift...")
    
    try:
        # Obtener datos de XCom
        current_file = context['ti'].xcom_pull(task_ids='load_production_data', key='current_data_file')
        current_data = pd.read_csv(current_file)
        
        # Cargar baseline (simplificado: los últimos 1000 registros de histórico)
        reference_data = pd.read_csv('/mnt/data/baseline/reference_data.csv')
        
        # Inicializar monitor
        monitor = DriftMonitor(
            reference_data=reference_data,
            feature_columns=FEATURES,
        )
        
        # Generar reporte de drift
        report = monitor.generate_drift_report(current_data)
        
        logger.info(f"Data Drift PSI: {report['data_drift_psi']['_aggregate']:.4f}")
        logger.info(f"Concept Drift: {report['concept_drift'].get('concept_drift', 0.0):.4f}")
        logger.info(f"Performance Drift: {report['performance_drift'].get('performance_drift', 0.0):.4f}")
        
        # Guardar reporte
        report_path = f'/mnt/data/drift_reports/drift_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        monitor.save_report_json(report, report_path)
        
        # Exportar métricas Prometheus
        metrics_path = report_path.replace('.json', '_metrics.txt')
        monitor.export_prometheus_metrics(report, metrics_path)
        
        context['ti'].xcom_push(key='drift_report', value=report)
        context['ti'].xcom_push(key='drift_alerts', value=report.get('alerts', []))
        
        return {
            'status': 'success',
            'data_drift': report['data_drift_psi']['_aggregate'],
            'concept_drift': report['concept_drift'].get('concept_drift', 0.0),
            'performance_drift': report['performance_drift'].get('performance_drift', 0.0),
            'alerts': len(report.get('alerts', [])),
        }
    except Exception as e:
        logger.error(f"Error detecting drift: {e}")
        raise


def decide_retrain(**context):
    """Decidir si es necesario reentrenar basado en thresholds."""
    logger.info("Decidiendo si reentrenar...")
    
    drift_report = context['ti'].xcom_pull(task_ids='detect_drift', key='drift_report')
    
    data_drift = drift_report['data_drift_psi']['_aggregate']
    concept_drift = drift_report['concept_drift'].get('concept_drift', 0.0)
    perf_drift = drift_report['performance_drift'].get('performance_drift', 0.0)
    
    should_retrain = (
        data_drift > DRIFT_THRESHOLDS['data_drift'] or
        concept_drift > DRIFT_THRESHOLDS['concept_drift'] or
        perf_drift > DRIFT_THRESHOLDS['performance_drift']
    )
    
    logger.info(f"Retrain decision: {should_retrain}")
    logger.info(f"Data drift ({data_drift:.4f}) > {DRIFT_THRESHOLDS['data_drift']}: {data_drift > DRIFT_THRESHOLDS['data_drift']}")
    logger.info(f"Concept drift ({concept_drift:.4f}) > {DRIFT_THRESHOLDS['concept_drift']}: {concept_drift > DRIFT_THRESHOLDS['concept_drift']}")
    logger.info(f"Perf drift ({perf_drift:.4f}) > {DRIFT_THRESHOLDS['performance_drift']}: {perf_drift > DRIFT_THRESHOLDS['performance_drift']}")
    
    context['ti'].xcom_push(key='should_retrain', value=should_retrain)
    return {'retrain': should_retrain}


def retrain_model(**context):
    """Entrenar nuevo modelo."""
    logger.info("Entrenando modelo...")
    
    should_retrain = context['ti'].xcom_pull(task_ids='decide_retrain', key='should_retrain')
    
    if not should_retrain:
        logger.info("Saltando reentrenamiento (no hay drift detectado)")
        return {'status': 'skipped', 'reason': 'no_drift'}
    
    try:
        current_file = context['ti'].xcom_pull(task_ids='load_production_data', key='current_data_file')
        current_data = pd.read_csv(current_file)
        
        # Preparar datos
        processor = DataProcessor()
        X = current_data[FEATURES]
        
        # Entrenar modelos por target
        engine = ExperimentEngine()
        results = engine.run_experiments(
            X=X,
            targets_dict={t: current_data[t] for t in TARGETS if t in current_data.columns},
            experiment_name='ct_daily_retrain',
        )
        
        logger.info(f"Reentrenamiento completado: {len(results)} modelos entrenados")
        context['ti'].xcom_push(key='training_results', value=results)
        
        return {'status': 'success', 'models_trained': len(results)}
    except Exception as e:
        logger.error(f"Error during retraining: {e}")
        raise


def evaluate_model(**context):
    """Evaluar nuevo modelo contra baseline."""
    logger.info("Evaluando modelo...")
    
    should_retrain = context['ti'].xcom_pull(task_ids='decide_retrain', key='should_retrain')
    if not should_retrain:
        return {'status': 'skipped'}
    
    try:
        # Cargar datos de evaluación
        eval_data = pd.read_csv('/mnt/data/processed/eval_data.csv')
        
        # Cargar modelo entrenado
        from src.models.engine import ExperimentEngine
        engine = ExperimentEngine()
        predictions = engine.predict_anomalies(eval_data[FEATURES])
        
        # Calcular métricas
        from sklearn.metrics import mean_squared_error, mean_absolute_error
        metrics = {}
        
        for target in TARGETS:
            if target in eval_data.columns:
                mse = mean_squared_error(eval_data[target], predictions[target]['expected'])
                mae = mean_absolute_error(eval_data[target], predictions[target]['expected'])
                metrics[target] = {'mse': float(mse), 'mae': float(mae)}
        
        logger.info(f"Evaluation metrics: {metrics}")
        context['ti'].xcom_push(key='eval_metrics', value=metrics)
        
        return {'status': 'success', 'metrics': metrics}
    except Exception as e:
        logger.error(f"Error during evaluation: {e}")
        return {'status': 'error', 'message': str(e)}


def compare_with_baseline(**context):
    """Comparar nuevo modelo con baseline."""
    logger.info("Comparando con baseline...")
    
    eval_metrics = context['ti'].xcom_pull(task_ids='evaluate_model', key='eval_metrics')
    
    if not eval_metrics:
        logger.warning("No evaluation metrics available")
        context['ti'].xcom_push(key='comparison_result', value={'status': 'no_metrics'})
        return {'status': 'no_metrics'}
    
    try:
        # Cargar métricas baseline
        baseline_metrics = json.load(open('/mnt/data/baseline/baseline_metrics.json'))
        
        # Comparar
        improved = True
        for target, metrics in eval_metrics.items():
            baseline_mse = baseline_metrics.get(target, {}).get('mse', float('inf'))
            current_mse = metrics.get('mse', float('inf'))
            
            if current_mse >= baseline_mse:
                improved = False
                logger.warning(f"Target {target}: MSE no mejoró ({current_mse} vs {baseline_mse})")
        
        logger.info(f"Comparison result: improved={improved}")
        context['ti'].xcom_push(key='comparison_result', value={'improved': improved, 'metrics': eval_metrics})
        
        return {'improved': improved}
    except Exception as e:
        logger.error(f"Error during comparison: {e}")
        return {'status': 'error', 'message': str(e)}


def register_model_mlflow(**context):
    """Registrar modelo en MLflow."""
    logger.info("Registrando modelo en MLflow...")
    
    comparison_result = context['ti'].xcom_pull(task_ids='compare_with_baseline', key='comparison_result')
    
    if not comparison_result.get('improved', False):
        logger.info("Modelo no mejoró, no registrando en MLflow")
        return {'status': 'not_registered', 'reason': 'no_improvement'}
    
    try:
        import mlflow
        import mlflow.sklearn
        
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment('ct_daily_retrain')
        
        with mlflow.start_run(run_name='ct_run_approved'):
            # Log metrics
            for target, metrics in comparison_result.get('metrics', {}).items():
                mlflow.log_metrics({f'{target}_mse': metrics['mse']}, step=0)
            
            # Log params
            mlflow.log_param('trigger', 'continuous_training')
            mlflow.log_param('timestamp', datetime.now().isoformat())
            
            logger.info("Model registered in MLflow")
        
        return {'status': 'registered', 'stage': 'Staging'}
    except Exception as e:
        logger.error(f"Error registering model: {e}")
        raise


def trigger_cd_pipeline(**context):
    """Triggear pipeline CD si modelo es aprobado."""
    logger.info("Verificando si se debe triggear CD...")
    
    comparison_result = context['ti'].xcom_pull(task_ids='compare_with_baseline', key='comparison_result')
    
    if not comparison_result.get('improved', False):
        logger.info("Modelo no aprobado, no triggeando CD")
        return {'status': 'cd_not_triggered', 'reason': 'no_approval'}
    
    try:
        # Triggerear workflow en GitHub Actions
        import requests
        
        gh_token = Variable.get('GH_TOKEN')
        repo = Variable.get('GH_REPO', 'user/repo')
        
        url = f'https://api.github.com/repos/{repo}/actions/workflows/cd.yml/dispatches'
        headers = {
            'Authorization': f'token {gh_token}',
            'Accept': 'application/vnd.github.v3+raw',
        }
        payload = {
            'ref': 'main',
            'inputs': {
                'environment': 'staging',
            }
        }
        
        response = requests.post(url, json=payload, headers=headers)
        if response.status_code == 204:
            logger.info("CD pipeline triggered successfully")
            return {'status': 'cd_triggered'}
        else:
            logger.error(f"Failed to trigger CD: {response.status_code} {response.text}")
            return {'status': 'cd_trigger_failed'}
    except Exception as e:
        logger.error(f"Error triggering CD: {e}")
        return {'status': 'error', 'message': str(e)}


def send_report(**context):
    """Enviar reporte de ejecución."""
    logger.info("Enviando reporte...")
    
    drift_report = context['ti'].xcom_pull(task_ids='detect_drift', key='drift_report')
    comparison = context['ti'].xcom_pull(task_ids='compare_with_baseline', key='comparison_result')
    
    try:
        import requests
        
        webhook_url = Variable.get('SLACK_WEBHOOK_CT', '')
        if not webhook_url:
            logger.warning("No Slack webhook configured")
            return
        
        alerts = drift_report.get('alerts', [])
        message = f"*CT Pipeline Report*\n"
        message += f"Data Drift PSI: {drift_report['data_drift_psi']['_aggregate']:.4f}\n"
        message += f"Alerts: {len(alerts)}\n"
        message += f"Model Improved: {comparison.get('improved', False)}\n"
        
        if alerts:
            message += "\nAlerts:\n"
            for alert in alerts:
                message += f"  • {alert['type']}: {alert['message']}\n"
        
        payload = {'text': message}
        requests.post(webhook_url, json=payload)
        
        logger.info("Report sent to Slack")
    except Exception as e:
        logger.error(f"Error sending report: {e}")


# ============ TASKS ============

load_prod_data = PythonOperator(
    task_id='load_production_data',
    python_callable=load_production_data,
    dag=dag,
)

load_base_data = PythonOperator(
    task_id='load_baseline_data',
    python_callable=load_baseline_data,
    dag=dag,
)

detect_drift_task = PythonOperator(
    task_id='detect_drift',
    python_callable=detect_drift,
    dag=dag,
)

decide_retrain_task = PythonOperator(
    task_id='decide_retrain',
    python_callable=decide_retrain,
    dag=dag,
)

retrain_task = PythonOperator(
    task_id='retrain_model',
    python_callable=retrain_model,
    dag=dag,
)

evaluate_task = PythonOperator(
    task_id='evaluate_model',
    python_callable=evaluate_model,
    dag=dag,
)

compare_task = PythonOperator(
    task_id='compare_with_baseline',
    python_callable=compare_with_baseline,
    dag=dag,
)

register_task = PythonOperator(
    task_id='register_model_mlflow',
    python_callable=register_model_mlflow,
    dag=dag,
)

trigger_cd_task = PythonOperator(
    task_id='trigger_cd_pipeline',
    python_callable=trigger_cd_pipeline,
    dag=dag,
)

report_task = PythonOperator(
    task_id='send_report',
    python_callable=send_report,
    dag=dag,
)

# ============ DEPENDENCIES ============

[load_prod_data, load_base_data] >> detect_drift_task
detect_drift_task >> decide_retrain_task
decide_retrain_task >> [retrain_task, evaluate_task]
evaluate_task >> compare_task
compare_task >> [register_task, trigger_cd_task]
[register_task, trigger_cd_task] >> report_task
