"""
Drift Monitoring Module using EvidentlyAI

Detects data drift, concept drift, and performance drift in sensor data
and model predictions. Exports metrics to Prometheus for visualization
in Grafana.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime
import json

try:
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset, RegressionPreset
    from evidently.metrics import (
        DatasetDriftMetric,
        ColumnDriftMetric,
        RegressionPerformanceMetric,
    )
    EVIDENTLY_AVAILABLE = True
except ImportError:
    EVIDENTLY_AVAILABLE = False
    logging.warning("EvidentlyAI not installed. Drift monitoring will be limited.")

from scipy.stats import entropy
from sklearn.metrics import mean_squared_error, mean_absolute_error

logger = logging.getLogger(__name__)

# Sensor variables típicas del motor marino
SENSOR_FEATURES = [
    "RPM",
    "Presion_Aceite",
    "Presion_Combustible",
    "Temp_Exosto",
    "Temp_Aceite",
    "Temp_Agua",
    "Temp_Aire",
    "Voltaje_Bateria",
    "Amperios",
    "KW",
    "Frecuencia",
]

# Thresholds para detectar drift (configurables)
DRIFT_THRESHOLDS = {
    "data_drift": 0.1,  # PSI o KL divergence
    "concept_drift": 0.2,  # Cambio en distribución de predicciones
    "performance_drift": 0.3,  # Aumento relativo en MSE (30%)
}


class DriftMonitor:
    """
    Monitor de drift para detección de anomalías en motores diésel marinos.
    
    Realiza:
    - Input drift detection (distribución de features)
    - Target drift detection (distribución de outputs)
    - Concept drift detection (cambio en relación features-target)
    - Performance drift detection (degradación de métricas)
    """

    def __init__(
        self,
        reference_data: pd.DataFrame,
        reference_predictions: Optional[pd.Series] = None,
        feature_columns: List[str] = None,
        target_column: str = None,
    ):
        """
        Inicializar monitor de drift.
        
        Args:
            reference_data: DataFrame con datos de referencia (baseline)
            reference_predictions: Series con predicciones de referencia
            feature_columns: Lista de features a monitorear
            target_column: Nombre de columna objetivo
        """
        self.reference_data = reference_data.copy()
        self.reference_predictions = reference_predictions
        self.feature_columns = feature_columns or SENSOR_FEATURES
        self.target_column = target_column
        
        # Filtrar features que existen en los datos
        self.feature_columns = [
            f for f in self.feature_columns if f in self.reference_data.columns
        ]
        
        # Calcular estadísticas de referencia
        self.reference_stats = self._compute_reference_stats()
        
        logger.info(f"DriftMonitor initialized with {len(self.reference_data)} reference samples")

    def _compute_reference_stats(self) -> Dict:
        """Computar estadísticas de referencia para comparación."""
        stats = {}
        for col in self.feature_columns:
            data = self.reference_data[col].dropna()
            if len(data) > 0:
                stats[col] = {
                    "mean": data.mean(),
                    "std": data.std(),
                    "min": data.min(),
                    "max": data.max(),
                    "median": data.median(),
                    "q25": data.quantile(0.25),
                    "q75": data.quantile(0.75),
                }
        return stats

    def detect_data_drift_psi(
        self, current_data: pd.DataFrame, n_bins: int = 10
    ) -> Dict[str, float]:
        """
        Detectar data drift usando Population Stability Index (PSI).
        
        PSI mide cambio en distribución marginal de features.
        PSI > 0.1 indica drift significativo.
        
        Args:
            current_data: DataFrame con datos actuales
            n_bins: Número de bins para histograma
            
        Returns:
            Dict con PSI por feature y PSI agregado
        """
        psi_scores = {}
        
        for col in self.feature_columns:
            if col not in current_data.columns:
                continue
                
            ref_data = self.reference_data[col].dropna()
            cur_data = current_data[col].dropna()
            
            if len(ref_data) == 0 or len(cur_data) == 0:
                psi_scores[col] = 0.0
                continue
            
            # Crear bins basados en datos de referencia
            bins = np.histogram_bin_edges(ref_data, bins=n_bins)
            
            ref_counts = np.histogram(ref_data, bins=bins)[0] + 1e-6
            cur_counts = np.histogram(cur_data, bins=bins)[0] + 1e-6
            
            # Normalizar a proporciones
            ref_prop = ref_counts / ref_counts.sum()
            cur_prop = cur_counts / cur_counts.sum()
            
            # PSI = sum((cur_prop - ref_prop) * ln(cur_prop / ref_prop))
            psi = np.sum((cur_prop - ref_prop) * np.log(cur_prop / ref_prop))
            psi_scores[col] = float(psi)
        
        # PSI agregado (promedio)
        psi_scores["_aggregate"] = float(np.mean(list(psi_scores.values())))
        
        return psi_scores

    def detect_data_drift_kl(self, current_data: pd.DataFrame) -> Dict[str, float]:
        """
        Detectar data drift usando Kullback-Leibler Divergence.
        
        KL mide divergencia entre dos distribuciones probabilísticas.
        
        Args:
            current_data: DataFrame con datos actuales
            
        Returns:
            Dict con KL divergence por feature
        """
        kl_scores = {}
        
        for col in self.feature_columns:
            if col not in current_data.columns:
                continue
                
            ref_data = self.reference_data[col].dropna()
            cur_data = current_data[col].dropna()
            
            if len(ref_data) < 2 or len(cur_data) < 2:
                kl_scores[col] = 0.0
                continue
            
            # Normalizar a [0, 1]
            ref_norm = (ref_data - ref_data.min()) / (ref_data.max() - ref_data.min() + 1e-6)
            cur_norm = (cur_data - cur_data.min()) / (cur_data.max() - cur_data.min() + 1e-6)
            
            # Histogramas normalizados
            bins = np.linspace(0, 1, 11)
            ref_hist = np.histogram(ref_norm, bins=bins)[0]
            cur_hist = np.histogram(cur_norm, bins=bins)[0]
            
            ref_hist = (ref_hist + 1e-6) / (ref_hist.sum() + 1e-6)
            cur_hist = (cur_hist + 1e-6) / (cur_hist.sum() + 1e-6)
            
            # KL divergence
            kl = entropy(cur_hist, ref_hist)
            kl_scores[col] = float(kl)
        
        kl_scores["_aggregate"] = float(np.mean(list(kl_scores.values())))
        return kl_scores

    def detect_concept_drift(
        self,
        current_data: pd.DataFrame,
        current_predictions: pd.Series,
    ) -> Dict[str, float]:
        """
        Detectar concept drift: cambio en relación entre features y target.
        
        Método: comparar distribución de predicciones (proxy de concept change).
        
        Args:
            current_data: DataFrame actual
            current_predictions: Predicciones actuales
            
        Returns:
            Dict con concept drift score
        """
        if self.reference_predictions is None:
            logger.warning("Reference predictions not available for concept drift detection")
            return {"concept_drift": 0.0, "_status": "unavailable"}
        
        # Comparar distribuciones de predicciones
        ref_pred = self.reference_predictions.dropna()
        cur_pred = current_predictions.dropna()
        
        if len(ref_pred) == 0 or len(cur_pred) == 0:
            return {"concept_drift": 0.0, "_status": "insufficient_data"}
        
        # Usar KL divergence sobre predicciones
        ref_norm = (ref_pred - ref_pred.min()) / (ref_pred.max() - ref_pred.min() + 1e-6)
        cur_norm = (cur_pred - cur_pred.min()) / (cur_pred.max() - cur_pred.min() + 1e-6)
        
        bins = np.linspace(0, 1, 11)
        ref_hist = np.histogram(ref_norm, bins=bins)[0]
        cur_hist = np.histogram(cur_norm, bins=bins)[0]
        
        ref_hist = (ref_hist + 1e-6) / (ref_hist.sum() + 1e-6)
        cur_hist = (cur_hist + 1e-6) / (cur_hist.sum() + 1e-6)
        
        concept_drift = float(entropy(cur_hist, ref_hist))
        
        return {
            "concept_drift": concept_drift,
            "_status": "computed",
            "ref_pred_mean": float(ref_pred.mean()),
            "cur_pred_mean": float(cur_pred.mean()),
        }

    def detect_performance_drift(
        self,
        actual_values: pd.Series,
        current_predictions: pd.Series,
    ) -> Dict[str, float]:
        """
        Detectar performance drift: degradación de métricas.
        
        Args:
            actual_values: Valores reales
            current_predictions: Predicciones actuales
            
        Returns:
            Dict con métricas de rendimiento actual y cambio vs baseline
        """
        if self.reference_predictions is None:
            logger.warning("Reference predictions not available for performance drift")
            return {"performance_drift": 0.0, "_status": "unavailable"}
        
        # Calcular MSE actual
        ref_mse = mean_squared_error(
            self.reference_data[self.target_column] if self.target_column else actual_values,
            self.reference_predictions,
        ) if self.target_column and self.target_column in self.reference_data.columns else None
        
        cur_mse = mean_squared_error(actual_values, current_predictions)
        cur_mae = mean_absolute_error(actual_values, current_predictions)
        
        if ref_mse is not None:
            # Cambio relativo en MSE
            mse_change = (cur_mse - ref_mse) / (ref_mse + 1e-6)
        else:
            mse_change = 0.0
        
        return {
            "performance_drift": float(mse_change),
            "current_mse": float(cur_mse),
            "current_mae": float(cur_mae),
            "mse_change_pct": float(mse_change * 100),
            "_status": "computed",
        }

    def generate_drift_report(
        self,
        current_data: pd.DataFrame,
        current_predictions: Optional[pd.Series] = None,
        current_actual: Optional[pd.Series] = None,
    ) -> Dict:
        """
        Generar reporte completo de drift.
        
        Args:
            current_data: Datos actuales
            current_predictions: Predicciones actuales
            current_actual: Valores reales actuales
            
        Returns:
            Dict con todos los scores de drift
        """
        report = {
            "timestamp": datetime.utcnow().isoformat(),
            "n_samples": len(current_data),
        }
        
        # Data drift
        report["data_drift_psi"] = self.detect_data_drift_psi(current_data)
        report["data_drift_kl"] = self.detect_data_drift_kl(current_data)
        
        # Concept drift
        if current_predictions is not None:
            report["concept_drift"] = self.detect_concept_drift(
                current_data, current_predictions
            )
        else:
            report["concept_drift"] = {"concept_drift": 0.0, "_status": "no_predictions"}
        
        # Performance drift
        if current_predictions is not None and current_actual is not None:
            report["performance_drift"] = self.detect_performance_drift(
                current_actual, current_predictions
            )
        else:
            report["performance_drift"] = {"performance_drift": 0.0, "_status": "unavailable"}
        
        # Resumen de alertas
        report["alerts"] = self._generate_alerts(report)
        
        return report

    def _generate_alerts(self, report: Dict) -> List[Dict]:
        """Generar alertas basadas en thresholds."""
        alerts = []
        
        # Data drift PSI
        if report["data_drift_psi"]["_aggregate"] > DRIFT_THRESHOLDS["data_drift"]:
            alerts.append({
                "type": "DATA_DRIFT",
                "severity": "high",
                "message": f"Data drift detected: PSI={report['data_drift_psi']['_aggregate']:.4f} > {DRIFT_THRESHOLDS['data_drift']}",
            })
        
        # Concept drift
        if report["concept_drift"]["_status"] == "computed":
            if report["concept_drift"]["concept_drift"] > DRIFT_THRESHOLDS["concept_drift"]:
                alerts.append({
                    "type": "CONCEPT_DRIFT",
                    "severity": "high",
                    "message": f"Concept drift detected: {report['concept_drift']['concept_drift']:.4f} > {DRIFT_THRESHOLDS['concept_drift']}",
                })
        
        # Performance drift
        if report["performance_drift"]["_status"] == "computed":
            if report["performance_drift"]["performance_drift"] > DRIFT_THRESHOLDS["performance_drift"]:
                alerts.append({
                    "type": "PERFORMANCE_DRIFT",
                    "severity": "critical",
                    "message": f"Performance drift detected: MSE change {report['performance_drift']['mse_change_pct']:.1f}% > {DRIFT_THRESHOLDS['performance_drift']*100:.0f}%",
                })
        
        return alerts

    def export_prometheus_metrics(self, report: Dict, output_file: Optional[str] = None) -> str:
        """
        Exportar métricas en formato Prometheus.
        
        Args:
            report: Reporte de drift
            output_file: Archivo para guardar métricas
            
        Returns:
            String con métricas en formato Prometheus
        """
        lines = [
            "# HELP drift_data_drift_psi Population Stability Index (data drift)",
            "# TYPE drift_data_drift_psi gauge",
            f"drift_data_drift_psi{{{self._make_labels(report)}}} {report['data_drift_psi']['_aggregate']:.6f}",
            "",
            "# HELP drift_concept_drift_score Concept drift score",
            "# TYPE drift_concept_drift_score gauge",
            f"drift_concept_drift_score{{{self._make_labels(report)}}} {report['concept_drift'].get('concept_drift', 0.0):.6f}",
            "",
            "# HELP drift_performance_drift_mse_change Relative MSE change",
            "# TYPE drift_performance_drift_mse_change gauge",
            f"drift_performance_drift_mse_change{{{self._make_labels(report)}}} {report['performance_drift'].get('performance_drift', 0.0):.6f}",
            "",
            "# HELP drift_performance_current_mse Current MSE",
            "# TYPE drift_performance_current_mse gauge",
            f"drift_performance_current_mse{{{self._make_labels(report)}}} {report['performance_drift'].get('current_mse', 0.0):.6f}",
            "",
            "# HELP drift_alerts_count Number of drift alerts",
            "# TYPE drift_alerts_count gauge",
            f"drift_alerts_count{{{self._make_labels(report)}}} {len(report.get('alerts', []))}",
            "",
        ]
        
        metrics = "\n".join(lines)
        
        if output_file:
            with open(output_file, "w") as f:
                f.write(metrics)
            logger.info(f"Prometheus metrics exported to {output_file}")
        
        return metrics

    @staticmethod
    def _make_labels(report: Dict) -> str:
        """Crear labels para Prometheus."""
        timestamp = report.get("timestamp", "unknown").replace(":", "").replace("-", "")[:12]
        return f'timestamp="{timestamp}"'

    def save_report_json(self, report: Dict, output_file: str):
        """Guardar reporte como JSON."""
        with open(output_file, "w") as f:
            json.dump(report, f, indent=2, default=str)
        logger.info(f"Drift report saved to {output_file}")


class EvidentlyDriftMonitor:
    """
    Wrapper sobre EvidentlyAI para drift monitoring avanzado.
    (Requiere EvidentlyAI instalado)
    """

    def __init__(self, reference_data: pd.DataFrame):
        if not EVIDENTLY_AVAILABLE:
            raise ImportError("EvidentlyAI is required for EvidentlyDriftMonitor")
        self.reference_data = reference_data

    def generate_data_drift_report(self, current_data: pd.DataFrame) -> Dict:
        """Generar reporte de data drift con EvidentlyAI."""
        report = Report(metrics=[
            DataDriftPreset(),
        ])
        report.run(reference_data=self.reference_data, current_data=current_data)
        return report.as_dict()

    def generate_regression_report(
        self,
        current_data: pd.DataFrame,
        current_predictions: pd.Series,
        target_column: str,
    ) -> Dict:
        """Generar reporte de rendimiento de regresión."""
        report = Report(metrics=[
            RegressionPreset(),
        ])
        reference_predictions = pd.Series(0, index=self.reference_data.index)
        report.run(
            reference_data=self.reference_data,
            current_data=current_data,
            reference_prediction=reference_predictions,
            current_prediction=current_predictions,
        )
        return report.as_dict()


if __name__ == "__main__":
    # Ejemplo de uso
    logging.basicConfig(level=logging.INFO)
    
    # Crear datos de ejemplo
    np.random.seed(42)
    ref_data = pd.DataFrame({
        "RPM": np.random.normal(1500, 100, 1000),
        "Presion_Aceite": np.random.normal(40, 5, 1000),
        "Temp_Agua": np.random.normal(80, 10, 1000),
        "KW": np.random.normal(200, 30, 1000),
    })
    
    ref_predictions = pd.Series(np.random.normal(50, 10, 1000))
    
    # Inicializar monitor
    monitor = DriftMonitor(
        reference_data=ref_data,
        reference_predictions=ref_predictions,
        feature_columns=["RPM", "Presion_Aceite", "Temp_Agua", "KW"],
    )
    
    # Crear datos actuales con algo de drift
    cur_data = pd.DataFrame({
        "RPM": np.random.normal(1600, 150, 500),  # Drift en RPM
        "Presion_Aceite": np.random.normal(45, 6, 500),  # Drift en presión
        "Temp_Agua": np.random.normal(85, 12, 500),  # Drift en temperatura
        "KW": np.random.normal(210, 35, 500),
    })
    
    cur_predictions = pd.Series(np.random.normal(55, 12, 500))
    cur_actual = pd.Series(np.random.normal(50, 11, 500))
    
    # Generar reporte
    report = monitor.generate_drift_report(
        current_data=cur_data,
        current_predictions=cur_predictions,
        current_actual=cur_actual,
    )
    
    print("\n=== DRIFT MONITORING REPORT ===")
    print(json.dumps(report, indent=2, default=str))
    
    print("\n=== ALERTS ===")
    for alert in report.get("alerts", []):
        print(f"[{alert['severity']}] {alert['type']}: {alert['message']}")
    
    # Exportar métricas Prometheus
    prom_metrics = monitor.export_prometheus_metrics(report)
    print("\n=== PROMETHEUS METRICS ===")
    print(prom_metrics)
