import numpy as np
from sklearn.linear_model import LinearRegression
from typing import List, Dict, Optional

class MaintenanceForecaster:
    def __init__(self, warning_threshold: float = 3.0, critical_threshold: float = 5.0):
        """
        :param critical_threshold: El valor de Z-Score donde consideramos que el motor DEBE pararse.
                                   Un Z=5 significa que el valor está a 5 desviaciones estándar de lo normal.
        """
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold
        self.model = LinearRegression()

    def calculate_health_index(self, anomaly_details: Dict[str, Dict]) -> float:
        """
        Sintetiza todos los sensores en un único puntaje de degradación (0 a infinito).
        Estrategia: 'Weakest Link' (El eslabón más débil define la salud).
        """
        z_scores = []
        for sensor, data in anomaly_details.items():
            # Tomamos el valor absoluto, nos importa la desviación, sea positiva o negativa
            # Ej: Presión muy baja es tan malo como Temperatura muy alta
            val = data.get('z_score')
            try:
                z = abs(float(val))
            except Exception:
                z = 0.0
            z_scores.append(z)
        
        # Retornamos el máximo Z-score como el estado actual de degradación
        # Podríamos usar un promedio ponderado, pero en motores, si falla uno, falla todo.
        if not z_scores:
            return 0.0
        return max(z_scores)

    def predict_rul(self, health_history: List[float], time_steps_hours: List[float]) -> Dict:
        """
        Predice horas restantes basado en el historial reciente de salud.
        
        :param health_history: Lista de Health Indexes pasados [0.5, 0.6, 0.7...]
        :param time_steps_hours: Lista de horas relativas [0, 1, 2...] correspondientes a la historia
        """
        if len(health_history) < 5:
            return {
                "rul_hours": None, 
                "status": "Insufficient Data", 
                "trend": "Unknown"
            }

        # 1. Preparar datos para regresión
        X = np.array(time_steps_hours).reshape(-1, 1)
        y = np.array(health_history)
        
        # 2. Calcular tendencia actual
        self.model.fit(X, y)
        current_degradation = y[-1]
        slope = self.model.coef_[0] # Velocidad de degradación (Z-score por hora)

        # 3. Lógica de Predicción
        if current_degradation >= self.critical_threshold:
            return {
                "rul_hours": 0, 
                "status": "Maintenance Required Immediately",
                "degradation_speed": float(slope)
            }
        
        if slope <= 0:
            # Si la pendiente es negativa o cero, el motor no se está degradando (o está mejorando)
            return {
                "rul_hours": float("inf"), 
                "status": "Stable Operation",
                "degradation_speed": float(slope)
            }

        # 4. Calcular tiempo hasta cruzar el umbral crítico
        # Distancia faltante / Velocidad
        remaining_distance = self.critical_threshold - current_degradation
        hours_left = remaining_distance / slope

        return {
            "rul_hours": float(round(hours_left, 1)),
            "status": "Degrading" if hours_left < 720 else "Healthy", # Alerta si < 1 mes (aprox)
            "degradation_speed": float(slope),
            "current_health_index": float(current_degradation),
            "critical_threshold": self.critical_threshold
        }