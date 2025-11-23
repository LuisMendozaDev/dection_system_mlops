# src/api/schemas.py
from pydantic import BaseModel, Field
from typing import Optional

class SensorData(BaseModel):
    # Contexto (Inputs)
    KW: float
    RPM: float
    Temp_Aire: float
    Presion_Combustible: float
    Voltaje_Bateria: float
    Frecuencia: float
    Amperios: float
    
    Puerto: Optional[str] = None
    Navegando_A: Optional[str] = None
    
    # Variables a Diagnosticar (Targets)
    Temp_Exosto: float
    Presion_Aceite: float
    Temp_Agua: float
    Temp_Aceite: float