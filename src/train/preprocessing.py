import pandas as pd
import numpy as np
from src.config import FEATURES, TARGETS, PHYSICAL_RANGES

class DataProcessor:
    def _apply_physical_constraints(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Filtra filas donde los sensores reportan valores físicamente imposibles
        según las reglas de mantenimiento.
        """
        initial_count = len(df)
        
        for col, (min_val, max_val) in PHYSICAL_RANGES.items():
            if col in df.columns:
                # Mantenemos solo lo que está DENTRO del rango
                mask = (df[col] >= min_val) & (df[col] <= max_val)
                df = df[mask]
        
        final_count = len(df)
        dropped = initial_count - final_count
        if dropped > 0:
            print(f"Physical Filter: Se eliminaron {dropped} registros por valores fuera de rango físico.")
            
        return df

    def clean_and_enrich(self, df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
        # 1. Conversión de Fechas
        if 'FechaHora' in df.columns:
            df['FechaHora'] = pd.to_datetime(df['FechaHora'])
            df = df.sort_values('FechaHora')

        # 2. Conversión Numérica Robusta
        all_cols = set(FEATURES + TARGETS)
        for col in all_cols:
            if col in df.columns and col not in ['is_port', 'is_sailing']:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        # 3. Filtrado de "Motor Apagado" (Lógica operativa básica)
        if is_training:
            df = df.dropna(subset=['RPM', 'KW'])

        # 4. APLICACIÓN DE RANGOS FÍSICOS (NUEVO)
        if is_training:
            df = self._apply_physical_constraints(df)

        # 5. Imputación y Feature Engineering
        df = df.interpolate(method='linear', limit_direction='both')
        
        # Manejo seguro de columnas de texto para One-Hot
        df['is_port'] = df['Puerto'].notna().astype(int) if 'Puerto' in df.columns else 0
        df['is_sailing'] = df['Navegando_A'].notna().astype(int) if 'Navegando_A' in df.columns else 0

        return df

    def get_train_data(self, csv_path: str):
        df = pd.read_csv(csv_path)
        df_processed = self.clean_and_enrich(df, is_training=True)
        
        # Asegurarnos de que existen todas las columnas necesarias
        valid_features = [f for f in FEATURES if f in df_processed.columns]
        valid_targets = [t for t in TARGETS if t in df_processed.columns]
        
        return df_processed[valid_features], df_processed[valid_targets]
