import streamlit as st
import requests
import pandas as pd
from datetime import datetime
import time

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Sistema de Mantenimiento - Motor Generador", layout="wide", initial_sidebar_state="collapsed")

# Inicializar valores por defecto para que la sección de resultados esté visible al inicio
if 'ultimo_resultado' not in st.session_state:
    st.session_state['ultimo_resultado'] = {
        'timestamp': None,
        'engine_status': 'Sin datos',
        'maintenance_forecast': {
            'hours_until_failure': None,
            'health_condition': 'N/A',
            'current_degradation_level': 'N/A'
        },
        'sensor_analysis': {
            # 'variable': None,
            # 'actual': None,
            # 'expected': None,
            # # 'z_score': z,
            # 'status': None,
        }
    }
if 'prediccion_valor' not in st.session_state:
    st.session_state['prediccion_valor'] = 0

st.markdown("""
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <style>
    * {
        font-family: 'Source Sans Pro', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    }
    .navbar {
        background: #1a1a1a;
        padding: 1.5rem 2rem;
        border-radius: 8px;
        margin-bottom: 2rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    .navbar h1 {
        color: #ffffff;
        margin: 0;
        font-size: 1.8rem;
        font-weight: 600;
        font-family: 'Source Sans Pro', sans-serif;
    }
    .card {
        background: #ffffff;
        padding: 1.5rem;
        border-radius: 8px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.12);
        border: 1px solid #e0e0e0;
        height: 100%;
        font-family: 'Source Sans Pro', sans-serif;
        transition: box-shadow 0.3s ease, transform 0.3s ease;
        cursor: default;
    }
    .card:hover {
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        transform: translateY(-2px);
    }
    .card h3 {
        margin: 0 0 0.75rem 0;
        color: #666666;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-weight: 600;
        font-family: 'Source Sans Pro', sans-serif;
    }
    .card .valor {
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0.5rem 0;
        color: #1a1a1a;
        font-family: 'Source Sans Pro', sans-serif;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        font-family: 'Source Sans Pro', sans-serif;
    }
    .input-icon {
        display: inline-block;
        margin-right: 8px;
        width: 18px;
        text-align: center;
    }
    div[data-testid="stDataFrame"] > div {
        max-height: 250px;
        overflow-y: auto;
    }
    div[data-testid="stDataFrame"] table {
        max-height: 250px;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .stDeployButton {display:none;}
    footer:after {
        content:'';
        visibility: hidden;
        display: block;
        height: 0px;
        position: relative;
    }
    </style>
""", unsafe_allow_html=True)

def obtener_estadisticas():
    try:
        response = requests.get(f"{API_URL}/estadisticas")
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None

st.markdown('<div class="navbar"><h1>Sistema de Mantenimiento - Motor Generador</h1></div>', unsafe_allow_html=True)

stats = obtener_estadisticas()

col1, col2, col3 = st.columns(3)

with col1:
    total = stats['total_analisis'] if stats else 0
    st.markdown(f"""
        <div class="card">
            <h3>Análisis Totales</h3>
            <div class="valor">{total}</div>
        </div>
    """, unsafe_allow_html=True)

with col2:
    prob_promedio = stats['probabilidad_promedio'] if stats else 0.0
    st.markdown(f"""
        <div class="card">
            <h3>Probabilidad Promedio</h3>
            <div class="valor">{prob_promedio:.1%}</div>
        </div>
    """, unsafe_allow_html=True)

with col3:
    ultimo_estado = stats['ultimo_estado'] if stats else None
    estado_texto = "Requiere Mantenimiento" if ultimo_estado == 1 else "Operación Normal" if ultimo_estado == 0 else "Sin datos"
    
    st.markdown(f"""
        <div class="card">
            <h3>Último Estado</h3>
            <div class="valor">{estado_texto}</div>
        </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# with st.expander("📐 Fórmula del Modelo", expanded=False):
#     st.markdown("""
#     **Proceso de Predicción:**
    
#     1. **Normalización (StandardScaler):**
#        Cada parámetro se normaliza usando la fórmula:
       
#        $$x_{normalizado} = \frac{x - \mu}{\sigma}$$
       
#        Donde:
#        - $x$ = valor del parámetro
#        - $\mu$ = media del parámetro en el conjunto de entrenamiento
#        - $\sigma$ = desviación estándar del parámetro en el conjunto de entrenamiento
    
#     2. **Clasificación (Random Forest):**
#        - 200 árboles de decisión independientes evalúan los datos normalizados
#        - Cada árbol vota por una clase: 0 (No requiere mantenimiento) o 1 (Requiere mantenimiento)
#        - La predicción final es la **clase más votada** (mayoría simple)
#        - La probabilidad es el **porcentaje de árboles** que votaron por esa clase
    
#     **Parámetros del Modelo:**
#     - **Tipo:** Pipeline (StandardScaler + RandomForestClassifier)
#     - **Árboles:** 200
#     - **Profundidad máxima:** Ilimitada
#     - **Criterio:** Gini impurity
    
#     **Entrada:** 7 parámetros del motor → **Salida:** MAINTENANCE (0 o 1) + Probabilidad
#     """)

st.header("Análisis de Mantenimiento")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Parámetros del Motor")

    # Inputs matching SensorData schema in the API
    KW = st.number_input("KW", min_value=0.0, value=100.0, step=1.0)
    RPM = st.number_input("RPM", min_value=0.0, value=1850.0, step=1.0)
    Temp_Aire = st.number_input("Temp_Aire (°C)", min_value=-50.0, value=25.0, step=0.1)
    Presion_Combustible = st.number_input("Presion_Combustible", min_value=0.0, value=40.0, step=0.1)
    Voltaje_Bateria = st.number_input("Voltaje_Bateria (V)", min_value=0.0, value=24.0, step=0.1)
    Frecuencia = st.number_input("Frecuencia (Hz)", min_value=0.0, value=60.0, step=0.01)
    Amperios = st.number_input("Amperios (A)", min_value=0.0, value=100.0, step=1.0)

    Puerto = st.text_input("Puerto (opcional)")
    Navegando_A = st.text_input("Navegando_A (opcional)")

    st.markdown("---")
    st.write("Variables objetivo (targets) — valores actuales a evaluar:")
    Temp_Exosto = st.number_input("Temp_Exosto", min_value=0.0, value=250.0, step=0.1)
    Presion_Aceite = st.number_input("Presion_Aceite", min_value=0.0, value=60.0, step=0.1)
    Temp_Agua = st.number_input("Temp_Agua", min_value=0.0, value=70.0, step=0.1)
    Temp_Aceite = st.number_input("Temp_Aceite", min_value=0.0, value=80.0, step=0.1)
    
    if st.button("🔍 Analizar Estado de Mantenimiento", type="primary"):
        payload = {
            "KW": KW,
            "RPM": RPM,
            "Temp_Aire": Temp_Aire,
            "Presion_Combustible": Presion_Combustible,
            "Voltaje_Bateria": Voltaje_Bateria,
            "Frecuencia": Frecuencia,
            "Amperios": Amperios,
            "Puerto": Puerto if Puerto else None,
            "Navegando_A": Navegando_A if Navegando_A else None,
            "Temp_Exosto": Temp_Exosto,
            "Presion_Aceite": Presion_Aceite,
            "Temp_Agua": Temp_Agua,
            "Temp_Aceite": Temp_Aceite
        }
        try:
            response = requests.post(f"{API_URL}/analyze_full", json=payload, timeout=30)
            if response.status_code == 200:
                result = response.json()
                # Normalizar sensor_analysis: asegurar tipos numéricos donde aplique
                try:
                    sa = result.get('sensor_analysis', {}) or {}
                    for k, info in sa.items():
                        if isinstance(info, dict):
                            # expected
                            e = info.get('expected')
                            try:
                                if e is not None:
                                    info['expected'] = float(e)
                            except Exception:
                                info['expected'] = None
                            # z_score
                            z = info.get('z_score')
                            try:
                                if z is not None:
                                    info['z_score'] = float(z)
                            except Exception:
                                info['z_score'] = None
                    result['sensor_analysis'] = sa
                except Exception:
                    pass

                st.session_state['ultimo_resultado'] = result
                st.success("Análisis completado — resultados disponibles abajo.")
            else:
                try:
                    detail = response.json().get('detail')
                except Exception:
                    detail = response.text
                st.error(f"Error en análisis: {detail}")
        except Exception as e:
            st.error(f"Error al conectar con la API: {e}")
    
    # --- Controls: Training / Model Check ---
    train_col, check_col, info_col = st.columns([0.3, 0.3, 0.4])

    with train_col:
        if st.button("⚙️ Entrenar modelos (iniciar)"):
            try:
                resp = requests.post(f"{API_URL}/train/experiments")
                if resp.status_code in (200, 202):
                    st.session_state['training_started'] = str(datetime.now())
                    st.session_state['training_finished'] = False
                    st.success("Entrenamiento iniciado en background. Esperando finalización...")
                    # No hacemos st.rerun() para continuar y ejecutar el polling abajo
                else:
                    st.error(f"Error al iniciar entrenamiento: {resp.text}")
            except Exception as e:
                st.error(f"No se pudo iniciar el entrenamiento: {e}")

    with check_col:
        if st.button("🔁 Comprobar modelo / Probar con entrada actual"):
            # Usamos la misma carga que el botón de análisis para comprobar si el modelo ya existe
            try:
                test_payload = {
                    "KW": KW,
                    "RPM": RPM,
                    "Temp_Aire": Temp_Aire,
                    "Presion_Combustible": Presion_Combustible,
                    "Voltaje_Bateria": Voltaje_Bateria,
                    "Frecuencia": Frecuencia,
                    "Amperios": Amperios,
                    "Puerto": Puerto if Puerto else None,
                    "Navegando_A": Navegando_A if Navegando_A else None,
                    "Temp_Exosto": Temp_Exosto,
                    "Presion_Aceite": Presion_Aceite,
                    "Temp_Agua": Temp_Agua,
                    "Temp_Aceite": Temp_Aceite
                }
                resp = requests.post(f"{API_URL}/analyze_full", json=test_payload, timeout=20)
                if resp.status_code == 200:
                    result = resp.json()
                    try:
                        sa = result.get('sensor_analysis', {}) or {}
                        for k, info in sa.items():
                            if isinstance(info, dict):
                                try:
                                    if info.get('expected') is not None:
                                        info['expected'] = float(info['expected'])
                                except Exception:
                                    info['expected'] = None
                                try:
                                    if info.get('z_score') is not None:
                                        info['z_score'] = float(info['z_score'])
                                except Exception:
                                    info['z_score'] = None
                        result['sensor_analysis'] = sa
                    except Exception:
                        pass
                    st.success("Modelo disponible. Resultado de prueba obtenido.")
                    st.json(result)
                    st.session_state['ultimo_resultado'] = result
                    # Derivar un valor de predicción simple a partir del estado del engine
                    try:
                        prediccion_valor = 0 if result.get('engine_status') == 'Normal' else 1
                        st.session_state['prediccion_valor'] = prediccion_valor
                    except Exception:
                        pass
                else:
                    try:
                        detail = resp.json().get('detail')
                    except Exception:
                        detail = resp.text
                    st.error(f"El modelo no está listo o hubo error: {detail}")
            except Exception as e:
                st.error(f"Error comprobando modelo: {e}")

    with info_col:
        if 'training_started' in st.session_state:
            st.info(f"Entrenamiento iniciado: {st.session_state['training_started']}")

    # Polling simple para detectar finalización (solo si se inició y no se ha marcado como terminado)
    if st.session_state.get('training_started') and not st.session_state.get('training_finished', False):
        placeholder = st.empty()
        with placeholder.container():
            with st.spinner('Comprobando estado del entrenamiento...'):
                finished = False
                attempts = 30
                delay_sec = 5
                for i in range(attempts):
                    try:
                        r = requests.get(f"{API_URL}/train/status", timeout=5)
                        if r.ok and r.json().get('status') == 'finished':
                            finished = True
                            break
                    except Exception:
                        pass
                    time.sleep(delay_sec)

                if finished:
                    st.success('Entrenamiento finalizado ✅')
                    st.session_state['training_finished'] = True
                    # Intentar una predicción de prueba con los valores actuales
                    try:
                            test_payload = {
                                "KW": KW,
                                "RPM": RPM,
                                "Temp_Aire": Temp_Aire,
                                "Presion_Combustible": Presion_Combustible,
                                "Voltaje_Bateria": Voltaje_Bateria,
                                "Frecuencia": Frecuencia,
                                "Amperios": Amperios,
                                "Puerto": Puerto if Puerto else None,
                                "Navegando_A": Navegando_A if Navegando_A else None,
                                "Temp_Exosto": Temp_Exosto,
                                "Presion_Aceite": Presion_Aceite,
                                "Temp_Agua": Temp_Agua,
                                "Temp_Aceite": Temp_Aceite
                            }
                            resp = requests.post(f"{API_URL}/analyze_full", json=test_payload, timeout=20)
                            if resp.status_code == 200:
                                st.info('Predicción de prueba con el modelo entrenado:')
                                st.json(resp.json())
                            else:
                                st.warning('Modelo entrenado pero la petición de prueba falló.')
                    except Exception as e:
                        st.warning(f'Error al probar el modelo: {e}')
                else:
                    st.warning('Tiempo de espera agotado. Usa "Comprobar modelo" para reintentar manualmente.')
        placeholder.empty()
    
with col2:
    st.subheader("Historial de Análisis")
    
    try:
        response = requests.get(f"{API_URL}/clasificaciones", params={"limit": 50})
        if response.status_code == 200:
            clasificaciones = response.json()
            if clasificaciones:
                # Normalizar la respuesta para mostrar historial acorde al modelo
                rows = []
                for c in clasificaciones:
                    mf = c.get('maintenance_forecast') or {}
                    rows.append({
                        'id': c.get('id'),
                        'fecha': c.get('timestamp'),
                        'engine_status': c.get('engine_status'),
                        'hours_until_failure': mf.get('hours_until_failure'),
                        'health_condition': mf.get('health_condition')
                    })
                df = pd.DataFrame(rows)
                if not df.empty:
                    df['fecha'] = pd.to_datetime(df['fecha'])
                df_display = df[['id', 'fecha', 'engine_status', 'hours_until_failure']]
                st.dataframe(df_display, use_container_width=True, height=250)
            else:
                st.info("No hay análisis registrados")
        else:
            st.error("Error al cargar el historial")
    except Exception as e:
        st.error(f"Error: {str(e)}")
    
    
    st.markdown("---")
    st.subheader("Resultado del Análisis")
    # Recuperar resultado de forma robusta (puede venir None, string o dict)
    result = st.session_state.get('ultimo_resultado')
    if result is None:
        result = {}
    elif not isinstance(result, dict):
        # Intentar convertir a dict si es JSON o parecido
        try:
            import json
            if isinstance(result, str):
                result = json.loads(result)
            else:
                result = dict(result)
        except Exception:
            result = {}

    # Cabecera y estado general
    ts = result.get('timestamp')
    engine_status = result.get('engine_status', 'Unknown')

    top_col1, top_col2 = st.columns([0.7, 0.3])
    with top_col1:
        st.markdown(f"**Timestamp:** {ts}")
        if engine_status == 'Normal':
            st.success(f"Estado del motor: {engine_status}")
        elif engine_status == 'Warning':
            st.warning(f"Estado del motor: {engine_status}")
        elif engine_status == 'Critical':
            st.error(f"Estado del motor: {engine_status}")
        else:
            st.info(f"Estado del motor: {engine_status}")

    # Forecast de mantenimiento (métricas)
    maintenance = result.get('maintenance_forecast', {})
    hours_until = maintenance.get('hours_until_failure')
    health_condition = maintenance.get('health_condition')
    degradation = maintenance.get('current_degradation_level')

    with top_col2:
        try:
            st.metric(label="Horas hasta fallo (estim.)", value=f"{int(hours_until)} h" if hours_until is not None else "N/A")
        except Exception:
            st.metric(label="Horas hasta fallo (estim.)", value=str(hours_until))
        st.write("\n")
        st.markdown(f"**Salud:** {health_condition}")
        st.markdown(f"**Degradación actual:** {degradation}")

    st.markdown("---")

    # Desglose por sensor/target
    st.subheader("Desglose por variable (Sensor Analysis)")
    sensor_analysis = result.get('sensor_analysis', {})

    if not sensor_analysis:
            st.info("No hay detalles por sensor en la respuesta.")
            # Mostrar información de debugging si está disponible
            debug = result.get('debug')
            if debug:
                st.markdown("**Debug info (API)**")
                st.json(debug)
    else:
        # Construir tabla resumida
        rows = []
        for target, info in sensor_analysis.items():
            actual = info.get('actual')
            expected = info.get('expected')
            # z = info.get('z_score')
            status = info.get('status')
            # model_used = info.get('model_used', info.get('model', 'Unknown'))

            # Normalizar display de expected (puede ser 'N/A')
            try:
                expected_display = float(expected)
            except Exception:
                expected_display = expected

            rows.append({
                'variable': target,
                'actual': actual,
                'expected': expected_display,
                # 'z_score': z,
                'status': status,
                # 'model_used': model_used
            })

        df_targets = pd.DataFrame(rows)
        # Mostrar tabla y además permitir expanders por variable
        st.dataframe(df_targets, use_container_width=True)

        st.markdown("---")
        st.write("Detalles individuales:")
        for idx, row in df_targets.iterrows():
            var = row['variable']
            with st.expander(f"{var} — {row['status']}"):
                st.write(f"Actual: {row['actual']}")
                st.write(f"Esperado: {row['expected']}")
                st.write(f"Z-score: {row['z_score']}")
                st.write(f"Modelo usado: {row['model_used']}")

    # Si viene un id de análisis, mostrarlo (compatibilidad)
    if isinstance(result, dict) and result.get('id_clasificacion'):
        st.caption(f"ID de análisis: {result.get('id_clasificacion')}")