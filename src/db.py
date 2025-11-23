import sqlite3
import json
import os
from datetime import datetime
from typing import Dict, Any
from src.config import DB_FILE


def _connect():
    # Crear carpeta si es necesario
    db_dir = os.path.dirname(DB_FILE)
    if db_dir and not os.path.exists(db_dir):
        os.makedirs(db_dir, exist_ok=True)
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = _connect()
    cur = conn.cursor()
    # Tabla principal: analyses
    cur.execute('''
    CREATE TABLE IF NOT EXISTS analyses (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        input_json TEXT,
        result_json TEXT,
        engine_status TEXT,
        hours_until_failure REAL,
        health_condition TEXT
    )
    ''')
    conn.commit()
    conn.close()


def save_analysis(input_data: Dict[str, Any], result_data: Dict[str, Any]) -> int:
    """Inserta un registro de análisis y devuelve el id."""
    conn = _connect()
    cur = conn.cursor()
    ts = result_data.get('timestamp') or datetime.utcnow().isoformat()
    engine_status = result_data.get('engine_status')
    maintenance = result_data.get('maintenance_forecast', {})
    hours = maintenance.get('hours_until_failure')
    health = maintenance.get('health_condition')

    cur.execute(
        "INSERT INTO analyses (timestamp, input_json, result_json, engine_status, hours_until_failure, health_condition) VALUES (?, ?, ?, ?, ?, ?)",
        (
            ts,
            json.dumps(input_data, default=str, ensure_ascii=False),
            json.dumps(result_data, default=str, ensure_ascii=False),
            engine_status,
            hours,
            health,
        )
    )
    conn.commit()
    rowid = cur.lastrowid
    conn.close()
    return rowid


def list_recent(limit: int = 50):
    conn = _connect()
    cur = conn.cursor()
    cur.execute("SELECT id, timestamp, engine_status, hours_until_failure, health_condition, result_json FROM analyses ORDER BY id DESC LIMIT ?", (limit,))
    rows = cur.fetchall()
    out = []
    for r in rows:
        try:
            result_json = json.loads(r['result_json']) if r['result_json'] else None
        except Exception:
            result_json = None
        out.append({
            'id': r['id'],
            'timestamp': r['timestamp'],
            'engine_status': r['engine_status'],
            'hours_until_failure': r['hours_until_failure'],
            'health_condition': r['health_condition'],
            'result': result_json
        })
    conn.close()
    return out


def get_stats():
    """Return simple statistics: total analyses, probability of non-normal, last engine_status.

    - total_analisis: integer
    - probabilidad_promedio: fraction of analyses with engine_status != 'Normal' (0-1)
    - ultimo_estado: 0 if last engine_status == 'Normal', 1 if not, None if no records
    """
    conn = _connect()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) as c FROM analyses")
    total = cur.fetchone()['c']

    if total == 0:
        conn.close()
        return {
            'total_analisis': 0,
            'probabilidad_promedio': 0.0,
            'ultimo_estado': None
        }

    cur.execute("SELECT COUNT(*) as c FROM analyses WHERE engine_status IS NOT NULL AND engine_status != 'Normal'")
    non_normal = cur.fetchone()['c']

    cur.execute("SELECT engine_status FROM analyses ORDER BY id DESC LIMIT 1")
    last = cur.fetchone()
    last_status = last['engine_status'] if last else None

    conn.close()

    prob = float(non_normal) / float(total) if total > 0 else 0.0
    ultimo_estado = None
    if last_status is not None:
        ultimo_estado = 0 if last_status == 'Normal' else 1

    return {
        'total_analisis': int(total),
        'probabilidad_promedio': prob,
        'ultimo_estado': ultimo_estado
    }
