"""
validate.py
===========
Carga model.pkl generado por train.py y evalúa su desempeño sobre
el conjunto de prueba del dataset Algerian Forest Fires.

Si las métricas no superan los umbrales definidos, el proceso
termina con sys.exit(1), lo que hace fallar el job de GitHub Actions
y detiene el pipeline CI/CD.

Conceptos MLOps que cubre:
  - Quality gate: umbral de métricas como criterio de aceptación
  - Reproducibilidad: mismo random_state que en entrenamiento
  - Salida de proceso como señal al orquestador (CI/CD)

Dataset: Algerian Forest Fires — UCI Machine Learning Repository (CC BY 4.0)
Fuente: Abid, F. (2019). https://doi.org/10.24432/C5KW4N
"""

import os
import sys

import joblib
import pandas as pd
import yaml
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ──────────────────────────────────────────────
# 1. UMBRALES DE CALIDAD (quality gate)
# ──────────────────────────────────────────────
# El modelo debe superar AMBOS umbrales para pasar.
# Para GradientBoostingRegressor sobre FWI (rango 0–31.1),
# valores típicos reportados: RMSE < 2.5, R² > 0.90
THRESHOLD_RMSE = 4.0    # RMSE máximo aceptable
THRESHOLD_R2   = 0.80   # R² mínimo aceptable

# ──────────────────────────────────────────────
# 2. RUTAS
# ──────────────────────────────────────────────
model_pkl_path = os.path.join(os.getcwd(), "model.pkl")
config_path    = os.path.join(os.getcwd(), "config.yaml")

print("[validate] ─────────────────────────────────────────────")
print("[validate]  QUALITY GATE — Algerian Forest Fires FWI")
print("[validate] ─────────────────────────────────────────────")
print(f"[validate] Buscando modelo en: {model_pkl_path}")

# ──────────────────────────────────────────────
# 3. CARGAR MODELO
# ──────────────────────────────────────────────
if not os.path.exists(model_pkl_path):
    print(f"[validate] ❌ ERROR: No se encontró model.pkl")
    print(f"[validate]    Archivos en CWD: {os.listdir(os.getcwd())}")
    sys.exit(1)

model = joblib.load(model_pkl_path)
print(f"[validate] Modelo cargado. Tipo: {type(model).__name__}")

# ──────────────────────────────────────────────
# 4. CARGAR CONFIGURACIÓN Y DATOS
# ──────────────────────────────────────────────
with open(config_path, "r") as f:
    config = yaml.safe_load(f)

data_url    = config["data"]["url"]
target      = config["data"]["target"]
test_size   = config["data"]["test_size"]
random_state = config["data"]["random_state"]

print(f"[validate] Cargando dataset desde: {data_url}")
df = pd.read_csv(data_url)
df.columns = df.columns.str.strip()

# Eliminar columnas no numéricas (mismo preprocesamiento que train.py)
cols_to_drop = []
for col in df.columns:
    if df[col].dtype == object or col.lower() in ["classes", "region", "day", "month", "year"]:
        cols_to_drop.append(col)
df = df.drop(columns=cols_to_drop)
df = df.apply(pd.to_numeric, errors="coerce").dropna()

X = df.drop(columns=[target])
y = df[target]

# Mismo random_state que train.py para reproducibilidad
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)

_, X_test, _, y_test = train_test_split(
    X_scaled, y, test_size=test_size, random_state=random_state
)

print(f"[validate] X_test shape: {X_test.shape}")

# ──────────────────────────────────────────────
# 5. PREDICCIÓN Y MÉTRICAS
# ──────────────────────────────────────────────
try:
    y_pred = model.predict(X_test)
except ValueError as exc:
    print(f"[validate] ❌ Error de dimensiones al predecir: {exc}")
    sys.exit(1)

mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)

print(f"\n[validate] 📊 Métricas obtenidas:")
print(f"[validate]    MSE  = {mse:.4f}")
print(f"[validate]    RMSE = {rmse:.4f}  (umbral ≤ {THRESHOLD_RMSE})")
print(f"[validate]    MAE  = {mae:.4f}")
print(f"[validate]    R²   = {r2:.4f}   (umbral ≥ {THRESHOLD_R2})")

# ──────────────────────────────────────────────
# 6. QUALITY GATE
# ──────────────────────────────────────────────
pasa_rmse = rmse <= THRESHOLD_RMSE
pasa_r2   = r2   >= THRESHOLD_R2

print(f"\n[validate] 🔍 Evaluación quality gate:")
print(f"[validate]    RMSE ≤ {THRESHOLD_RMSE}: {'✅ PASA' if pasa_rmse else '❌ FALLA'}")
print(f"[validate]    R²   ≥ {THRESHOLD_R2}:  {'✅ PASA' if pasa_r2 else '❌ FALLA'}")

if pasa_rmse and pasa_r2:
    print("\n[validate] ✅ El modelo PASA el quality gate. Pipeline continúa.")
    sys.exit(0)
else:
    print("\n[validate] ❌ El modelo NO supera el quality gate. Deteniendo pipeline.")
    sys.exit(1)
