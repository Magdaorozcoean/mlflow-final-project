"""
Pipeline de Machine Learning — Predicción del Fire Weather Index (FWI)
Dataset: Algerian Forest Fires — UCI Machine Learning Repository (CC BY 4.0)
Fuente: Abid, F. (2019). https://doi.org/10.24432/C5KW4N

Objetivo: Predecir el índice de peligro de incendio forestal (FWI)
a partir de variables meteorológicas registradas en dos regiones de Argelia
(Bejaia y Sidi Bel-Abbes) durante el verano de 2012.

Autor: Proyecto Final MLOps — Maestría en Ciencia de Datos, EAN
"""

import os
import pandas as pd
import numpy as np
import yaml
import joblib
import mlflow
import mlflow.sklearn
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from mlflow.models.signature import infer_signature


# ─────────────────────────────────────────────
# 1. Cargar configuración
# ─────────────────────────────────────────────
def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────
# 2. Carga del Dataset
# ─────────────────────────────────────────────
def load_data(url: str) -> pd.DataFrame:
    print(f"[INFO] Descargando dataset desde:\n       {url}\n")

    try:
        df = pd.read_csv(url)
    except Exception:
        # Fallback: descarga alternativa desde UCI directamente via ucimlrepo
        print("[WARN] URL principal falló. Intentando via ucimlrepo...")
        from ucimlrepo import fetch_ucirepo
        repo = fetch_ucirepo(id=547)
        df = pd.concat([repo.data.features, repo.data.targets], axis=1)

    # Limpiar nombres de columnas (espacios extra frecuentes en este dataset)
    df.columns = df.columns.str.strip()

    print(f"[INFO] Dataset cargado: {df.shape[0]} filas x {df.shape[1]} columnas")
    print(f"[INFO] Columnas: {list(df.columns)}\n")
    return df


# ─────────────────────────────────────────────
# 3. Preprocesamiento
# ─────────────────────────────────────────────
def preprocess(df: pd.DataFrame, target: str, test_size: float, random_state: int):
    print("[INFO] ── Preprocesamiento ──────────────────────────")

    # 3.1 Eliminar columnas no numéricas (fecha, región, clase)
    cols_to_drop = []
    for col in df.columns:
        if df[col].dtype == object or col.lower() in ["classes", "region", "day", "month", "year"]:
            cols_to_drop.append(col)
    if cols_to_drop:
        print(f"  Columnas eliminadas (no numéricas/irrelevantes): {cols_to_drop}")
        df = df.drop(columns=cols_to_drop)

    # 3.2 Forzar tipos numéricos (el dataset original puede tener espacios)
    df = df.apply(pd.to_numeric, errors="coerce")

    # 3.3 Nulos
    nulos_antes = df.isnull().sum().sum()
    print(f"  Valores nulos encontrados: {nulos_antes}")
    df = df.dropna()
    print(f"  Filas tras eliminar nulos: {len(df)}")

    # 3.4 Estadísticas descriptivas
    print("\n[INFO] Estadísticas descriptivas:")
    print(df.describe().round(2).to_string())

    # 3.5 Separar features / target
    X = df.drop(columns=[target])
    y = df[target]
    print(f"\n  Features usadas ({len(X.columns)}): {list(X.columns)}")
    print(f"  Variable objetivo: {target}  —  rango [{y.min():.1f}, {y.max():.1f}]")

    # 3.6 Escalamiento
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X),
        columns=X.columns,
        index=X.index
    )

    # 3.7 Split entrenamiento / prueba
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size=test_size,
        random_state=random_state
    )
    print(f"\n  Train: {len(X_train)} muestras  |  Test: {len(X_test)} muestras")

    return X_train, X_test, y_train, y_test, X_scaled


# ─────────────────────────────────────────────
# 4. Entrenamiento + MLflow
# ─────────────────────────────────────────────
def train_and_evaluate(X_train, X_test, y_train, y_test, X_full, params: dict, config: dict):
    print("\n[INFO] ── Entrenamiento ─────────────────────────────")

    tracking_uri = config["mlflow"]["tracking_uri"]
    if not tracking_uri.startswith("file://") and not tracking_uri.startswith("http"):
        tracking_uri = "file://" + os.path.abspath(tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name="algerian-fwi-gbr") as run:

        # ── Modelo ──────────────────────────────────────────
        model = GradientBoostingRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            random_state=params["random_state"]
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # ── Métricas ─────────────────────────────────────────
        mse  = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae  = mean_absolute_error(y_test, y_pred)
        r2   = r2_score(y_test, y_pred)

        print(f"\n  {'Métrica':<8} {'Valor':>10}")
        print(f"  {'─'*20}")
        print(f"  {'MSE':<8} {mse:>10.4f}")
        print(f"  {'RMSE':<8} {rmse:>10.4f}")
        print(f"  {'MAE':<8} {mae:>10.4f}")
        print(f"  {'R²':<8} {r2:>10.4f}")

        # ── Registro MLflow ──────────────────────────────────
        # Parámetros
        mlflow.log_param("n_estimators",  params["n_estimators"])
        mlflow.log_param("max_depth",     params["max_depth"])
        mlflow.log_param("learning_rate", params["learning_rate"])
        mlflow.log_param("random_state",  params["random_state"])
        mlflow.log_param("dataset", "Algerian Forest Fires — UCI CC BY 4.0")
        mlflow.log_param("target",  "FWI (Fire Weather Index)")

        # Métricas
        mlflow.log_metric("mse",  mse)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae",  mae)
        mlflow.log_metric("r2",   r2)

        # Modelo con firma e input example (requerido para "Se excede" en rúbrica)
        signature    = infer_signature(X_train, model.predict(X_train))
        input_example = X_full.iloc[:5]

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
            registered_model_name="algerian-fwi-model"
        )

        print(f"\n[MLflow] Experimento : {config['mlflow']['experiment_name']}")
        print(f"[MLflow] Run ID      : {run.info.run_id}")
        print(f"[MLflow] URI         : {config['mlflow']['tracking_uri']}")
        print(f"[MLflow] Artefactos  : model/ (signature + input_example registrados)")

    # ── Guardar model.pkl para validate.py (quality gate) ───────
    model_pkl_path = os.path.join(os.getcwd(), "model.pkl")
    joblib.dump(model, model_pkl_path)
    print(f"[train]  model.pkl guardado en: {model_pkl_path}")

    return model


# ─────────────────────────────────────────────
# 5. Main
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  PIPELINE ML — FIRE WEATHER INDEX (FWI)")
    print("  Algerian Forest Fires — UCI Machine Learning Repository")
    print("=" * 60 + "\n")

    config = load_config()

    df = load_data(config["data"]["url"])

    X_train, X_test, y_train, y_test, X_full = preprocess(
        df=df,
        target=config["data"]["target"],
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"]
    )

    train_and_evaluate(
        X_train, X_test, y_train, y_test, X_full,
        params=config["model"],
        config=config
    )

    print("\n[INFO] ✓ Pipeline completado exitosamente.")
    print("[INFO] Para ver resultados: mlflow ui  →  http://localhost:5000\n")


if __name__ == "__main__":
    main()
