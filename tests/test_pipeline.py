"""
Pruebas básicas de validación del pipeline — Algerian Forest Fires
"""

import sys
import os
import pytest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.train import load_config, load_data, preprocess


def test_config_carga_correctamente():
    """El config.yaml debe tener las secciones data, model y mlflow"""
    config = load_config("config.yaml")
    assert "data"   in config
    assert "model"  in config
    assert "mlflow" in config


def test_config_tiene_target():
    """El target debe estar definido como FWI"""
    config = load_config("config.yaml")
    assert config["data"]["target"] == "FWI"


def test_dataset_descarga_y_tiene_filas():
    """El dataset debe descargarse correctamente y tener registros"""
    config = load_config("config.yaml")
    df = load_data(config["data"]["url"])
    assert isinstance(df, pd.DataFrame)
    assert df.shape[0] > 100  # mínimo esperado


def test_dataset_tiene_columna_fwi():
    """El dataset debe contener la columna objetivo FWI"""
    config = load_config("config.yaml")
    df = load_data(config["data"]["url"])
    # FWI puede venir con espacios — el preprocesamiento lo limpia
    cols = [c.strip() for c in df.columns]
    assert "FWI" in cols


def test_preprocess_no_nulos():
    """Después del preprocesamiento no debe haber valores nulos"""
    config = load_config("config.yaml")
    df = load_data(config["data"]["url"])
    X_train, X_test, y_train, y_test, _ = preprocess(
        df=df,
        target=config["data"]["target"],
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"]
    )
    assert X_train.isnull().sum().sum() == 0
    assert X_test.isnull().sum().sum() == 0


def test_preprocess_dimensiones_correctas():
    """El split 80/20 debe producir las dimensiones esperadas"""
    config = load_config("config.yaml")
    df = load_data(config["data"]["url"])
    X_train, X_test, y_train, y_test, _ = preprocess(
        df=df,
        target=config["data"]["target"],
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"]
    )
    assert len(X_train) == len(y_train)
    assert len(X_test)  == len(y_test)
    total = len(X_train) + len(X_test)
    assert total > 0
