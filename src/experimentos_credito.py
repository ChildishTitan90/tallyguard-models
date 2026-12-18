"""Datos y métricas comunes del protocolo de crédito."""

import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

SEMILLA = 42
PROTOCOLO = "credito-loan-default-v1"
TASA_REVISION = 0.10
NUMERICAS = ["loan_amount", "term", "income", "Credit_Score"]
CATEGORICAS = ["loan_limit", "loan_type", "loan_purpose", "open_credit",
               "occupancy_type", "total_units"]
VARIABLES = NUMERICAS + CATEGORICAS


def cargar_particiones(ruta):
    """Preservar la prueba del EDA y dividir el desarrollo en ajuste y validación."""
    datos = pd.read_csv(ruta, usecols=["Status", *VARIABLES])
    y = datos.pop("Status")
    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError("Status debe contener las dos clases binarias y ningún faltante.")
    desarrollo, prueba = train_test_split(y, test_size=0.2, stratify=y, random_state=SEMILLA)
    ajuste, validacion = train_test_split(
        desarrollo, test_size=0.25, stratify=desarrollo, random_state=SEMILLA
    )
    X = datos[VARIABLES]
    return X.loc[ajuste.index], ajuste, X.loc[validacion.index], validacion, len(prueba)


def metricas(y, p):
    return {
        "AP": average_precision_score(y, p),
        "ROC_AUC": roc_auc_score(y, p),
        "log_loss": log_loss(y, p),
        "Brier": brier_score_loss(y, p),
    }
