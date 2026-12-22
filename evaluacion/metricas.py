"""Métricas binarias para comparar clasificadores con la misma regla."""

import numpy as np
from sklearn.metrics import precision_score, recall_score, roc_auc_score


def evaluar(reales, predichos, *, umbral=0.5):
    """Devuelve precisión y recall al umbral, y ROC-AUC sobre los scores.

    Los scores deben corresponder a la clase positiva, en el orden de las etiquetas.
    Para ROC-AUC el lote debe contener las dos clases.
    """
    etiquetas = np.asarray(reales)
    scores = np.asarray(predichos, dtype=float)
    if etiquetas.ndim != 1 or etiquetas.shape != scores.shape:
        raise ValueError("Las etiquetas y los scores deben ser vectores de la misma longitud.")
    if not np.isin(etiquetas, [0, 1]).all() or np.unique(etiquetas).size != 2:
        raise ValueError("Se requieren etiquetas binarias con ambas clases para calcular ROC-AUC.")
    if not np.isfinite(scores).all() or not np.isfinite(umbral):
        raise ValueError("Los scores y el umbral deben ser finitos.")

    alertas = scores >= umbral
    return {
        "precision": float(precision_score(etiquetas, alertas, zero_division=0)),
        "recall": float(recall_score(etiquetas, alertas, zero_division=0)),
        "roc_auc": float(roc_auc_score(etiquetas, scores)),
    }
