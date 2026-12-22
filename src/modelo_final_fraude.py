"""Modelo final de fraude (E32) de TG-54: evaluar, entrenar con todo el año y guardar.

Uso desde la raíz del repo:

    uv run python -m src.modelo_final_fraude

1. Reentrena E32 con enero a octubre y lo mide en noviembre y diciembre, como la prueba final.
2. Reentrena con todo 2026 y guarda `models/fraud_clf.joblib` y `models/model_card.json`.
"""

from datetime import date
from importlib.metadata import version
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

if __package__:
    from . import boosting_fraude as bf
    from . import ensambles_fraude as ef
else:
    import boosting_fraude as bf
    import ensambles_fraude as ef

VERSION = "modelo-v1"
# Elegidos con mayo–agosto en notebooks/TG54_revision_umbrales.ipynb.
UMBRAL = 0.020             # mínimo costo con supuestos de una fintech mexicana
UMBRAL_CAPACIDAD = 0.0597  # si solo se pueden revisar unas 27 alertas al día
COSTO_ALERTA_MXN = 21_000 * 1.35 / 160 / 60 * 8.5
TIPO_CAMBIO = 19.92


def cargar_datos(ruta):
    """Leer todo el CSV con la misma preparación del protocolo TG54-fraude-2026-v1."""
    datos = pd.read_csv(ruta, keep_default_na=False, na_values=[""])
    fecha = pd.to_datetime(datos["transaction_datetime"], format="%Y-%m-%d %H:%M:%S")
    assert datos["transaction_id"].is_unique and datos["is_fraud"].isin([0, 1]).all()
    datos["transaction_datetime"] = fecha
    datos["transaction_day_of_week"] = fecha.dt.day_name()
    datos["is_weekend"] = fecha.dt.day_of_week.ge(5).astype(int)
    return datos.sort_values(["transaction_datetime", "transaction_id"]).reset_index(drop=True)


def entrenar(datos):
    """Ajustar E32: ocho bases con todo el historial y la logística final con OOF mensuales."""
    X, y = ef.entradas(datos), datos["is_fraud"]
    meses = datos["transaction_datetime"].dt.to_period("M")
    with threadpool_limits(limits=2, user_api="blas"):
        oof, _ = ef.generar_oof(X, y, meses, datos["fraud_type"])
        octava = bf.construir_oof(X, y, meses, nombre="CatBoost")
        datos_meta = bf.combinar_señales(oof, octava)
        meta = ef.ajustar_meta(datos_meta, y.loc[datos_meta.index])
        bases = ef.ajustar_bases(X, y, datos["fraud_type"])
        bases["CatBoost"] = bf.crear_booster("CatBoost", X).fit(X, y)
    assert list(bases) == datos_meta.columns.tolist()
    return ef.StackingTemporal(bases, meta)


def alertar(modelo, X, umbral=UMBRAL):
    """Score de riesgo por transacción y si genera alerta."""
    score = modelo.predict_proba(X)[:, 1]
    return pd.DataFrame({"score": score, "alerta": score >= umbral}, index=X.index)


def evaluar(modelo, datos, umbral=UMBRAL):
    """Métricas de ranking, de decisión y de costo sobre un periodo etiquetado."""
    y = datos["is_fraud"].to_numpy()
    resultado = alertar(modelo, ef.entradas(datos), umbral)
    alerta, score = resultado["alerta"].to_numpy(), resultado["score"].to_numpy()
    perdida = datos["fraud_amount_lost"].to_numpy() * TIPO_CAMBIO
    tp, total = int(y[alerta].sum()), int(alerta.sum())
    revision = total * COSTO_ALERTA_MXN
    escapado = float(perdida[(y == 1) & ~alerta].sum())
    return {
        "AP": float(average_precision_score(y, score)), "ROC_AUC": float(roc_auc_score(y, score)),
        "umbral": umbral, "alertas": total,
        "alertas_por_dia": total / datos["transaction_datetime"].dt.normalize().nunique(),
        "fraudes_detectados": tp, "fraudes_reales": int(y.sum()),
        "precision": tp / total if total else float("nan"), "recall": tp / int(y.sum()),
        "costo_total_mxn": revision + escapado, "costo_sin_modelo_mxn": float(perdida.sum()),
    }


def tarjeta(datos, metricas):
    """Datos mínimos para que la app use el modelo sin abrir los notebooks."""
    X = ef.entradas(datos)
    return {
        "dominio": "fraude",
        "nombre": "Modelo de fraude E32 · v1",
        "version": VERSION, "modelo": "E32", "fecha_entrenamiento": date.today().isoformat(),
        "descripcion": "Stacking de E22, E08, E04, cuatro especialistas por tipo de fraude y CatBoost",
        "protocolo": "TG54-fraude-2026-v1",
        "entrenado_con": f"{datos['transaction_datetime'].min():%Y-%m-%d} a {datos['transaction_datetime'].max():%Y-%m-%d}",
        "filas_entrenamiento": len(datos),
        "umbral": UMBRAL, "umbral_capacidad": UMBRAL_CAPACIDAD,
        "columnas": {c: str(t) for c, t in X.dtypes.items()},
        "prueba_final": {
            "periodo": "2026-11 a 2026-12", "entrenado_con": "2026-01 a 2026-10", **metricas,
            "fuente": "src/modelo_final_fraude.py y notebooks/TG54_prueba_final.ipynb",
        },
        "versiones": {p: version(p) for p in ("scikit-learn", "lightgbm", "catboost", "pandas")},
    }


def guardar(modelo, carpeta, tarjeta_modelo):
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, carpeta / "fraud_clf.joblib", compress=3)
    (carpeta / "model_card.json").write_text(
        json.dumps(tarjeta_modelo, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main():
    raiz = Path(__file__).resolve().parents[1]
    datos = cargar_datos(raiz / "data/raw/credit_card_fraud_detection_2026.csv")
    es_prueba = datos["transaction_datetime"].ge("2026-11-01")

    print("Reentrenando con enero a octubre para medir noviembre y diciembre...")
    metricas = evaluar(entrenar(datos.loc[~es_prueba].reset_index(drop=True)),
                       datos.loc[es_prueba].reset_index(drop=True))
    print(json.dumps(metricas, indent=2))

    print("Reentrenando con todo 2026 para la app...")
    guardar(entrenar(datos), raiz / "models", tarjeta(datos, metricas))
    print("Guardado en models/fraud_clf.joblib y models/model_card.json")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
