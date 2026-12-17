"""Ponderación temporal y predicciones de CatBoost y XGBoost para el stacking."""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

if __package__:
    from . import ensambles_fraude as ef
else:
    import ensambles_fraude as ef


def pesos_mensuales(meses, factor):
    """El mes más reciente de este ajuste es la referencia. El peso medio es uno."""
    if not 0 < factor <= 1 or meses.empty or meses.isna().any():
        raise ValueError("Revisa los meses y el factor de decaimiento.")
    edad = meses.max().ordinal - meses.astype("int64")
    pesos = factor ** edad
    return pesos / pesos.mean()


def _comprobar_historial(X, y, meses):
    if (not X.index.is_unique or not X.index.equals(y.index) or not X.index.equals(meses.index)
            or not meses.is_monotonic_increasing or meses.isna().any()):
        raise ValueError("Las entradas y etiquetas deben estar alineadas en orden cronológico.")
    prohibidas = set(ef.IDS + ef.FUGA + ["transaction_datetime"])
    if prohibidas.intersection(X.columns):
        raise ValueError("Excluye fechas completas, identificadores y campos de resultado.")


def ajustar_lgbm_temporales(X, y, tipos, meses, factor):
    """Repetir el ajuste de E22 y los cuatro especialistas cambiando solo los pesos."""
    _comprobar_historial(X, y, meses)
    if not tipos.index.equals(y.index) or not tipos.isin(ef.TIPOS).eq(y.astype(bool)).all():
        raise ValueError("Los tipos de fraude no coinciden con las etiquetas del historial.")
    pesos = pesos_mensuales(meses, factor).to_numpy()
    modelos = {"E22": ef.compacto().fit(X, y, clasificador__sample_weight=pesos)}
    for tipo in ef.TIPOS:
        objetivo = tipos.eq(tipo).astype(int)
        if objetivo.nunique() != 2:
            raise ValueError(f"Falta historial para entrenar {tipo}.")
        modelos[tipo] = ef.compacto(semillas=3, arboles=200).fit(
            X, objetivo, clasificador__sample_weight=pesos
        )
    return modelos


def _normalizar_categorias(X, categoricas):
    # Las categorías deben ser cadenas incluso con columnas de tipo string, category o nulos.
    datos = X.copy()
    for nombre in categoricas:
        datos[nombre] = datos[nombre].astype("string").fillna("Desconocido").astype(object)
    return datos


def crear_booster(nombre, X):
    """Ambas alternativas usan profundidad tres y 250 rondas fijadas de antemano."""
    categoricas = X.select_dtypes(exclude="number").columns.tolist()
    preparar = FunctionTransformer(
        _normalizar_categorias, kw_args={"categoricas": categoricas}, validate=False
    )
    if nombre == "CatBoost":
        from catboost import CatBoostClassifier

        modelo = CatBoostClassifier(
            cat_features=categoricas, loss_function="Logloss", iterations=250,
            depth=3, learning_rate=0.05, l2_leaf_reg=10.0, has_time=True,
            random_seed=42, thread_count=4, verbose=False, allow_writing_files=False
        )
    elif nombre == "XGBoost":
        from xgboost import XGBClassifier

        # Normalizar pd.NA antes de la imputación de sklearn evita comparaciones ambiguas.
        preparar = Pipeline([
            ("categorias", preparar),
            ("one_hot", ef.preprocesador(X, X.columns, escalar=False))
        ])
        modelo = XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            n_estimators=250, max_depth=3, learning_rate=0.05, reg_lambda=10.0,
            min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
            random_state=42, n_jobs=4, verbosity=0
        )
    else:
        raise ValueError(f"Modelo adicional desconocido {nombre}.")
    return Pipeline([("preparar", preparar), ("clasificador", modelo)])


def construir_oof(X, y, meses, *, nombre=None, tipos=None, factor=None):
    """Calcular únicamente las señales que cambian respecto de E25, desde febrero."""
    _comprobar_historial(X, y, meses)
    if (nombre is None) == (factor is None):
        raise ValueError("Selecciona ponderación temporal o un modelo adicional.")
    if factor is not None and (tipos is None or not tipos.index.equals(y.index)):
        raise ValueError("La ponderación requiere tipos de fraude alineados.")
    bloques = []
    for mes in sorted(meses.unique())[1:]:
        antes, ahora = meses.lt(mes), meses.eq(mes)
        datos, etiquetas = X.loc[antes], y.loc[antes]
        if factor is not None:
            modelos = ajustar_lgbm_temporales(
                datos, etiquetas, tipos.loc[antes], meses.loc[antes], factor
            )
        else:
            # El constructor y todo su preprocesamiento solo ven el prefijo de entrenamiento.
            modelos = {nombre: crear_booster(nombre, datos).fit(datos, etiquetas)}
        bloques.append(ef.puntuar_bases(modelos, X.loc[ahora]))
    nuevas = pd.concat(bloques, verify_integrity=True)
    if not nuevas.index.equals(X.index[meses.gt(meses.min())]):
        raise ValueError("Cobertura OOF incompleta.")
    return nuevas


def combinar_señales(referencia, nuevas):
    """Conservar el orden de las siete bases originales o incorporar una octava al final."""
    if list(referencia.columns) != [*ef.PESOS, *ef.TIPOS]:
        raise ValueError("Se requieren las siete señales de E25 en su orden original.")
    if not referencia.index.equals(nuevas.index) or not nuevas.index.is_unique:
        raise ValueError("Las señales no corresponden a las mismas transacciones.")
    if not np.isfinite(nuevas).all().all() or not nuevas.ge(0).all().all() or not nuevas.le(1).all().all():
        raise ValueError("Las probabilidades deben estar entre cero y uno.")
    if list(nuevas.columns) == ["E22", *ef.TIPOS]:
        salida = referencia.copy()
        salida[nuevas.columns] = nuevas
        return salida
    if list(nuevas.columns) in (["CatBoost"], ["XGBoost"]):
        return pd.concat([referencia, nuevas], axis=1, verify_integrity=True)
    raise ValueError("Columnas inesperadas para la variante.")


def evaluar_booster_mensual(scores, y, meses, tasa):
    """Medir la señal nueva por sí sola en los cuatro meses oficiales."""
    filas = []
    for mes in pd.period_range("2026-05", "2026-08", freq="M"):
        bloque = scores.loc[meses.loc[scores.index].eq(mes)]
        capacidad = max(1, round(len(bloque) * tasa))
        metricas, _ = ef.evaluar_scores(y.loc[bloque.index], bloque.to_numpy(), capacidad)
        filas.append({
            "mes_evaluado": str(mes), "AP": metricas["AP_valid"],
            "ROC_AUC": metricas["ROC_AUC_valid"], "alertas": capacidad,
            "fraudes_detectados": metricas["fraudes_detectados"]
        })
    return pd.DataFrame(filas)
