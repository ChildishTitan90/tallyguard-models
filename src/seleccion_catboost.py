"""CatBoost con selección fija (E35) o importancia calculada dentro de cada fold (E36)."""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

if __package__:
    from . import boosting_fraude as bf
    from . import ensambles_fraude as ef
else:
    import boosting_fraude as bf
    import ensambles_fraude as ef


TAMANOS = (10, 15, 20, 25, 30)
FIJAS_E22 = tuple(ef.EN_LOG + ef.DIRECTAS)


def _columnas(X, nombres):
    return X.loc[:, list(nombres)]


def ajustar_subconjunto(X, y, nombres):
    """Seleccionar por nombre en inferencia y conservar el orden original durante el ajuste."""
    nombres = tuple(nombres)
    seleccion = set(nombres)
    if (not nombres or len(seleccion) != len(nombres) or not seleccion.issubset(X.columns)
            or not X.index.equals(y.index)):
        raise ValueError("Revisa las variables y la alineación del subconjunto.")
    columnas = [c for c in X.columns if c in seleccion]
    preparar = FunctionTransformer(_columnas, kw_args={"nombres": columnas}, validate=False)
    cat = bf.crear_booster("CatBoost", X[columnas])
    return Pipeline([("seleccion", preparar), *cat.steps]).fit(X, y)


def importancia_catboost(modelo, columnas):
    """La importancia corresponde al CatBoost completo ajustado en el prefijo."""
    cat = modelo["clasificador"]
    if list(cat.feature_names_) != list(columnas):
        raise ValueError("Los nombres de las variables no coinciden con el orden del ajuste.")
    valores = cat.get_feature_importance(type="PredictionValuesChange", thread_count=4)
    if not np.isfinite(valores).all():
        raise ValueError("Hay importancias no finitas.")
    return pd.Series(valores, index=columnas, name="importancia").sort_values(
        ascending=False, kind="stable"
    )


def oof_seleccion(X, y, meses, *, fijas=None, tamanos=TAMANOS):
    """Cada mes usa exclusivamente datos anteriores, tanto al seleccionar como al entrenar."""
    bf._comprobar_historial(X, y, meses)
    if (not meses.drop_duplicates().reset_index(drop=True).equals(
            pd.Series(pd.period_range("2026-01", "2026-08", freq="M")))):
        raise ValueError("Se necesitan los ocho meses completos de desarrollo.")
    cantidades = (len(fijas),) if fijas is not None else tuple(tamanos)
    if not cantidades or any(k <= 0 or k >= X.shape[1] for k in cantidades):
        raise ValueError("El tamaño de cada subconjunto debe ser inferior al total.")

    bloques, rankings, tiempos = [], {}, []
    for mes in meses.unique()[1:]:
        previos, actuales = meses.lt(mes), meses.eq(mes)
        entrada, objetivo, lote = X.loc[previos], y.loc[previos], X.loc[actuales]
        inicio = perf_counter()
        # El modelo de referencia conserva exactamente la configuración de E32.
        completo = bf.crear_booster("CatBoost", entrada).fit(entrada, objetivo)
        predicciones = {X.shape[1]: completo.predict_proba(lote)[:, 1]}
        if fijas is None:
            ranking = importancia_catboost(completo, entrada.columns)
            rankings[str(mes)] = ranking
        segundos = {X.shape[1]: perf_counter() - inicio}
        for k in cantidades:
            inicio = perf_counter()
            columnas = fijas if fijas is not None else ranking.index[:k]
            modelo = ajustar_subconjunto(entrada, objetivo, columnas)
            predicciones[k] = modelo.predict_proba(lote)[:, 1]
            segundos[k] = perf_counter() - inicio
        bloques.append(pd.DataFrame(predicciones, index=lote.index))
        tiempos.append(segundos)
        print(f"{mes} · entrenamiento hasta {meses.loc[previos].max()} · {len(lote):,} predicciones por variante",
              flush=True)

    scores = pd.concat(bloques, verify_integrity=True)
    if (not scores.index.equals(X.index[meses.gt(meses.min())]) or not np.isfinite(scores).all().all()
            or not scores.ge(0).all().all() or not scores.le(1).all().all()):
        raise ValueError("Revisa la cobertura y el rango de las predicciones.")
    return scores, pd.DataFrame(rankings).reindex(X.columns), pd.DataFrame(tiempos).sum()


def evaluar_tamanos(scores, oof, y, meses, tasa):
    """Comparar cada octava señal sola y combinada con las siete de E25."""
    filas, folds = [], {}
    for k in scores:
        individual = bf.evaluar_booster_mensual(scores[k], y, meses, tasa)
        octava = scores[[k]].rename(columns={k: "CatBoost"})
        datos = bf.combinar_señales(oof, octava)
        ensamble = ef.validar_meta(datos, y, meses, tasa_alertas=tasa)
        folds[k] = (individual, ensamble)
        filas.append({
            "variables_catboost": k,
            "AP_individual": individual["AP"].mean(),
            "TP_individual": int(individual["fraudes_detectados"].sum()),
            "AP_ensamble": ensamble["AP"].mean(),
            "desv_AP_ensamble": ensamble["AP"].std(ddof=0),
            "TP_ensamble": int(ensamble["fraudes_detectados"].sum())
        })
    return pd.DataFrame(filas).set_index("variables_catboost").sort_index(), folds


def elegir_tamano(resumen, total):
    """Comparar los subconjuntos reducidos. El CatBoost completo es el control de E32."""
    reducidos = resumen.loc[resumen.index < total].sort_index()
    if reducidos.empty:
        raise ValueError("No hay subconjuntos para comparar.")
    orden = reducidos.sort_values(
        ["AP_ensamble", "TP_ensamble", "desv_AP_ensamble", "variables_catboost"],
        ascending=[False, False, True, True]
    )
    return int(orden.index[0])
