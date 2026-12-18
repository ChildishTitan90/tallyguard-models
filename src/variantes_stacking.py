"""Variantes de E25 con restricciones, clasificación multiclase o historial causal."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.validation import check_is_fitted, validate_data

if __package__:
    from . import ensambles_fraude as ef
else:
    import ensambles_fraude as ef


def validar_variante(datos, y, meses, tasa, ajustar):
    """En mayo–agosto ajustar una combinación nueva en cada prefijo de las OOF."""
    periodos = meses.loc[datos.index]
    if not datos.index.is_unique or not periodos.is_monotonic_increasing:
        raise ValueError("Se requieren predicciones cronológicas con índices únicos.")
    filas = []
    for mes in pd.period_range("2026-05", "2026-08", freq="M"):
        historia = datos.loc[periodos.lt(mes)]
        actual = datos.loc[periodos.eq(mes)]
        modelo = ajustar(historia, y.loc[historia.index])
        prob = modelo.predict_proba(actual)[:, 1]
        verdad = y.loc[actual.index]
        k = max(1, round(tasa * len(actual)))
        resultado, _ = ef.evaluar_scores(verdad, prob, k)
        filas.append({
            "mes_evaluado": str(mes), "meta_hasta": str(periodos.loc[historia.index].max()),
            "filas_meta": len(historia), "AP": resultado["AP_valid"],
            "ROC_AUC": resultado["ROC_AUC_valid"], "alertas": k,
            "fraudes": int(verdad.sum()), "fraudes_detectados": resultado["fraudes_detectados"]
        })
    return pd.DataFrame(filas)


class LogisticaNoNegativa(ClassifierMixin, BaseEstimator):
    """E28. Logística binaria L2 con intercepto libre y coeficientes acotados."""

    def __init__(self, C=0.1):
        self.C = C

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        if self.C <= 0 or not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("Se necesitan C positivo y ambas clases 0 y 1.")

        def objetivo(parametros):
            pesos, sesgo = parametros[:-1], parametros[-1]
            z = X @ pesos + sesgo
            # Suma de pérdidas logísticas y penalización de las pendientes, como en E25.
            perdida = np.logaddexp(0.0, z).sum() - y @ z + (pesos @ pesos) / (2 * self.C)
            error = expit(z) - y
            gradiente = np.r_[X.T @ error + pesos / self.C, error.sum()]
            return perdida, gradiente

        inicio = np.r_[np.zeros(X.shape[1]), np.log(y.mean() / (1 - y.mean()))]
        solucion = minimize(
            objetivo, inicio, jac=True, method="L-BFGS-B",
            bounds=[(0.0, None)] * X.shape[1] + [(None, None)],
            options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-7}
        )
        if not solucion.success:
            raise RuntimeError(f"La logística restringida no convergió. {solucion.message}")
        self.classes_ = np.array([0, 1])
        self.coef_ = solucion.x[None, :-1]
        self.intercept_ = solucion.x[-1:]
        self.n_iter_ = np.array([solucion.nit])
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "coef_")
        X = validate_data(self, X, reset=False, dtype=np.float64)
        p = expit(X @ self.coef_[0] + self.intercept_[0])
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def ajustar_no_negativa(scores, y):
    if not scores.index.equals(y.index):
        raise ValueError("Las señales y las etiquetas no están alineadas.")
    return Pipeline([
        ("log_odds", FunctionTransformer(ef.log_odds, validate=False)),
        ("escalado", StandardScaler()),
        ("logistica", LogisticaNoNegativa(C=0.1))
    ]).fit(scores, y)


# E29. Un solo clasificador de cinco clases con el mismo tratamiento compacto.
CLASES = ("Legitimate", *ef.TIPOS)


def ajustar_multiclase(X, tipos):
    if not X.index.equals(tipos.index) or set(tipos.unique()) != set(CLASES):
        raise ValueError("Revisa el índice y las cinco clases del historial.")
    modelo = ef.compacto(semillas=1, arboles=200)
    base = modelo["clasificador"].estimators[0][1]
    clasificador = clone(base).set_params(objective="multiclass", num_class=len(CLASES))
    return modelo.set_params(clasificador=clasificador).fit(X, tipos)


def probabilidades_tipos(modelo, X):
    # El clasificador puede ordenar los nombres de las clases alfabéticamente.
    p = pd.DataFrame(modelo.predict_proba(X), index=X.index, columns=modelo.classes_)
    if set(p.columns) != set(CLASES) or not np.isfinite(p).all().all():
        raise ValueError("Faltan clases o probabilidades válidas.")
    p = p[list(CLASES)]
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-10)
    return p


def oof_multiclase(X, tipos, meses):
    if not X.index.equals(meses.index) or not meses.is_monotonic_increasing:
        raise ValueError("Revisa el orden temporal de las entradas.")
    bloques = []
    for mes in sorted(meses.unique())[1:]:
        anterior, actual = meses.lt(mes), meses.eq(mes)
        modelo = ajustar_multiclase(X.loc[anterior], tipos.loc[anterior])
        bloques.append(probabilidades_tipos(modelo, X.loc[actual]))
    return pd.concat(bloques, verify_integrity=True)


def unir_multiclase(generales, p_tipos):
    if not generales.index.equals(p_tipos.index):
        raise ValueError("Revisa el orden de las probabilidades multiclase.")
    return pd.concat([generales[list(ef.PESOS)], p_tipos[list(ef.TIPOS)]], axis=1)


class StackingMulticlase:
    def __init__(self, bases, multiclase, meta):
        self.bases = {k: bases[k] for k in ef.PESOS}
        self.multiclase = multiclase
        self.meta = meta

    def predict_proba(self, X):
        señales = unir_multiclase(
            ef.puntuar_bases(self.bases, X), probabilidades_tipos(self.multiclase, X)
        )
        return self.meta.predict_proba(señales)


# E33. Solo estos campos intervienen en la construcción del historial.
CLIENTE = "customer_id"
FECHA = "transaction_datetime"
MONTO = "transaction_amount"
CATEGORIA = "merchant_category"
CANAL = "transaction_channel"
DISPOSITIVO = "device_type"
CONTEXTO = [CLIENTE, FECHA, MONTO, CATEGORIA, CANAL, DISPOSITIVO]


def _resumen_anterior(datos, grupos):
    # Agrupar primero por instante excluye también las operaciones simultáneas.
    claves = [*grupos, FECHA]
    momentos = (datos.groupby(claves, sort=False, dropna=False, observed=True)[MONTO]
                .agg(cantidad="size", monto="sum").reset_index().sort_values(FECHA))
    grupo = momentos.groupby(grupos, sort=False, dropna=False, observed=True)
    momentos["previas"] = grupo["cantidad"].cumsum() - momentos["cantidad"]
    momentos["acumulado"] = grupo["monto"].cumsum()
    momentos["suma"] = grupo["acumulado"].shift(fill_value=0.0)
    momentos["anterior"] = grupo[FECHA].shift()
    resumen = momentos.set_index(claves)[["previas", "suma", "anterior"]]
    return datos[claves].join(resumen, on=claves, validate="m:1")


def historial_cliente(actuales, anteriores=None):
    """Solo eventos anteriores a cada timestamp, sin etiquetas, incluso dentro del lote."""
    partes = [] if anteriores is None else [anteriores[CONTEXTO]]
    datos = pd.concat([*partes, actuales[CONTEXTO]], ignore_index=True)
    datos[FECHA] = pd.to_datetime(datos[FECHA], errors="raise")
    if datos[[CLIENTE, FECHA, MONTO]].isna().any().any() or datos[MONTO].lt(0).any():
        raise ValueError("Se necesitan cliente, fecha y monto no negativo.")
    resumen = _resumen_anterior(datos, [CLIENTE])
    categoria = _resumen_anterior(datos, [CLIENTE, CATEGORIA])
    conocido = resumen["previas"].gt(0)

    def monto_relativo(historial):
        # Diferencia de logaritmos equivalente al log del cociente con suavizado de una unidad.
        media = historial["suma"].div(historial["previas"].replace(0, np.nan))
        return (np.log1p(datos[MONTO]) - np.log1p(media)).fillna(0.0)

    def nuevo(campo):
        orden = datos.sort_values(FECHA, kind="stable")
        primera = orden.groupby([CLIENTE, campo], dropna=False)[FECHA].cummin().reindex(datos.index)
        return (conocido & datos[FECHA].eq(primera)).astype(int)

    horas = (datos[FECHA] - resumen["anterior"]).dt.total_seconds().div(3600)
    historial = pd.DataFrame({
        "sin_historial": (~conocido).astype(int),
        "log_operaciones_previas": np.log1p(resumen["previas"]),
        "log_horas_desde_ultima": np.log1p(horas.fillna(0.0)),
        "log_monto_relativo": monto_relativo(resumen),
        "log_monto_categoria": monto_relativo(categoria),
        "categoria_nueva": (conocido & categoria["previas"].eq(0)).astype(int),
        "canal_nuevo": nuevo(CANAL),
        "dispositivo_nuevo": nuevo(DISPOSITIVO)
    })
    return historial.tail(len(actuales)).set_axis(actuales.index)


def unir_historial(scores, historial):
    if not scores.index.equals(historial.index):
        raise ValueError("Las señales y el historial deben corresponder a las mismas filas.")
    return pd.concat([scores, historial], axis=1, verify_integrity=True)


def transformar_historial(datos):
    # Los cocientes ya están en logaritmos y pueden tomar valores negativos.
    siete = [*ef.PESOS, *ef.TIPOS]
    return unir_historial(ef.log_odds(datos[siete]), datos.drop(columns=siete))


def ajustar_historico(datos, y):
    if not datos.index.equals(y.index):
        raise ValueError("Las entradas históricas y el objetivo deben estar alineados.")
    return Pipeline([
        ("historial", FunctionTransformer(transformar_historial, validate=False)),
        ("escalado", StandardScaler()),
        ("logistica", LogisticRegression(C=0.1, max_iter=2000))
    ]).fit(datos, y)


class StackingHistorico:
    """Recibe las variables del protocolo, más cliente y fecha para consultar el historial."""

    def __init__(self, bases, meta, columnas):
        self.bases = bases
        self.meta = meta
        self.columnas = list(columnas)

    def predict_proba(self, operaciones, *, historial):
        # El llamador aporta las transacciones previas sin repetir el lote consultado.
        scores = ef.puntuar_bases(self.bases, operaciones[self.columnas])
        contexto = historial_cliente(operaciones, historial)
        return self.meta.predict_proba(unir_historial(scores, contexto))
