"""Comparación de mejoras de C11 con calibración y búsqueda temporal independientes."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from . import experimentos_bondora as b

PROTOCOLO = "bondora-c11-transferencia-v1"
VARIANTES = {
    "C11R": "C11 con ponderación temporal",
    "C11P": "C11 con edad y actividad anual, sin país",
}
CONFIGURACIONES = [
    {"depth": 4, "semivida": 180},
    {"depth": 4, "semivida": 365},
    {"depth": 6, "semivida": 365},
]
METODOS = ("cruda", "intercepto", "sigmoide_reciente")


def cargar_desarrollo(ruta):
    """Conservar el universo de b. Etiquetar exclusivamente el conjunto de desarrollo."""
    return b.cargar_desarrollo(ruta)


def entradas(d, variante):
    if variante not in VARIANTES:
        raise ValueError("Variante desconocida.")
    x = b.variables_modelo(d, "C11")
    if variante == "C11P":
        diario = (d.groupby(["PartyId", "LoanDate"]).size().rename("n")
                  .reset_index().sort_values("LoanDate"))
        diario["previos"] = diario.groupby("PartyId")["n"].cumsum()
        consultas = d[["PartyId"]].assign(
            limite=d["LoanApplicationStartedDate"].dt.normalize() - pd.Timedelta(days=365),
            fila=d.index,
        ).sort_values("limite")
        antiguos = pd.merge_asof(
            consultas, diario, by="PartyId", left_on="limite", right_on="LoanDate",
            direction="backward", allow_exact_matches=False,
        ).set_index("fila")["previos"].reindex(d.index).fillna(0)
        x["Age"] = d["Age"].where(d["Age"].ge(18))
        x["previos_365d"] = x["previos_al_solicitar"] - antiguos
        x["proporcion_previos_90d"] = (
            x["previos_90d"] / x["previos_al_solicitar"].where(x["previos_al_solicitar"].gt(0))
        )
    assert "Country" not in x and "Gender" not in x
    return x


def pesos_temporales(fechas, referencia, semivida):
    """Peso determinado solo por las fechas de entrenamiento y un límite explícito."""
    if not fechas.lt(referencia).all() or semivida <= 0:
        raise ValueError("Fechas futuras o semivida inválida.")
    edad = (referencia - fechas).dt.total_seconds() / 86400
    # Reescalar por la media no cambia la proporción entre pesos.
    w = np.exp2(-edad / semivida)
    return w / w.mean()


def ajustar(x, y, d, idx, config, referencia):
    modelo = CatBoostClassifier(
        iterations=400, learning_rate=.04, l2_leaf_reg=20,
        depth=config["depth"], random_seed=b.SEMILLA, thread_count=b.HILOS,
        allow_writing_files=False, verbose=False,
        cat_features=list(x.select_dtypes(exclude="number").columns),
    )
    w = pesos_temporales(d.loc[idx, "LoanDate"], referencia, config["semivida"])
    return modelo.fit(x.loc[idx], y.loc[idx], sample_weight=w)


class Calibrador:
    """Logística acotada. La pendiente global positiva preserva el orden de los scores."""

    def __init__(self, metodo):
        if metodo not in METODOS[1:]:
            raise ValueError("Método de calibración desconocido.")
        self.metodo = metodo

    def _diseno(self, p):
        z = logit(np.clip(np.asarray(p), 1e-6, 1 - 1e-6))
        return np.column_stack([z, np.ones(len(z))])

    def fit(self, p, y, fechas, referencia):
        if not (fechas + b.ANIO).lt(referencia).all():
            raise ValueError("Las etiquetas de calibración no han madurado.")
        p, y = np.asarray(p), np.asarray(y)
        if not (np.isfinite(p) & (p >= 0) & (p <= 1)).all():
            raise ValueError("Probabilidades fuera de rango.")
        if set(np.unique(y)) != {0, 1} or len(p) != len(y):
            raise ValueError("La calibración requiere ambas clases y longitudes iguales.")
        a = self._diseno(p)
        w = pesos_temporales(fechas, referencia, 180).to_numpy(copy=True)
        y = np.asarray(y)
        w /= w.sum()
        inicial = np.zeros(a.shape[1])
        inicial[0] = 1.0
        limites = [(1.0, 1.0) if self.metodo == "intercepto" else (0.01, 10)]
        limites += [(None, None)] * (a.shape[1] - 1)

        def perdida(theta):
            v = a @ theta
            # Regularizar suavemente hacia pendiente 1 y diferencias de país 0.
            penalizacion = .001 * ((theta[0] - 1) ** 2 + (theta[2:] ** 2).sum())
            loss = np.sum(w * (np.logaddexp(0, v) - y * v)) + penalizacion
            grad = a.T @ (w * (expit(v) - y))
            grad[0] += .002 * (theta[0] - 1)
            grad[2:] += .002 * theta[2:]
            return loss, grad

        resultado = minimize(perdida, inicial, jac=True, bounds=limites, method="L-BFGS-B")
        if not resultado.success:
            raise RuntimeError(resultado.message)
        self.coef_ = resultado.x
        return self

    def predict(self, p):
        return expit(self._diseno(p) @ self.coef_)


@dataclass
class Resultado:
    metricas: pd.DataFrame
    busqueda: pd.DataFrame
    probabilidades: pd.DataFrame
    calibracion: pd.DataFrame
    modelo: object
    columnas: list[str]


def ejecutar(d, variante):
    if not (d["LoanDate"] + b.ANIO < b.INICIO_PRUEBA).all():
        raise ValueError("Solo se admite desarrollo.")
    x = entradas(d, variante)
    y = d[b.OBJETIVO]
    filas, busquedas, predicciones, auditorias = [], [], [], []
    for inicio in b.VENTANAS:
        print(f"{variante} · validación desde mayo de {inicio.year}", flush=True)
        t0 = perf_counter()
        internas = b.ventanas_internas(inicio)
        evaluaciones = []
        for j, config in enumerate(CONFIGURACIONES):
            aucs = []
            for fase in ("búsqueda 1", "búsqueda 2"):
                a, fin = internas[fase]
                tr, va = b.indices_temporales(d, a, fin)
                m = ajustar(x, y, d, tr, config, a)
                aucs.append(roc_auc_score(y.loc[va], m.predict_proba(x.loc[va])[:, 1]))
            evaluaciones.append(dict(config=j, corte=inicio.year, ROC_AUC_cv=np.mean(aucs),
                                     semestre_1=aucs[0], semestre_2=aucs[1], **config))
        cv = pd.DataFrame(evaluaciones)
        config = CONFIGURACIONES[int(cv["ROC_AUC_cv"].idxmax())]
        cv["elegida"] = cv["config"].eq(cv["ROC_AUC_cv"].idxmax())
        busquedas.append(cv)
        # Cuatro trimestres OOT. Se usan solo sus resultados conocidos antes de inicio.
        a, fin = internas["calibración"]
        partes = []
        for trimestre in range(4):
            desde = a + pd.DateOffset(months=3 * trimestre)
            hasta = desde + pd.DateOffset(months=3)
            tr, va = b.indices_temporales(d, desde, hasta)
            m = ajustar(x, y, d, tr, config, desde)
            partes.append(pd.Series(m.predict_proba(x.loc[va])[:, 1], index=va))
        p_cal = pd.concat(partes, verify_integrity=True)
        idx_cal = p_cal.index
        if not (d.loc[idx_cal, "LoanDate"] + b.ANIO).lt(inicio).all():
            raise ValueError("Calibración con etiquetas posteriores al inicio.")
        calibradores = {}
        for metodo in METODOS[1:]:
            cal = Calibrador(metodo).fit(
                p_cal, y.loc[idx_cal], d.loc[idx_cal, "LoanDate"], inicio,
            )
            calibradores[metodo] = cal
            auditorias.append(dict(corte=inicio.year, metodo=metodo,
                                   pendiente=cal.coef_[0], intercepto=cal.coef_[1],
                                   n_cal=len(idx_cal),
                                   ultimo_otorgamiento=d.loc[idx_cal, "LoanDate"].max()))
        tr, va = b.indices_temporales(d, inicio, inicio + b.ANIO)
        modelo = ajustar(x, y, d, tr, config, inicio)
        p = modelo.predict_proba(x.loc[va])[:, 1]
        scores = {"cruda": p, **{
            metodo: cal.predict(p)
            for metodo, cal in calibradores.items()
        }}
        predicciones.append(pd.DataFrame(dict(corte=inicio.year, **scores), index=va))
        for metodo, proba in scores.items():
            filas.append(dict(
                protocolo=PROTOCOLO, id=variante, metodo=metodo, corte=inicio.year,
                depth=config["depth"], semivida=config["semivida"], n_train=len(tr),
                n_val=len(va), tasa_val=y.loc[va].mean(), segundos=perf_counter()-t0,
                ROC_AUC_cv=cv["ROC_AUC_cv"].max(),
                **b._evaluar(y.loc[va].to_numpy(), proba, d.loc[va, "LoanId"]),
            ))
    return Resultado(pd.DataFrame(filas), pd.concat(busquedas, ignore_index=True),
                     pd.concat(predicciones, verify_integrity=True),
                     pd.DataFrame(auditorias), modelo, list(x))


def resumen(filas):
    return filas.groupby(["id", "metodo"]).agg(
        ROC_AUC=("ROC_AUC", "mean"), AP=("AP", "mean"),
        log_loss=("log_loss", "mean"), Brier=("Brier", "mean"),
        error_abs_pp=("sesgo_pp", lambda s: s.abs().mean()),
        detectados=("detectados", "sum"),
    ).sort_values(["ROC_AUC", "log_loss"], ascending=[False, True])


def tabla_calibracion(d, resultado):
    """Resúmenes agregados por deciles, sin identificadores ni predicciones individuales."""
    filas = []
    for corte, pred in resultado.probabilidades.groupby("corte"):
        for metodo in METODOS:
            grupos = pd.qcut(pred[metodo], q=10, duplicates="drop")
            tmp = pd.DataFrame({
                "grupo": grupos, "p": pred[metodo], "y": d.loc[pred.index, b.OBJETIVO],
            })
            tabla = tmp.groupby("grupo", observed=True).agg(
                n=("y", "size"), observada=("y", "mean"), predicha=("p", "mean")
            ).reset_index(drop=True)
            tabla["corte"] = corte
            tabla["metodo"] = metodo
            filas.append(tabla)
    return pd.concat(filas, ignore_index=True)
