"""Experimentos C01–C11 sobre los créditos de Bondora con seguimiento de 12 meses."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from .experimentos_credito import SEMILLA, TASA_REVISION, metricas

PROTOCOLO = "bondora-pd12-temporal-v1"
OBJETIVO = "default_12m"
CORTE = pd.Timestamp("2024-05-24")
INICIO_PRUEBA = pd.Timestamp("2022-05-25")
ANIO = pd.DateOffset(years=1)
VENTANAS = tuple(pd.Timestamp(a, 5, 25) for a in (2018, 2019, 2020))
BASE = ["AppliedAmount", "IncomeTotal", "ExistingLiabilities", "LiabilitiesTotal"]
DERIVADAS = ["dti_estimado", "lti_solicitado"]
CONTROL = [
    "LoanId", "PartyId", "LoanDate", "LoanApplicationStartedDate",
    "DefaultDate", "ReportAsOfEOD", "Country", "Age", "Gender",
]
HILOS = 4

NOMBRES = {
    "C01": "Logística base",
    "C02": "Logística con eliminación recursiva",
    "C03": "Árbol de decisión",
    "C04": "Random Forest",
    "C05": "LightGBM",
    "C06": "CatBoost",
    "C07": "Logística con DTI y LTI",
    "C08": "Voto de logística, bosque y LightGBM",
    "C09": "CatBoost con DTI y LTI",
    "C10": "CatBoost con indicadores e historial",
    "C11": "CatBoost con historial reciente",
}
REJILLAS = {
    "C01": [{"C": 0.1}, {"C": 1.0}],
    "C02": [{"n_features_to_select": 2}, {"n_features_to_select": 3}],
    "C03": [{"max_depth": 3}, {"max_depth": 6}],
    "C04": [{"max_depth": 8, "min_samples_leaf": 40},
            {"max_depth": 14, "min_samples_leaf": 25}],
    "C05": [{"num_leaves": 15}, {"num_leaves": 31}],
    "C06": [{"depth": 4}, {"depth": 6}],
    "C07": [{"C": 0.1}, {"C": 1.0}],
    "C08": [{}],
    "C09": [{"depth": 4}, {"depth": 6}],
    "C10": [{"depth": 4}, {"depth": 6}],
    "C11": [{"depth": 4}, {"depth": 6}],
}


def cargar_desarrollo(ruta_csv):
    """Contar todas las particiones, interpretar el evento solo en desarrollo."""
    datos = pd.read_csv(
        ruta_csv, usecols=BASE + CONTROL, dtype={"LoanId": "string", "PartyId": "string"},
        keep_default_na=False, na_values=[""], low_memory=False,
    )
    if datos[["LoanId", "PartyId"]].isna().any().any() or not datos["LoanId"].is_unique:
        raise ValueError("Faltan identificadores o se repiten préstamos.")
    fecha = pd.to_datetime(datos["LoanDate"], format="%Y-%m-%d")
    corte = pd.to_datetime(datos["ReportAsOfEOD"], format="%Y-%m-%d")
    if not (corte.eq(CORTE) & fecha.le(corte)).all():
        raise ValueError("Revisar las fechas o la edición del archivo de Bondora.")
    fin = fecha + ANIO
    maduro = fin.le(corte)
    dev = maduro & fin.lt(INICIO_PRUEBA)
    prueba = maduro & fecha.ge(INICIO_PRUEBA)
    grupos = {
        "Desarrollo": dev,
        "Espera temporal": maduro & ~(dev | prueba),
        "Prueba final": prueba,
        "Sin seguimiento completo": ~maduro,
    }
    resumen = pd.DataFrame([
        {"particion": nombre, "prestamos": int(mask.sum()),
         "desde": fecha[mask].min(), "hasta": fecha[mask].max()}
        for nombre, mask in grupos.items()
    ]).set_index("particion")

    d = datos.loc[dev].copy()
    d["LoanDate"] = fecha.loc[dev]
    d["LoanApplicationStartedDate"] = pd.to_datetime(d["LoanApplicationStartedDate"], format="mixed")
    solicitud = d["LoanApplicationStartedDate"].dt.normalize()
    evento = pd.to_datetime(d.pop("DefaultDate"), format="%Y-%m-%d")
    if not solicitud.le(d["LoanDate"]).all():
        raise ValueError("Inicio de solicitud ausente o posterior al otorgamiento.")
    if not (evento.isna() | evento.between(d["LoanDate"], CORTE)).all():
        raise ValueError("Impago fuera del periodo observable.")
    d[OBJETIVO] = evento.between(d["LoanDate"], fin.loc[dev]).astype("int8")
    d = d.drop(columns="ReportAsOfEOD").sort_values(["LoanDate", "LoanId"], ignore_index=True)
    return d, resumen


def entradas_solicitud(datos):
    """Reglas deterministas del EDA, paso 43. La imputación se aprende en cada ajuste."""
    x = datos[BASE].copy()
    x["IncomeTotal"] = x["IncomeTotal"].where(x["IncomeTotal"].gt(0))
    dudosa = x["ExistingLiabilities"].gt(0) & x["LiabilitiesTotal"].eq(0)
    x["LiabilitiesTotal"] = x["LiabilitiesTotal"].mask(dudosa)
    x["dti_estimado"] = 100 * x["LiabilitiesTotal"] / x["IncomeTotal"]
    x["lti_solicitado"] = x["AppliedAmount"] / (12 * x["IncomeTotal"])
    if np.isinf(x.to_numpy(dtype=float)).any():
        raise ValueError("Se encontraron infinitos entre las entradas.")
    return x


def indices_temporales(datos, desde, hasta):
    """Validación en [desde, hasta). El aniversario de cada ajuste debe preceder a desde."""
    fecha = datos["LoanDate"]
    maduro = (fecha + ANIO).lt(desde)
    validar = fecha.ge(desde) & fecha.lt(hasta) & datos["LoanApplicationStartedDate"].ge(desde)
    return datos.index[maduro], datos.index[validar]


def ventanas_internas(inicio):
    """Dos semestres de búsqueda y un año independiente para calibración."""
    primera = inicio - pd.DateOffset(years=4)
    segunda = primera + pd.DateOffset(months=6)
    return {
        "búsqueda 1": (primera, segunda),
        "búsqueda 2": (segunda, primera + ANIO),
        "calibración": (inicio - pd.DateOffset(years=2), inicio - ANIO),
    }


def calendario(d):
    filas = []
    for inicio in VENTANAS:
        ventanas = {**ventanas_internas(inicio), "validación": (inicio, inicio + ANIO)}
        for fase, (desde, hasta) in ventanas.items():
            tr, va = indices_temporales(d, desde, hasta)
            filas.append({
                "corte": inicio.year, "fase": fase,
                "último_ajuste": d.loc[tr, "LoanDate"].max().date(),
                "desde": desde.date(), "hasta": (hasta - pd.Timedelta(days=1)).date(),
                "n_train": len(tr), "n_val": len(va),
                "tasa_train": d.loc[tr, OBJETIVO].mean(), "tasa_val": d.loc[va, OBJETIVO].mean(),
            })
    return pd.DataFrame(filas)


def crear_modelo(codigo, config):
    """Conservar los estimadores y rejillas originales salvo el tamaño de RFE."""
    def logistica(**params):
        return LogisticRegression(random_state=SEMILLA, max_iter=600, **params)

    if codigo in ("C01", "C07"):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), logistica(**config))
    if codigo == "C02":
        return make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            RFE(logistica(), step=1, **config), logistica(),
        )
    if codigo == "C03":
        clasificador = DecisionTreeClassifier(min_samples_leaf=100, random_state=SEMILLA, **config)
    elif codigo == "C04":
        clasificador = RandomForestClassifier(
            n_estimators=180, n_jobs=HILOS, random_state=SEMILLA, **config,
        )
    elif codigo == "C05":
        return LGBMClassifier(
            n_estimators=300, learning_rate=0.05, min_child_samples=100, reg_lambda=5,
            random_state=SEMILLA, n_jobs=HILOS, verbosity=-1, deterministic=True,
            force_col_wise=True, **config,
        )
    elif codigo in ("C06", "C09", "C10", "C11"):
        return CatBoostClassifier(
            iterations=300, learning_rate=0.05, l2_leaf_reg=10, random_seed=SEMILLA,
            thread_count=HILOS, verbose=False, allow_writing_files=False, **config,
        )
    elif codigo == "C08":
        # Las tres configuraciones y los pesos se fijan antes de mirar la validación.
        bases = [(id_, crear_modelo(id_, REJILLAS[id_][i]))
                 for id_, i in (("C01", 1), ("C04", 0), ("C05", 0))]
        return VotingClassifier(bases, voting="soft", n_jobs=1)
    else:
        raise ValueError(f"Experimento desconocido {codigo}")
    return make_pipeline(SimpleImputer(strategy="median"), clasificador)


def marcar_revision(probabilidades, ids):
    """Marcar un cupo por ventana con desempate por identificador estable."""
    n = max(1, round(TASA_REVISION * len(ids)))
    orden = np.lexsort((np.asarray(ids, dtype=str), -np.asarray(probabilidades)))
    alerta = np.zeros(len(ids), dtype=bool)
    alerta[orden[:n]] = True
    return alerta


def _logits(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def _evaluar(y, p, ids):
    if not (np.isfinite(p) & (p >= 0) & (p <= 1)).all():
        raise ValueError("Probabilidades inválidas.")
    marca = marcar_revision(p, ids)
    vp = int(y[marca].sum())
    total = int(y.sum())
    cupo = int(marca.sum())
    return {
        **metricas(y, p), "pd_media": p.mean(), "sesgo_pp": 100 * (p.mean() - y.mean()),
        "cupo_revision": cupo, "score_corte": p[marca].min(),
        "detectados": vp, "falsas_alertas": cupo - vp, "sin_alerta": total - vp,
        "precision": vp / cupo, "recall": vp / total, "F1": 2 * vp / (cupo + total),
    }

def actividad_previa(d):
    """Historial de otorgamientos, siempre antes del día de la solicitud."""
    diario = (d.groupby(["PartyId", "LoanDate"]).size().rename("n")
              .reset_index().sort_values("LoanDate"))
    diario["previos"] = diario.groupby("PartyId")["n"].cumsum()
    consultas = d[["PartyId"]].assign(
        dia=d["LoanApplicationStartedDate"].dt.normalize(), fila=d.index
    ).sort_values("dia")

    def hasta(dias):
        limite = consultas.assign(limite=consultas["dia"] - pd.Timedelta(days=dias))
        return pd.merge_asof(
            limite, diario, by="PartyId", left_on="limite", right_on="LoanDate",
            direction="backward", allow_exact_matches=False,
        ).set_index("fila").reindex(d.index)

    historial = hasta(0)
    previos = historial["previos"].fillna(0).astype(int)
    # Incluir el día -90 y excluir el propio día. Sin historial, la recencia queda ausente.
    return pd.DataFrame({
        "previos_al_solicitar": previos,
        "previos_90d": previos - hasta(90)["previos"].fillna(0).astype(int),
        "dias_desde_ultimo": (historial["dia"] - historial["LoanDate"]).dt.days,
    })


def historial_previo(d):
    return actividad_previa(d)["previos_al_solicitar"]


def variables_modelo(d, codigo):
    x = entradas_solicitud(d)
    if codigo == "C07":
        # Se conserva la transformación logarítmica de los cocientes de C07.
        x[DERIVADAS] = np.log1p(x[DERIVADAS])
        return x.rename(columns={c: f"log1p_{c}" for c in DERIVADAS})
    if codigo == "C10":
        return x.join(historial_previo(d))
    if codigo == "C11":
        return x.join(actividad_previa(d))
    if codigo == "C09":
        return x
    return x[BASE]


def _seleccionar(codigo, x, y, indices):
    """Elegir por log loss medio de los dos semestres previos a calibración."""
    filas = []
    for config in REJILLAS[codigo]:
        perdidas = []
        for fase in ("búsqueda 1", "búsqueda 2"):
            tr, va = indices[fase]
            m = crear_modelo(codigo, config).fit(x.loc[tr], y.loc[tr])
            p = m.predict_proba(x.loc[va])[:, 1]
            perdidas.append(log_loss(y.loc[va], p, labels=[0, 1]))
        filas.append({
            "parametros": str(config), "semestre_1": perdidas[0],
            "semestre_2": perdidas[1], "log_loss_cv": np.mean(perdidas),
        })
    tabla = pd.DataFrame(filas)
    i = tabla["log_loss_cv"].idxmin()
    tabla["elegida"] = tabla.index == i
    return REJILLAS[codigo][i], tabla


@dataclass
class Resultado:
    metricas: pd.DataFrame
    busqueda: pd.DataFrame
    probabilidades: pd.DataFrame
    ultimo_modelo: object
    columnas: list[str]


def ejecutar(d, codigo):
    """Comparar probabilidades crudas y calibradas, sin elegir por ventana externa."""
    if not d.index.is_unique or not (d["LoanDate"] + ANIO < INICIO_PRUEBA).all():
        raise ValueError("Se requiere desarrollo con índice único y etiquetas maduras.")
    x, y = variables_modelo(d, codigo), d[OBJETIVO]
    filas, busqueda, predicciones = [], [], []
    for inicio in VENTANAS:
        internos = {fase: indices_temporales(d, a, b)
                    for fase, (a, b) in ventanas_internas(inicio).items()}
        tr, va = indices_temporales(d, inicio, inicio + ANIO)
        tr_cal, va_cal = internos["calibración"]
        if not va_cal.isin(tr).all() or not tr_cal.isin(tr).all():
            raise ValueError("Calibración fuera de entrenamiento.")
        if any(y.loc[idx].nunique() != 2 for idx in (tr, va, tr_cal, va_cal)):
            raise ValueError("Las ventanas requieren ambas clases.")
        t0 = perf_counter()
        with threadpool_limits(limits=1, user_api="blas"):
            config, cv = _seleccionar(codigo, x, y, internos)
            busqueda.append(cv.assign(corte=inicio.year))
            t1 = perf_counter()
            # El primer modelo produce predicciones para una cohorte posterior de calibración.
            previo = crear_modelo(codigo, config).fit(x.loc[tr_cal], y.loc[tr_cal])
            p_cal = previo.predict_proba(x.loc[va_cal])[:, 1]
            sigmoide = LogisticRegression(random_state=SEMILLA).fit(_logits(p_cal), y.loc[va_cal])
            # La calibración queda fija al reajustar con todo el historial maduro.
            modelo = crear_modelo(codigo, config).fit(x.loc[tr], y.loc[tr])
            cruda = modelo.predict_proba(x.loc[va])[:, 1]
            calibrada = sigmoide.predict_proba(_logits(cruda))[:, 1]
            t2 = perf_counter()
        columnas = x.columns
        if codigo == "C02":
            columnas = columnas[modelo.named_steps["rfe"].get_support()]
        predicciones.append(pd.DataFrame({
            "corte": inicio.year, "cruda": cruda, "sigmoide": calibrada,
        }, index=va))
        for metodo, p in (("cruda", cruda), ("sigmoide", calibrada)):
            filas.append({
                "protocolo": PROTOCOLO, "id": codigo, "modelo": NOMBRES[codigo],
                "corte": inicio.year, "metodo": metodo, "parametros": str(config),
                "variables": ", ".join(columnas), "n_train": len(tr), "n_val": len(va),
                "impagos": int(y.loc[va].sum()), "tasa_train": y.loc[tr].mean(),
                "tasa_val": y.loc[va].mean(), "tasa_revision": TASA_REVISION,
                "log_loss_cv": cv["log_loss_cv"].min(),
                "pendiente_sigmoide": sigmoide.coef_[0, 0],
                "busqueda_s": t1 - t0, "ajuste_s": t2 - t1,
                **_evaluar(y.loc[va].to_numpy(), p, d.loc[va, "LoanId"]),
            })
    return Resultado(pd.DataFrame(filas), pd.concat(busqueda, ignore_index=True),
                     pd.concat(predicciones, verify_integrity=True), modelo, list(x))


def referencia(d):
    """Referencia constante por ventana, sin ordenar artificialmente los empates."""
    filas = []
    for inicio in VENTANAS:
        tr, va = indices_temporales(d, inicio, inicio + ANIO)
        y = d.loc[va, OBJETIVO]
        tasa = d.loc[tr, OBJETIVO].mean()
        filas.append({
            "corte": inicio.year, "n_val": len(y), "pd_media": tasa, "tasa_val": y.mean(),
            "sesgo_pp": 100 * (tasa - y.mean()), **metricas(y, np.full(len(y), tasa)),
        })
    return pd.DataFrame(filas)


def por_segmento(d, resultado):
    """Auditar grupos de validación sin utilizar esas categorías para ajustar."""
    p = resultado.probabilidades
    datos = d.loc[p.index]
    edad = datos["Age"].where(datos["Age"].ge(18))
    grupos = {
        "País": datos["Country"],
        "Recurrencia": historial_previo(d).loc[p.index].gt(0).map({True: "Con previos", False: "Sin previos"}),
        "Edad": pd.cut(edad, [18, 25, 35, 45, 55, 65, np.inf], right=False,
                       labels=["18–24", "25–34", "35–44", "45–54", "55–64", "65+"]),
        "Género (código)": datos["Gender"],
    }
    filas = []
    for campo, grupo in grupos.items():
        categorias = grupo.astype("string").fillna("Sin dato")
        for (corte, valor), sub in p.groupby(["corte", categorias]):
            y = datos.loc[sub.index, OBJETIVO]
            for metodo in ("cruda", "sigmoide"):
                proba = sub[metodo]
                # Dejar sin métricas de ordenación los grupos con una sola clase.
                m = metricas(y, proba) if y.nunique() == 2 else {
                    "AP": np.nan, "ROC_AUC": np.nan, "Brier": ((y - proba) ** 2).mean(),
                    "log_loss": log_loss(y, proba, labels=[0, 1]),
                }
                filas.append({
                    "corte": corte, "campo": campo, "grupo": valor, "metodo": metodo,
                    "n": len(y), "tasa_val": y.mean(), "pd_media": proba.mean(),
                    "sesgo_pp": 100 * (proba.mean() - y.mean()), **m,
                })
    return pd.DataFrame(filas)


def resumen(tabla):
    """Igual peso para cada año. El método es fijo a través de las tres ventanas."""
    return (tabla.groupby(["id", "metodo"])
            .agg(log_loss=("log_loss", "mean"), Brier=("Brier", "mean"),
                 ROC_AUC=("ROC_AUC", "mean"), AP=("AP", "mean"),
                 peor_log_loss=("log_loss", "max"),
                 error_medio_pp=("sesgo_pp", lambda s: s.abs().mean()),
                 detectados=("detectados", "sum"), cupo=("cupo_revision", "sum"),
                 recall=("recall", "mean"), precision=("precision", "mean"))
            .sort_values(["log_loss", "Brier"], kind="stable"))


def verificar_resultados(tabla, d, codigos):
    """Rechazar mezclas de protocolos, ventanas incompletas o evaluaciones duplicadas."""
    claves = ["id", "corte", "metodo"]
    esperadas = pd.MultiIndex.from_product(
        [codigos, [v.year for v in VENTANAS], ["cruda", "sigmoide"]], names=claves
    )
    recibidas = tabla.set_index(claves).index
    if not recibidas.is_unique or not esperadas.sort_values().equals(recibidas.sort_values()):
        raise ValueError("Se requiere una fila por experimento, corte y método.")
    if not tabla["protocolo"].eq(PROTOCOLO).all() or not tabla["tasa_revision"].eq(TASA_REVISION).all():
        raise ValueError("Protocolo o cupo incompatible.")
    if not np.isfinite(tabla[["AP", "ROC_AUC", "Brier", "log_loss"]]).all().all():
        raise ValueError("Hay métricas incompletas.")
    for inicio in VENTANAS:
        tr, va = indices_temporales(d, inicio, inicio + ANIO)
        bloque = tabla.loc[tabla["corte"].eq(inicio.year)]
        if not (
            bloque["n_train"].eq(len(tr)) & bloque["n_val"].eq(len(va))
            & bloque["impagos"].eq(d.loc[va, OBJETIVO].sum())
            & bloque["cupo_revision"].eq(max(1, round(TASA_REVISION * len(va))))
        ).all():
            raise ValueError(f"El corte {inicio.year} no corresponde al desarrollo actual.")
