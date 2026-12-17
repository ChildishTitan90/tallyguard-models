"""Componentes compartidos por los ensambles de fraude E23 en adelante (TG-54)."""

from hashlib import sha256
from importlib.metadata import version
from os import cpu_count
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile
from zlib import error as ErrorCompresion

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CAPACIDAD_ALERTAS = 1654
PESOS = {"E22": 0.60, "E08": 0.25, "E04": 0.15}
TIPOS = ("Card-Not-Present", "Account-Takeover", "Synthetic-Identity", "Card-Present")
IDS = ["transaction_id", "customer_id", "card_id", "merchant_id"]
FUGA = ["is_fraud", "fraud_type", "fraud_amount_lost"]
BINARIAS = [
    "card_present", "international_transaction", "high_risk_country",
    "used_chip", "used_pin", "is_weekend"
]

# Subconjuntos fijados en los experimentos de referencia.
EN_LOG = [
    "transaction_amount", "amount_vs_avg_ratio", "amount_last_1h", "amount_last_24h",
    "account_age_days", "distance_from_home_km", "distance_from_last_tx_km"
]
DIRECTAS = [
    "transactions_last_1h", "transactions_last_24h", "transactions_last_7d",
    "num_declined_last_30d", "num_chargebacks_ever", "credit_score", "card_present",
    "international_transaction", "high_risk_country", "used_chip", "used_pin",
    "transaction_hour", "merchant_category", "transaction_channel", "browser"
]
COLUMNAS_E08 = [
    "transaction_amount", "merchant_category", "transaction_hour",
    "transaction_day_of_week", "card_present", "customer_age", "customer_gender",
    "customer_state", "account_age_days", "credit_limit", "credit_score", "num_cards_held",
    "transactions_last_1h", "transactions_last_24h", "transactions_last_7d",
    "amount_last_1h", "amount_last_24h", "days_since_last_transaction",
    "distance_from_home_km", "distance_from_last_tx_km", "international_transaction",
    "high_risk_country", "amount_vs_avg_ratio", "used_chip", "used_pin",
    "transaction_channel", "device_type", "browser", "is_weekend",
    "std_transaction_amount_30d", "num_declined_last_30d", "num_chargebacks_ever",
    "email_domain"
]
COLUMNAS_E04 = [
    "transaction_hour", "card_present", "customer_age", "account_age_days", "credit_score",
    "transactions_last_1h", "distance_from_last_tx_km", "international_transaction",
    "high_risk_country", "used_pin", "browser", "num_declined_last_30d",
    "num_chargebacks_ever"
]


def cargar_desarrollo(ruta):
    """Cargar solo las filas de enero a octubre y respetar el desempate por ID."""
    fechas = pd.read_csv(ruta, usecols=["transaction_datetime"])["transaction_datetime"]
    incluir = fechas.ge("2026-01-01") & fechas.lt("2026-11-01")
    # El encabezado ocupa la línea 0. Omitimos las demás filas antes de leer sus etiquetas.
    datos = pd.read_csv(
        ruta, skiprows=(np.flatnonzero(~incluir) + 1).tolist(),
        keep_default_na=False, na_values=[""]
    )
    fecha = pd.to_datetime(datos["transaction_datetime"], format="%Y-%m-%d %H:%M:%S")
    assert fecha.ge("2026-01-01").all() and fecha.lt("2026-11-01").all()
    assert datos["transaction_id"].notna().all() and datos["transaction_id"].is_unique
    assert datos["is_fraud"].isin([0, 1]).all()
    datos["transaction_datetime"] = fecha
    datos["transaction_day_of_week"] = fecha.dt.day_name()
    datos["is_weekend"] = fecha.dt.day_of_week.ge(5).astype(int)
    datos = datos.sort_values(["transaction_datetime", "transaction_id"]).reset_index(drop=True)
    es_train = datos["transaction_datetime"].lt("2026-09-01")
    return datos.loc[es_train].copy(), datos.loc[~es_train].copy()


def entradas(datos):
    """Separar identificadores, etiquetas y fecha antes de ajustar cualquier modelo."""
    X = datos.drop(columns=IDS + FUGA + ["transaction_datetime"])
    assert X.shape[1] == 35 and not set(FUGA).intersection(X)
    return X


def variables_compactas(transacciones):
    # Mismas 22 columnas y transformaciones que la variante compacta de E22.
    datos = transacciones[EN_LOG + DIRECTAS].copy()
    datos[EN_LOG] = np.log1p(datos[EN_LOG])
    categoricas = datos.select_dtypes(exclude="number").columns
    return datos.astype({c: "category" for c in categoricas})


def compacto(semillas=10, arboles=400):
    # La configuración por defecto reproduce E22. Cada semilla cambia el muestreo.
    estimadores = []
    for i in range(semillas):
        modelo = LGBMClassifier(
            objective="binary", n_estimators=arboles, num_leaves=3,
            learning_rate=0.03, min_child_samples=40, reg_lambda=10.0,
            random_state=42 + i, deterministic=True, force_col_wise=True,
            verbosity=-1, n_jobs=4, subsample=0.7, subsample_freq=1, colsample_bytree=0.4
        )
        estimadores.append((f"semilla_{i}", modelo))
    return Pipeline([
        ("variables", FunctionTransformer(variables_compactas, validate=False)),
        ("clasificador", VotingClassifier(estimadores, voting="soft"))
    ])


def preprocesador(X, columnas, escalar):
    # E04 estandariza las variables continuas y E08 conserva su escala original.
    seleccion = set(columnas)
    if not seleccion or not seleccion.issubset(X.columns):
        raise ValueError("Revisa las columnas del modelo base.")
    cat = [c for c in X.select_dtypes(exclude="number") if c in seleccion]
    num = [c for c in X.select_dtypes(include="number") if c in seleccion and c not in BINARIAS]
    binarias = [c for c in BINARIAS if c in seleccion]
    imputador = SimpleImputer(strategy="median", keep_empty_features=not escalar)
    numericas = Pipeline([
        ("imputacion", imputador), ("escalado", StandardScaler())
    ]) if escalar else imputador

    return ColumnTransformer([
        ("numericas", numericas, num),
        ("binarias", SimpleImputer(strategy="most_frequent", keep_empty_features=not escalar), binarias),
        ("categoricas", Pipeline([
            ("imputacion", SimpleImputer(
                strategy="constant", fill_value="Desconocido", keep_empty_features=not escalar
            )),
            ("codificacion", OneHotEncoder(
                handle_unknown="ignore", sparse_output=escalar, dtype=np.float64 if escalar else np.float32
            ))
        ]), cat)
    ], remainder="drop")


def crear_bases(X):
    """Recuperar E22, E08 y E04 sin repetir la selección de variables."""
    bosque = RandomForestClassifier(
        n_estimators=128, max_depth=10, min_samples_leaf=15, max_features="sqrt",
        max_samples=0.40, random_state=54, n_jobs=min(4, cpu_count() or 1)
    )
    logistica = LogisticRegression(C=0.1, class_weight=None, solver="lbfgs", max_iter=2000)
    return {
        "E22": compacto(),
        "E08": Pipeline([
            ("preprocesamiento", preprocesador(X, COLUMNAS_E08, escalar=False)),
            ("clasificador", bosque)
        ]),
        "E04": Pipeline([
            ("preprocesamiento", preprocesador(X, COLUMNAS_E04, escalar=True)),
            ("clasificador", logistica)
        ])
    }


def columnas_bases(bases):
    # E22 comparte 22 columnas entre semillas. E08 y E04 expanden categorías.
    return len(EN_LOG + DIRECTAS) + sum(
        len(bases[nombre].named_steps["preprocesamiento"].get_feature_names_out())
        for nombre in ("E08", "E04")
    )


def top_k(puntajes, k):
    """Resolver empates por el orden cronológico y de ID del DataFrame."""
    valores = np.asarray(puntajes)
    if not 0 < k <= len(valores) or not np.isfinite(valores).all():
        raise ValueError("Cupo inválido o puntuaciones no finitas.")
    orden = np.argsort(-valores, kind="stable")[:k]
    alertas = np.zeros(len(valores), dtype=bool)
    alertas[orden] = True
    return alertas


def evaluar_scores(etiquetas, scores, capacidad=CAPACIDAD_ALERTAS):
    alertas = top_k(scores, capacidad)
    corte = np.min(np.asarray(scores)[alertas])
    _, fp, fn, tp = (int(x) for x in confusion_matrix(etiquetas, alertas, labels=[0, 1]).ravel())
    assert tp + fp == capacidad and tp + fn == int(np.sum(etiquetas))
    return {
        "AP_valid": average_precision_score(etiquetas, scores),
        "ROC_AUC_valid": roc_auc_score(etiquetas, scores),
        "umbral": float(corte),
        "alertas": capacidad,
        "fraudes_detectados": tp,
        "falsas_alertas_valid": fp,
        "fraudes_sin_alerta_valid": fn,
        "precision_valid": tp / capacidad,
        "recall_valid": tp / (tp + fn),
        "F1_valid": 2 * tp / (2 * tp + fp + fn),
    }, alertas


def ajustar_bases(X, y, tipos=None):
    """Ajustar generalistas y, opcionalmente, cuatro objetivos auxiliares."""
    assert X.index.equals(y.index) and not set(FUGA).intersection(X)
    bases = crear_bases(X)
    for modelo in bases.values():
        modelo.fit(X, y)

    if tipos is not None:
        assert tipos.index.equals(y.index)
        assert tipos.isin(TIPOS).eq(y.astype(bool)).all()
        assert tipos.loc[y.eq(0)].eq("Legitimate").all()
        for tipo in TIPOS:
            # Cada especialista distingue su tipo de todas las demás operaciones.
            objetivo = tipos.eq(tipo).astype(int)
            if objetivo.nunique() != 2:
                raise ValueError(f"Falta historial para el especialista {tipo}.")
            bases[tipo] = compacto(semillas=3, arboles=200).fit(X, objetivo)
    return bases


def puntuar_bases(bases, X):
    return pd.DataFrame({
        nombre: modelo.predict_proba(X)[:, 1] for nombre, modelo in bases.items()
    }, index=X.index)


def generar_oof(X, y, meses, tipos=None):
    """Predecir cada fila desde febrero con modelos ajustados hasta el mes previo."""
    assert X.index.equals(meses.index) and meses.is_monotonic_increasing
    bloques, historial = [], []
    for mes in sorted(meses.unique())[1:]:
        previos, actuales = meses.lt(mes), meses.eq(mes)
        assert meses.loc[previos].max() < mes
        modelos = ajustar_bases(
            X.loc[previos], y.loc[previos], None if tipos is None else tipos.loc[previos]
        )
        bloques.append(puntuar_bases(modelos, X.loc[actuales]))
        historial.append({
            "mes": str(mes), "entrenado_hasta": str(meses.loc[previos].max()),
            "filas_entrenamiento": int(previos.sum()), "filas_predichas": int(actuales.sum())
        })
    oof = pd.concat(bloques)
    assert oof.index.is_unique and oof.index.equals(X.index[meses.gt(meses.min())])
    assert np.isfinite(oof).all().all()
    return oof, pd.DataFrame(historial)


def oof_especialistas(train, ruta, *, recalcular=False):
    """Reutilizar solo las siete predicciones de E25, sin guardar filas ni etiquetas."""
    meses = train["transaction_datetime"].dt.to_period("M")
    calendario = pd.period_range("2026-01", "2026-08", freq="M")
    if (not meses.is_monotonic_increasing or not train.index.is_unique
            or not meses.drop_duplicates().reset_index(drop=True).equals(pd.Series(calendario))):
        raise ValueError("El caché exige enero a agosto de 2026 en orden cronológico.")

    # Una versión, fila, etiqueta, orden, columna o definición de las bases distinta invalida la copia.
    esquema = [(c, str(t)) for c, t in train.dtypes.items()]
    versiones = [version(p) for p in ("pandas", "numpy", "scikit-learn", "lightgbm")]
    firma = sha256(repr(("TG54-fraude-2026-v1", esquema, versiones)).encode())
    firma.update(Path(__file__).read_text(encoding="utf-8").encode())
    firma.update(pd.util.hash_pandas_object(train, index=True).to_numpy().tobytes())
    clave = firma.hexdigest()
    columnas = [*PESOS, *TIPOS]
    indice = train.index[meses.gt(calendario[0])]
    ruta = Path(ruta)

    if ruta.is_file() and not recalcular:
        try:
            with np.load(ruta, allow_pickle=False) as datos:
                if (datos["clave"].item() == clave and datos["columnas"].tolist() == columnas
                        and np.array_equal(datos["indice"], indice)):
                    valores = datos["valores"]
                    if (valores.shape == (len(indice), len(columnas))
                            and valores.dtype == np.float64 and np.isfinite(valores).all()
                            and ((0 <= valores) & (valores <= 1)).all()):
                        return pd.DataFrame(valores, index=indice, columns=columnas), True
        except (OSError, BadZipFile, ErrorCompresion, EOFError, ValueError, KeyError, TypeError):
            # Una copia incompleta o dañada se vuelve a generar desde el historial.
            pass

    oof, _ = generar_oof(entradas(train), train["is_fraud"], meses, train["fraud_type"])
    if (not oof.index.equals(indice) or oof.columns.tolist() != columnas
            or not ((oof >= 0) & (oof <= 1)).all().all()):
        raise ValueError("Las predicciones OOF están desalineadas.")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    # Escribimos en el mismo directorio para que un segundo notebook solo vea copias completas.
    with NamedTemporaryFile(dir=ruta.parent, suffix=".npz", delete=False) as temporal:
        temporal_path = Path(temporal.name)
    try:
        np.savez_compressed(
            temporal_path, clave=clave, columnas=columnas,
            indice=indice.to_numpy(), valores=oof.to_numpy(dtype=float)
        )
        temporal_path.replace(ruta)
    finally:
        temporal_path.unlink(missing_ok=True)
    return oof, False


def log_odds(probabilidades):
    # Evitar infinitos en las probabilidades exactamente iguales a cero o uno.
    p = probabilidades.clip(1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def variables_desacuerdo(scores):
    """Conservar los siete log-odds de E25 y añadir tres resúmenes en escala original."""
    generales = scores[list(PESOS)]
    salida = log_odds(scores)
    salida["maximo_generalistas"] = generales.max(axis=1)
    salida["desviacion_generalistas"] = generales.std(axis=1, ddof=0)
    # La diferencia puede ser negativa. El recorte del logit le quitaría ese signo.
    salida["especialista_menos_E22"] = scores[list(TIPOS)].max(axis=1) - scores["E22"]
    return salida


def ajustar_meta(scores, y, *, C=0.1, l1_ratio=None, desacuerdo=False):
    """Aprender exclusivamente con las filas históricas de cada ajuste."""
    assert scores.index.equals(y.index) and y.nunique() == 2
    if l1_ratio is None:
        logistica = LogisticRegression(C=C, max_iter=2000)
    else:
        logistica = LogisticRegression(
            C=C, l1_ratio=l1_ratio, solver="saga", random_state=42, max_iter=2000
        )
    transformar = variables_desacuerdo if desacuerdo else log_odds
    return Pipeline([
        ("desacuerdo" if desacuerdo else "log_odds", FunctionTransformer(transformar, validate=False)),
        ("escalado", StandardScaler()),
        ("logistica", logistica)
    ]).fit(scores, y)


def candidatos(scores, fraccion):
    """Aplicar el filtro E04 a un lote ordenado por fecha e ID."""
    if not 0 < fraccion <= 1:
        raise ValueError("La fracción debe estar entre 0 y 1.")
    return top_k(scores, int(np.ceil(fraccion * len(scores))))


def filtrar_historial(oof, meses, fraccion):
    # Cada lote de desarrollo se filtra por separado, sin mezclar meses futuros.
    if fraccion is None:
        return oof
    return pd.concat([
        bloque.loc[candidatos(bloque["E04"], fraccion)]
        for _, bloque in oof.groupby(meses.loc[oof.index], sort=True)
    ])


def ordenar_cascada(p_filtro, pasan, p_verificador):
    # Dos bandas de ranking. El valor combinado no es una probabilidad.
    salida = np.asarray(p_filtro, dtype=float).copy()
    salida[pasan] = 1.0 + np.asarray(p_verificador)
    return salida


def validar_meta(oof, y, meses, fraccion=None, *, config=None, tasa_alertas=None):
    """Mayo–agosto. Ningún mes entrena la logística que se usa para evaluarlo."""
    periodos = meses.loc[oof.index]
    historial = filtrar_historial(oof, periodos, fraccion)
    filas = []
    for mes in pd.period_range("2026-05", "2026-08", freq="M"):
        entrenamiento = historial.loc[periodos.loc[historial.index].lt(mes)]
        bloque = oof.loc[periodos.eq(mes)]
        assert periodos.loc[entrenamiento.index].max() < mes
        meta = ajustar_meta(entrenamiento, y.loc[entrenamiento.index], **(config or {}))
        if fraccion is None:
            scores = meta.predict_proba(bloque)[:, 1]
        else:
            pasan = candidatos(bloque["E04"], fraccion)
            scores = ordenar_cascada(
                bloque["E04"], pasan, meta.predict_proba(bloque.loc[pasan])[:, 1]
            )
        verdad = y.loc[bloque.index]
        filas.append({
            "mes_evaluado": str(mes), "meta_hasta": str(periodos.loc[entrenamiento.index].max()),
            "filas_meta": len(entrenamiento), "AP": average_precision_score(verdad, scores),
            "ROC_AUC": roc_auc_score(verdad, scores),
            "AP_E22": average_precision_score(verdad, bloque["E22"]),
            "AP_E23": average_precision_score(verdad, voto_fijo(bloque))
        })
        if tasa_alertas is not None:
            # Mismo porcentaje de revisión en cada fold mensual. Fecha e ID resuelven empates.
            k = max(1, round(tasa_alertas * len(verdad)))
            seleccion = top_k(scores, k)
            filas[-1].update(
                alertas=k, fraudes=int(verdad.sum()), fraudes_detectados=int(verdad.iloc[seleccion].sum())
            )
    return pd.DataFrame(filas)


def voto_fijo(scores):
    return sum(peso * scores[nombre].to_numpy() for nombre, peso in PESOS.items())


class StackingTemporal:
    """Inferencia con las bases reajustadas y una logística aprendida sobre OOF."""

    def __init__(self, bases, meta):
        self.bases = bases
        self.meta = meta

    def predict_proba(self, X):
        return self.meta.predict_proba(puntuar_bases(self.bases, X))


class CascadaTemporal:
    """Ranking por lotes. La segunda etapa recibe únicamente las filas preseleccionadas."""

    def __init__(self, bases, meta, fraccion):
        self.bases = bases
        self.meta = meta
        self.fraccion = fraccion

    def decision_function(self, X):
        p_filtro = self.bases["E04"].predict_proba(X)[:, 1]
        pasan = candidatos(p_filtro, self.fraccion)
        resto = {k: v for k, v in self.bases.items() if k != "E04"}
        scores = puntuar_bases(resto, X.loc[pasan])
        scores["E04"] = p_filtro[pasan]
        p_verificador = self.meta.predict_proba(scores[list(self.bases)])[:, 1]
        return ordenar_cascada(p_filtro, pasan, p_verificador)

