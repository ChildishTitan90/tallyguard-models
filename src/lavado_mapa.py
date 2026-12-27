"""Prueba de lavado de dinero con IBM AML (HI-Small): transacción sola contra mapa de cuentas.

Todas las variables de historial y de mapa se calculan con transacciones anteriores al minuto
de la transacción evaluada. Las del mismo minuto no cuentan, porque no se conoce su orden.
Las etiquetas de lavado nunca se usan como variable.
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import sparse
from sklearn.metrics import average_precision_score, roc_auc_score

PROTOCOLO = "lavado-hi-small-v1"
SEMILLA = 42
ALERTAS_DIA = 100
COLUMNAS = ["fecha", "banco_origen", "cuenta_origen", "banco_destino", "cuenta_destino",
            "monto_recibido", "moneda_recibida", "monto_pagado", "moneda_pagada",
            "formato", "lavado"]
CATEGORICAS = ["moneda_recibida", "moneda_pagada", "formato"]

TRANSACCION = ["log_monto_usd", "log_monto_pagado", *CATEGORICAS, "hora", "mismo_banco",
               "misma_cuenta", "cambia_moneda", "monto_redondo"]
HISTORIAL = ["origen_envios", "origen_envios_24h", "origen_usd_24h", "origen_min_ultimo_envio",
             "origen_monto_vs_promedio", "destino_recibos", "destino_recibos_24h",
             "destino_usd_24h", "destino_min_ultimo_recibo"]
MAPA = ["origen_destinos_distintos", "origen_fuentes_distintas", "destino_destinos_distintos",
        "destino_fuentes_distintas", "origen_recibos_24h", "origen_recibido_usd_24h",
        "origen_min_desde_recibo", "origen_monto_vs_ultimo_recibo", "destino_envios_24h",
        "par_previas", "par_inverso_previas", "ciclos_de_tres", "intermediarios_comunes"]
CONJUNTOS = {
    "transaccion": TRANSACCION,
    "historial": TRANSACCION + HISTORIAL,
    "mapa": TRANSACCION + HISTORIAL + MAPA,
}
# Tres tamaños de modelo que se comparan en validación; ninguno se ajusta con la prueba.
CONFIGURACIONES = {
    "chico": {"num_leaves": 15, "learning_rate": 0.05, "n_estimators": 300, "min_child_samples": 100},
    "medio": {"num_leaves": 31, "learning_rate": 0.03, "n_estimators": 400, "min_child_samples": 300,
              "colsample_bytree": 0.7, "reg_lambda": 10},
    "lento": {"num_leaves": 15, "learning_rate": 0.02, "n_estimators": 500, "min_child_samples": 500,
              "colsample_bytree": 0.7, "reg_lambda": 10},
}
DIA = 24 * 60


def cargar(ruta):
    """Leer el CSV original, ordenar por fecha y numerar las cuentas (banco + cuenta)."""
    tipos = {c: "category" for c in ["moneda_recibida", "moneda_pagada", "formato"]}
    tipos.update({c: str for c in COLUMNAS[1:5]})
    datos = pd.read_csv(ruta, header=0, names=COLUMNAS, dtype=tipos)
    datos["fecha"] = pd.to_datetime(datos["fecha"], format="%Y/%m/%d %H:%M")
    return preparar(datos)


def preparar(datos):
    if datos.isna().any().any() or not datos["lavado"].isin([0, 1]).all():
        raise ValueError("Se esperan columnas completas y una etiqueta binaria.")
    datos = datos.sort_values("fecha", kind="stable").reset_index(drop=True)
    origen = datos["banco_origen"].astype(str) + "_" + datos["cuenta_origen"].astype(str)
    destino = datos["banco_destino"].astype(str) + "_" + datos["cuenta_destino"].astype(str)
    codigos, cuentas = pd.factorize(pd.concat([origen, destino], ignore_index=True))
    datos["origen"], datos["destino"] = codigos[:len(datos)], codigos[len(datos):]
    datos["minuto"] = ((datos["fecha"] - datos["fecha"].min().normalize())
                       // pd.Timedelta(minutes=1)).astype("int64")
    datos["dia"] = datos["minuto"] // DIA + 1
    datos.attrs["cuentas"] = len(cuentas)
    return datos


def dias_completos(datos, fraccion=0.10):
    """Días con volumen normal. La cola del simulador se detecta por volumen, sin ver etiquetas."""
    volumen = datos["dia"].value_counts().sort_index()
    return volumen.index[volumen.ge(volumen.median() * fraccion)].tolist()


def tipos_de_cambio(datos):
    """USD por unidad de cada moneda, con la mediana de las conversiones observadas."""
    cruces = datos.loc[datos["moneda_pagada"].astype(str).ne(datos["moneda_recibida"].astype(str))
                       & datos["monto_recibido"].gt(0) & datos["monto_pagado"].gt(0)]
    pagada, recibida = cruces["moneda_pagada"].astype(str), cruces["moneda_recibida"].astype(str)
    hacia = (cruces["monto_recibido"] / cruces["monto_pagado"])[recibida.eq("US Dollar")]
    desde = (cruces["monto_pagado"] / cruces["monto_recibido"])[pagada.eq("US Dollar")]
    tasas = pd.concat([hacia.groupby(pagada).median(), desde.groupby(recibida).median()])
    tasas = tasas.groupby(level=0).mean()
    tasas["US Dollar"] = 1.0
    return tasas


class _Pasado:
    """Eventos por clave y minuto. Responde cuántos hubo antes de t, sin incluir t."""

    def __init__(self, clave, minuto, valor=None, *, base):
        # La base debe superar cualquier minuto consultado; si no, se mezclarían dos claves.
        self.base = base
        orden = np.argsort(clave * self.base + minuto, kind="stable")
        self.codigo = (clave * self.base + minuto)[orden]
        self.acumulado = None
        if valor is not None:
            self.valor = valor[orden]
            self.acumulado = np.concatenate([[0.0], np.cumsum(self.valor)])

    def limites(self, clave, minuto, ventana=None):
        desde = 0 if ventana is None else np.maximum(minuto - ventana, 0)
        return (np.searchsorted(self.codigo, clave * self.base + desde, side="left"),
                np.searchsorted(self.codigo, clave * self.base + minuto, side="left"))

    def contar(self, clave, minuto, ventana=None):
        inicio, fin = self.limites(clave, minuto, ventana)
        return (fin - inicio).astype("float32")

    def sumar(self, clave, minuto, ventana=None):
        inicio, fin = self.limites(clave, minuto, ventana)
        return np.where(fin > inicio, self.acumulado[fin] - self.acumulado[inicio], 0.0)

    def ultimo(self, clave, minuto):
        """Minutos desde el evento anterior y su valor; NaN si no hay evento."""
        inicio, fin = self.limites(clave, minuto)
        hay, previo = fin > inicio, np.maximum(fin - 1, 0)
        hace = np.where(hay, clave * self.base + minuto - self.codigo[previo], np.nan)
        valor = None if self.acumulado is None else np.where(hay, self.valor[previo], np.nan)
        return hace, valor


def _triangulos(datos, n, grado_maximo):
    """Caminos de dos pasos entre las cuentas, con el mapa cerrado al terminar el día anterior.

    ciclos_de_tres: destino -> x -> origen, el dinero podría regresar a quien lo envía.
    intermediarios_comunes: origen -> x -> destino, el dinero ya llegó por otra ruta.
    Las cuentas con más de grado_maximo contactos se omiten: conectan a casi todos.
    """
    ciclos = np.zeros(len(datos), dtype="float32")
    comunes = np.zeros(len(datos), dtype="float32")
    o, d, dia = (datos[c].to_numpy() for c in ["origen", "destino", "dia"])
    for hoy in np.unique(dia)[1:]:
        antes = (dia < hoy) & (o != d)
        pares = np.unique(o[antes].astype("int64") * n + d[antes])
        filas, columnas = pares // n, pares % n
        normales = ((np.bincount(filas, minlength=n) <= grado_maximo)
                    & (np.bincount(columnas, minlength=n) <= grado_maximo))
        usar = normales[filas] & normales[columnas]
        salida = sparse.csr_matrix((np.ones(usar.sum(), dtype="float32"),
                                    (filas[usar], columnas[usar])), shape=(n, n))
        entrada = salida.T.tocsr()
        posiciones = np.flatnonzero((dia == hoy) & (o != d))
        for lote in np.array_split(posiciones, max(1, len(posiciones) // 200_000)):
            ciclos[lote] = np.asarray(salida[d[lote]].multiply(entrada[o[lote]]).sum(axis=1)).ravel()
            comunes[lote] = np.asarray(salida[o[lote]].multiply(entrada[d[lote]]).sum(axis=1)).ravel()
    return ciclos, comunes


def construir_variables(datos, tasas, grado_maximo=200):
    """Calcular los tres conjuntos de variables para datos ordenados por fecha."""
    if not datos["minuto"].is_monotonic_increasing:
        raise ValueError("Ordena las transacciones por fecha.")
    n = int(max(datos["origen"].max(), datos["destino"].max())) + 1
    o, d, t = (datos[c].to_numpy(dtype="int64") for c in ["origen", "destino", "minuto"])
    usd = (datos["monto_pagado"] * datos["moneda_pagada"].astype(str).map(tasas)).to_numpy(float)
    if np.isnan(usd).any():
        raise ValueError("Falta el tipo de cambio de alguna moneda.")
    X = pd.DataFrame(index=datos.index)

    X["log_monto_usd"] = np.log1p(usd)
    X["log_monto_pagado"] = np.log1p(datos["monto_pagado"])
    for columna in CATEGORICAS:
        X[columna] = datos[columna].astype("category")
    X["hora"] = t % DIA // 60
    X["mismo_banco"] = datos["banco_origen"].eq(datos["banco_destino"]).astype("int8")
    X["misma_cuenta"] = (o == d).astype("int8")
    X["cambia_moneda"] = datos["moneda_pagada"].astype(str).ne(
        datos["moneda_recibida"].astype(str)).astype("int8")
    X["monto_redondo"] = np.isclose(datos["monto_pagado"] % 1, 0).astype("int8")

    # Pasar dinero a la misma cuenta no conecta a nadie: queda fuera del historial y del mapa.
    entre = o != d
    base = int(t.max()) + 1
    envios = _Pasado(o[entre], t[entre], usd[entre], base=base)
    recibos = _Pasado(d[entre], t[entre], usd[entre], base=base)
    X["origen_envios"] = envios.contar(o, t)
    X["origen_envios_24h"] = envios.contar(o, t, DIA)
    X["origen_usd_24h"] = np.log1p(envios.sumar(o, t, DIA).clip(0))
    X["origen_min_ultimo_envio"] = envios.ultimo(o, t)[0]
    promedio = envios.sumar(o, t) / np.maximum(X["origen_envios"], 1)
    X["origen_monto_vs_promedio"] = np.where(
        X["origen_envios"].gt(0), X["log_monto_usd"] - np.log1p(promedio.clip(0)), np.nan)
    X["destino_recibos"] = recibos.contar(d, t)
    X["destino_recibos_24h"] = recibos.contar(d, t, DIA)
    X["destino_usd_24h"] = np.log1p(recibos.sumar(d, t, DIA).clip(0))
    X["destino_min_ultimo_recibo"] = recibos.ultimo(d, t)[0]

    par = o * n + d
    primera = pd.Series(par[entre]).drop_duplicates().index.to_numpy()
    po, pd_, pt = o[entre][primera], d[entre][primera], t[entre][primera]
    destinos, fuentes = _Pasado(po, pt, base=base), _Pasado(pd_, pt, base=base)
    X["origen_destinos_distintos"] = destinos.contar(o, t)
    X["origen_fuentes_distintas"] = fuentes.contar(o, t)
    X["destino_destinos_distintos"] = destinos.contar(d, t)
    X["destino_fuentes_distintas"] = fuentes.contar(d, t)
    X["origen_recibos_24h"] = recibos.contar(o, t, DIA)
    X["origen_recibido_usd_24h"] = np.log1p(recibos.sumar(o, t, DIA).clip(0))
    hace, monto = recibos.ultimo(o, t)
    X["origen_min_desde_recibo"] = hace
    X["origen_monto_vs_ultimo_recibo"] = X["log_monto_usd"] - np.log1p(monto)
    X["destino_envios_24h"] = envios.contar(d, t, DIA)
    # Numerar los pares evita que clave * minutos se salga de un entero de 64 bits.
    unicos = np.unique(par[entre])
    pares = _Pasado(np.searchsorted(unicos, par[entre]), t[entre], base=base)
    for nombre, clave in [("par_previas", par), ("par_inverso_previas", d * n + o)]:
        lugar = np.minimum(np.searchsorted(unicos, clave), len(unicos) - 1)
        X[nombre] = np.where(unicos[lugar] == clave, pares.contar(lugar, t), 0)
    X["ciclos_de_tres"], X["intermediarios_comunes"] = _triangulos(datos, n, grado_maximo)

    for columna in X.select_dtypes("float64").columns:
        X[columna] = X[columna].astype("float32")
    return X[CONJUNTOS["mapa"]]


def crear_modelo(configuracion, semilla=SEMILLA):
    return LGBMClassifier(**CONFIGURACIONES[configuracion], subsample=0.8, subsample_freq=1,
                          random_state=semilla, n_jobs=4, verbosity=-1)


def regla_simple(X):
    """Referencia sin modelo: ACH entre cuentas que nunca se habían enviado, por monto."""
    candidata = (X["formato"].eq("ACH") & X["par_previas"].eq(0) & X["misma_cuenta"].eq(0)
                 & X["mismo_banco"].eq(0))
    return np.where(candidata, 1 + X["log_monto_usd"], 0.0)


def alertas_por_dia(scores, dias, cupo=ALERTAS_DIA):
    """Marcar las transacciones de mayor score de cada día, hasta llenar el cupo."""
    lugar = pd.Series(np.asarray(scores)).groupby(np.asarray(dias)).rank(
        method="first", ascending=False)
    return lugar.le(cupo).to_numpy()


def medir(y, scores, dias, cupo=ALERTAS_DIA):
    y = np.asarray(y)
    alerta = alertas_por_dia(scores, dias, cupo)
    encontrados = int(y[alerta].sum())
    return {
        "AP": average_precision_score(y, scores),
        "ROC_AUC": roc_auc_score(y, scores),
        "alertas": int(alerta.sum()),
        "lavado_encontrado": encontrados,
        "lavado_total": int(y.sum()),
        "precision": encontrados / alerta.sum(),
        "recall": encontrados / y.sum(),
    }


def remuestrear_diferencia(y, nuevo, viejo, dias, cuentas, cupo=ALERTAS_DIA, repeticiones=300):
    """Diferencia nuevo - viejo remuestreando cuentas de origen completas, no filas sueltas.

    Las transacciones de una misma cuenta se parecen. Tratarlas como independientes daría un
    intervalo demasiado angosto. Las alertas quedan fijas; cambia el peso de cada cuenta.
    """
    y = np.asarray(y)
    _, grupo = np.unique(np.asarray(cuentas), return_inverse=True)
    rng = np.random.default_rng(SEMILLA)
    ventaja = y * (alertas_por_dia(nuevo, dias, cupo).astype(int)
                   - alertas_por_dia(viejo, dias, cupo).astype(int))
    filas = []
    for _ in range(repeticiones):
        peso = rng.poisson(1.0, grupo.max() + 1)[grupo]
        filas.append({
            "AP": average_precision_score(y, nuevo, sample_weight=peso)
                  - average_precision_score(y, viejo, sample_weight=peso),
            "lavado_encontrado": (peso * ventaja).sum(),
        })
    return pd.DataFrame(filas).quantile([0.025, 0.975])
