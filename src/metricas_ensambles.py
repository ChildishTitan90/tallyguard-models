"""Comparaciones al mismo cupo de revisión para los ensambles de TG-54."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def recall_por_tipo(tipos, alertas, categorias):
    """Desglosar la selección global sin reasignar alertas dentro de cada tipo."""
    tipos = np.asarray(tipos)
    filas = {}
    for tipo in categorias:
        mascara = tipos == tipo
        total = int(mascara.sum())
        capturas = int(np.sum(mascara & np.asarray(alertas, dtype=bool)))
        filas[tipo] = {"fraudes": total, "detectados": capturas,
                       "recall": capturas / total if total else np.nan}
    return pd.DataFrame.from_dict(filas, orient="index")


def bootstrap_pareado(y, scores, cupo, *, referencia="E25", replicas=2000, semilla=42):
    """Intervalos percentiles de cambios en AP y detecciones con los modelos ya ajustados."""
    y = np.asarray(y)
    if not 0 < cupo <= len(y) or referencia not in scores:
        raise ValueError("Revisa el cupo y la referencia.")
    # El orden por score de cada modelo es fijo. Los empates conservan el orden de las filas.
    ordenes = {}
    for nombre, valores in scores.items():
        valores = np.asarray(valores)
        if valores.shape != y.shape or not np.isfinite(valores).all():
            raise ValueError(f"Revisar puntuaciones de {nombre}.")
        orden = np.argsort(-valores, kind="stable")
        ordenes[nombre] = (valores[orden], orden)
    rng = np.random.default_rng(semilla)
    estimaciones = np.empty((replicas, len(scores), 2))
    for i in range(replicas):
        # Cada fila puede repetirse. Aplicamos las mismas multiplicidades a todos los modelos.
        conteos = np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y))
        for j, (ordenados, orden) in enumerate(ordenes.values()):
            pesos = conteos[orden]
            reales = y[orden]
            ap = average_precision_score(reales, ordenados, sample_weight=pesos)
            # Si una fila se repite en el borde, limitar sus copias al cupo restante.
            acumulado = pesos.cumsum()
            borde = np.searchsorted(acumulado, cupo, side="left")
            tp = np.dot(pesos[:borde + 1], reales[:borde + 1])
            tp -= (acumulado[borde] - cupo) * reales[borde]
            estimaciones[i, j] = ap, tp
    posicion = list(scores).index(referencia)
    diferencias = estimaciones - estimaciones[:, [posicion], :]
    inferior, superior = np.quantile(diferencias, [0.025, 0.975], axis=0)
    return pd.DataFrame({
        "IC95_AP_inferior": inferior[:, 0], "IC95_AP_superior": superior[:, 0],
        "IC95_TP_inferior": inferior[:, 1], "IC95_TP_superior": superior[:, 1]
    }, index=list(scores))


def resumen_adicional(capturas_cv, alertas_cv, por_tipo, intervalos):
    """Reunir las métricas extendidas en un diccionario exportable por experimento."""
    registros = {}
    for nombre, datos in por_tipo.items():
        capturas = capturas_cv[nombre]
        registros[nombre] = {
            "alertas_cv": int(alertas_cv.sum()),
            "fraudes_detectados_cv": int(capturas.sum()),
            **{f"TP_cv_{mes[-2:]}": int(v) for mes, v in capturas.items()},
            **{f"recall_{tipo}": float(r) for tipo, r in datos["recall"].items()},
            **intervalos.loc[nombre].to_dict(),
        }
    return registros
