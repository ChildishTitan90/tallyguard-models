"""Regla de alerta, métricas y tarjeta del modelo final de fraude."""

from tempfile import TemporaryDirectory
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from src import ensambles_fraude as ef
from src import modelo_final_fraude as mf


class ModeloFijo:
    """Devuelve como score la primera columna, para probar la regla sin entrenar."""

    def predict_proba(self, X):
        p = X.iloc[:, 0].to_numpy(dtype=float)
        return np.column_stack([1 - p, p])


def datos_prueba():
    n = 6
    datos = pd.DataFrame({f"v{i}": [0.5] * n for i in range(35)})
    datos["v0"] = [0.001, 0.019, 0.020, 0.05, 0.9, 0.01]
    datos["transaction_datetime"] = pd.to_datetime(["2026-11-01", "2026-11-01", "2026-11-02",
                                                    "2026-11-02", "2026-11-03", "2026-11-03"])
    for nombre in ef.IDS:
        datos[nombre] = range(n)
    datos["is_fraud"] = [0, 1, 1, 0, 1, 0]
    datos["fraud_type"] = np.where(datos["is_fraud"], ef.TIPOS[0], "Legitimate")
    datos["fraud_amount_lost"] = [0, 100.0, 50.0, 0, 10.0, 0]
    return datos


class PruebasModeloFinal(unittest.TestCase):
    def test_alerta_desde_el_umbral_incluido(self):
        X = ef.entradas(datos_prueba())
        alertas = mf.alertar(ModeloFijo(), X)["alerta"].tolist()
        self.assertEqual(alertas, [False, False, True, True, True, False])

    def test_metricas_y_costo(self):
        m = mf.evaluar(ModeloFijo(), datos_prueba())
        self.assertEqual((m["alertas"], m["fraudes_detectados"], m["fraudes_reales"]), (3, 2, 3))
        self.assertAlmostEqual(m["alertas_por_dia"], 1.0)
        escapado = 100.0 * mf.TIPO_CAMBIO
        self.assertAlmostEqual(m["costo_total_mxn"], 3 * mf.COSTO_ALERTA_MXN + escapado)
        self.assertAlmostEqual(m["costo_sin_modelo_mxn"], 160.0 * mf.TIPO_CAMBIO)

    def test_tarjeta_y_archivos(self):
        datos = datos_prueba()
        tarjeta = mf.tarjeta(datos, mf.evaluar(ModeloFijo(), datos))
        self.assertEqual(tarjeta["umbral"], 0.020)
        self.assertEqual(len(tarjeta["columnas"]), 35)
        self.assertFalse(set(ef.FUGA + ef.IDS) & set(tarjeta["columnas"]))
        with TemporaryDirectory() as carpeta:
            mf.guardar(ModeloFijo(), carpeta, tarjeta)
            leida = json.loads((Path(carpeta) / "model_card.json").read_text(encoding="utf-8"))
            self.assertEqual(leida["dominio"], "fraude")
            self.assertEqual(leida["nombre"], "Modelo de fraude E32 · v1")
            self.assertEqual(leida["version"], mf.VERSION)
            self.assertTrue((Path(carpeta) / "fraud_clf.joblib").is_file())


if __name__ == "__main__":
    unittest.main()
