"""Pruebas pequeñas del protocolo de E23–E26 con datos sintéticos."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import ensambles_fraude as ef


class ModeloFijo:
    def __init__(self, columna):
        self.columna = columna
        self.filas = []

    def predict_proba(self, X):
        self.filas.extend(X.index)
        p = X[self.columna].to_numpy()
        return np.column_stack([1 - p, p])


class PruebasEnsamble(unittest.TestCase):
    def test_cupo_exacto_con_empates(self):
        metricas, seleccion = ef.evaluar_scores([0, 1, 0, 1], [0.5, 0.8, 0.5, 0.1], 2)
        np.testing.assert_array_equal(seleccion, [True, True, False, False])
        self.assertEqual(metricas["fraudes_detectados"], 1)
        self.assertEqual(metricas["falsas_alertas_valid"], 1)
        self.assertEqual(metricas["fraudes_sin_alerta_valid"], 1)
        with self.assertRaises(ValueError):
            ef.top_k([0.1, np.nan], 1)

    def test_etiquetas_e_ids_fuera_de_entradas(self):
        nombres = ef.IDS + ef.FUGA + ["transaction_datetime"]
        predictores = [f"variable_{i}" for i in range(35)]
        datos = pd.DataFrame(columns=nombres + predictores)
        self.assertEqual(list(ef.entradas(datos)), predictores)

    def test_dos_niveles_aprenden_solo_del_pasado(self):
        meses = pd.Series(pd.period_range("2026-01", "2026-08", freq="M").repeat(4))
        X = pd.DataFrame({"p": [0.12, 0.94, 0.22, 0.11] * 8})
        y = pd.Series([0, 1, 0, 0] * 8)
        cortes = []

        def bases_espia(X_pasado, etiquetas, tipos):
            cortes.append((X_pasado.index.max(), etiquetas.index.max()))
            return {k: ModeloFijo("p") for k in ef.PESOS}

        with patch.object(ef, "ajustar_bases", side_effect=bases_espia):
            oof, _ = ef.generar_oof(X, y, meses)
        self.assertEqual(cortes, [(i, i) for i in range(3, 28, 4)])
        self.assertEqual(oof.index.tolist(), list(range(4, 32)))

        with patch.object(ef, "ajustar_meta", wraps=ef.ajustar_meta) as ajuste:
            cv = ef.validar_meta(oof, y, meses)
        self.assertEqual(cv["mes_evaluado"].tolist(), [f"2026-0{i}" for i in range(5, 9)])
        for llamada, ultimo in zip(ajuste.call_args_list, [15, 19, 23, 27], strict=True):
            self.assertEqual(llamada.args[0].index.tolist(), list(range(4, ultimo + 1)))
            self.assertTrue(llamada.args[0].index.equals(llamada.args[1].index))

    def test_cascada_puntua_solo_candidatas_y_conserva_ranking_completo(self):
        X = pd.DataFrame({
            "filtro": [0.2, 0.6, 0.8, 0.1, 0.3],
            "experto": [0.8, 0.9, 0.1, 0.2, 0.4]
        }, index=range(10, 15))
        bases = {"E04": ModeloFijo("filtro"), "E22": ModeloFijo("experto")}
        verificador = ModeloFijo("E22")
        modelo = ef.CascadaTemporal(bases, verificador, 0.4)
        scores = modelo.decision_function(X)
        self.assertEqual(bases["E04"].filas, [10, 11, 12, 13, 14])
        self.assertEqual(bases["E22"].filas, [11, 12])
        self.assertEqual(verificador.filas, [11, 12])
        np.testing.assert_allclose(scores, [0.2, 1.9, 1.1, 0.1, 0.3])


if __name__ == "__main__":
    unittest.main()
