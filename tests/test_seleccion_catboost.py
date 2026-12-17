"""Pruebas de selección de características para E35 y E36 con datos sintéticos."""

from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src import seleccion_catboost as sc


class PruebasSeleccionCatBoost(unittest.TestCase):
    def setUp(self):
        self.meses = pd.Series(pd.period_range("2026-01", "2026-08", freq="M").repeat(8))
        self.X = pd.DataFrame({
            "monto": np.arange(64, dtype=float),
            "canal": ["Web", "App"] * 32,
            "equipo": ["A", "B", None, "C"] * 16
        })
        self.y = pd.Series([0, 1, 0, 0, 1, 0, 0, 1] * 8)

    def test_subconjunto_en_inferencia(self):
        self.assertEqual(len(set(sc.FIJAS_E22)), 22)
        modelo = sc.ajustar_subconjunto(self.X, self.y, ["equipo", "monto"])
        cat = modelo["clasificador"]
        self.assertEqual(cat.feature_names_, ["monto", "equipo"])
        self.assertTrue(cat.get_params()["has_time"])
        self.assertEqual(cat.get_cat_feature_indices(), [1])
        np.testing.assert_allclose(
            modelo.predict_proba(self.X), modelo.predict_proba(self.X[["equipo", "monto"]])
        )
        for nombres in ([], ["monto", "monto"], ["otra"]):
            with self.assertRaises(ValueError):
                sc.ajustar_subconjunto(self.X, self.y, nombres)

    def test_importancia_estable_y_alineada(self):
        cat = Mock(feature_names_=list(self.X))
        cat.get_feature_importance.return_value = np.array([2.0, 4.0, 4.0])
        completo = {"clasificador": cat}
        ranking = sc.importancia_catboost(completo, self.X.columns)
        self.assertEqual(list(ranking.index), ["canal", "equipo", "monto"])
        cat.get_feature_importance.assert_called_once_with(type="PredictionValuesChange", thread_count=4)
        with self.assertRaises(ValueError):
            sc.importancia_catboost(completo, self.X.columns[::-1])

    def test_seleccion_y_ajuste_solo_ven_meses_anteriores(self):
        # El ranking sintético cambia según la cantidad de historial de cada ajuste.
        class Espia:
            def fit(self, X, y):
                self.ultimo = X.index.max()
                pd.testing.assert_index_equal(X.index, y.index)
                return self

            def predict_proba(self, X):
                np.testing.assert_array_equal(X.index, np.arange(1, 9) + self.ultimo)
                return np.tile([0.8, 0.2], (len(X), 1))

        def ranking(modelo, columnas):
            orden = np.roll(columnas, (modelo.ultimo + 1) // 8)
            return pd.Series([3., 2., 1.], index=orden)

        def ajustar(X, y, nombres):
            orden = np.roll(self.X.columns, len(X) // 8)
            np.testing.assert_array_equal(nombres, orden[:len(nombres)])
            return Espia().fit(X, y)

        with (patch.object(sc.bf, "crear_booster", side_effect=lambda *_: Espia()),
              patch.object(sc, "importancia_catboost", side_effect=ranking) as calcular,
              patch.object(sc, "ajustar_subconjunto", side_effect=ajustar) as entrenar,
              redirect_stdout(StringIO())):
            scores, importancia, _ = sc.oof_seleccion(self.X, self.y, self.meses, tamanos=(1, 2))
        self.assertEqual(calcular.call_count, 7)
        self.assertEqual(entrenar.call_count, 14)
        self.assertEqual(list(scores.index), list(range(8, 64)))
        self.assertEqual(list(scores.columns), [3, 1, 2])
        self.assertEqual(list(importancia.columns), [f"2026-{m:02d}" for m in range(2, 9)])
        for i, llamada in enumerate(entrenar.call_args_list):
            pd.testing.assert_frame_equal(llamada.args[0], self.X.iloc[:8 * (i // 2 + 1)])

    def test_lista_fija_no_recalcula_importancias(self):
        # La comparación con el control no debe influir en las entradas de E35.
        columnas = ("monto", "canal")
        modelo = Mock()
        modelo.fit.return_value = modelo
        modelo.predict_proba.return_value = np.tile([0.6, 0.4], (8, 1))
        with (patch.object(sc.bf, "crear_booster", return_value=modelo),
              patch.object(sc, "importancia_catboost") as importancia,
              patch.object(sc, "ajustar_subconjunto", return_value=modelo) as ajustar,
              redirect_stdout(StringIO())):
            scores, rankings, _ = sc.oof_seleccion(self.X, self.y, self.meses, fijas=columnas)
        importancia.assert_not_called()
        self.assertTrue(rankings.empty)
        self.assertEqual(list(scores.columns), [3, 2])
        self.assertEqual(ajustar.call_count, 7)
        for i, llamada in enumerate(ajustar.call_args_list, start=1):
            self.assertEqual(llamada.args[2], columnas)
            pd.testing.assert_series_equal(llamada.args[1], self.y.iloc[:i * 8])

    def test_excluir_meses_fuera_del_desarrollo(self):
        with self.assertRaises(ValueError):
            sc.oof_seleccion(self.X, self.y, self.meses + 1, tamanos=(1,))
        with self.assertRaises(ValueError):
            sc.oof_seleccion(self.X, self.y, self.meses.iloc[::-1], tamanos=(1,))

    def test_tamano_por_ap_luego_cupo_dispersion_y_menor_tamano(self):
        resumen = pd.DataFrame({
            "variables_catboost": [35, 25, 20, 15, 10],
            "AP_ensamble": [0.99, 0.17, 0.17, 0.16, 0.17],
            "TP_ensamble": [500, 300, 300, 400, 299],
            "desv_AP_ensamble": [0, 0.01, 0.02, 0.01, 0.01]
        }).set_index("variables_catboost")
        self.assertEqual(sc.elegir_tamano(resumen, 35), 25)
        resumen.loc[20, "desv_AP_ensamble"] = 0.01
        self.assertEqual(sc.elegir_tamano(resumen, 35), 20)
        resumen.loc[10, "TP_ensamble"] = 301
        self.assertEqual(sc.elegir_tamano(resumen, 35), 10)


if __name__ == "__main__":
    unittest.main()
