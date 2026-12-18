"""Pruebas sintéticas de la ponderación y las dos señales adicionales."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src import boosting_fraude as bf
from src import ensambles_fraude as ef


class PruebasBoosting(unittest.TestCase):
    def setUp(self):
        self.meses = pd.Series(pd.period_range("2026-01", "2026-08", freq="M").repeat(8))
        self.X = pd.DataFrame({
            "monto": np.arange(64, dtype=float),
            "browser": pd.Series(["Chrome", None, "Otro", "Safari"] * 16, dtype="string"),
            "canal": ["Web", "App"] * 32
        })
        self.y = pd.Series([0, 1, 1, 0, 0, 0, 0, 1] * 8)

    def test_pesos_normalizados_a_cada_prefijo(self):
        for meses in [self.meses, self.meses.iloc[:24]]:
            w = bf.pesos_mensuales(meses, 0.95)
            self.assertAlmostEqual(w.mean(), 1.0)
            relativo = w.groupby(meses).mean()
            np.testing.assert_allclose(relativo.iloc[:-1].values / relativo.iloc[1:].values, 0.95)
            np.testing.assert_allclose(bf.pesos_mensuales(meses, 1.0), 1.0)
        for factor in (0, -0.1, 1.05):
            with self.assertRaises(ValueError):
                bf.pesos_mensuales(self.meses, factor)

    def test_aplicar_los_mismos_pesos_a_cinco_modelos(self):
        tipos = pd.Series(["Legitimate", *ef.TIPOS] * 4)
        y = tipos.ne("Legitimate").astype(int)
        meses = self.meses.iloc[:20]
        with patch.object(ef, "compacto") as crear:
            modelos = bf.ajustar_lgbm_temporales(self.X.iloc[:20], y, tipos, meses, 0.95)
        self.assertEqual(list(modelos), ["E22", *ef.TIPOS])
        self.assertEqual(crear.return_value.fit.call_count, 5)
        for llamada in crear.return_value.fit.call_args_list:
            np.testing.assert_allclose(
                llamada.kwargs["clasificador__sample_weight"], bf.pesos_mensuales(meses, 0.95)
            )

    def test_oof_nunca_ajusta_con_el_mes_evaluado(self):
        class Espia:
            def fit(self, X, y):
                assert X.index.equals(y.index)
                self.ultimo = X.index.max()
                return self

            def predict_proba(self, X):
                assert X.index.min() == self.ultimo + 1
                return np.tile([0.8, 0.2], (len(X), 1))

        for nombre in ("CatBoost", "XGBoost"):
            with patch.object(bf, "crear_booster", side_effect=lambda *_: Espia()) as crear:
                nueva = bf.construir_oof(self.X, self.y, self.meses, nombre=nombre)
            self.assertEqual(crear.call_count, 7)
            self.assertEqual(list(nueva.index), list(range(8, 64)))
            self.assertEqual(list(nueva.columns), [nombre])
        with self.assertRaises(ValueError):
            bf.construir_oof(self.X.assign(is_fraud=self.y), self.y, self.meses, nombre="CatBoost")
        with self.assertRaises(ValueError):
            bf.construir_oof(self.X, self.y.iloc[::-1], self.meses, nombre="XGBoost")

    def test_categorias_nuevas_y_nulos_en_inferencia(self):
        nuevas = self.X.iloc[:3].copy()
        nuevas["browser"] = ["SinVer", None, "Chrome"]
        for nombre in ("CatBoost", "XGBoost"):
            modelo = bf.crear_booster(nombre, self.X)
            parametro = "iterations" if nombre == "CatBoost" else "n_estimators"
            modelo.set_params(**{"clasificador__" + parametro: 3})
            modelo.fit(self.X, self.y)
            p = modelo.predict_proba(nuevas)
            self.assertEqual(p.shape, (3, 2))
            np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-6)
            np.testing.assert_allclose(modelo.predict_proba(nuevas.iloc[:1]), p[:1], atol=1e-6)

    def test_fusion_preserva_referencia_orden_y_columnas_fijas(self):
        referencia = pd.DataFrame(0.2, columns=[*ef.PESOS, *ef.TIPOS], index=[8, 9])
        copia = referencia.copy()
        ponderadas = pd.DataFrame(0.6, columns=["E22", *ef.TIPOS], index=referencia.index)
        datos = bf.combinar_señales(referencia, ponderadas)
        assert_frame_equal(datos[["E08", "E04"]], referencia[["E08", "E04"]])
        assert_frame_equal(datos[ponderadas.columns], ponderadas)
        nueva = pd.DataFrame({"XGBoost": [0.4, 0.7]}, index=referencia.index)
        fusion = bf.combinar_señales(referencia, nueva)
        assert_frame_equal(fusion.iloc[:, :7], referencia)
        assert_frame_equal(referencia, copia)
        self.assertEqual(fusion.shape[1], 8)
        for invalida in (nueva.iloc[::-1], nueva * 4, nueva * np.nan):
            with self.assertRaises(ValueError):
                bf.combinar_señales(referencia, invalida)


if __name__ == "__main__":
    unittest.main()
