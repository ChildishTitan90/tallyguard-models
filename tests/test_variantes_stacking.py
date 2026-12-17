"""Pruebas de E28, E29 y E33 con transacciones sintéticas, sin leer el CSV."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src import variantes_stacking as vs
from src import ensambles_fraude as ef


class PruebasVariantes(unittest.TestCase):
    def test_pendientes_positivas_coinciden_con_logistica_sin_limites(self):
        X = np.tile([[-2.0], [-1.0], [0.0], [1.0], [2.0]], (20, 1))
        y = np.tile([0, 0, 0, 0, 1], 20)
        modelo = vs.LogisticaNoNegativa(C=0.1).fit(X, y)
        libre = LogisticRegression(C=0.1, tol=1e-11).fit(X, y)
        self.assertLess(modelo.intercept_[0], 0)
        self.assertGreater(modelo.coef_[0, 0], 0)
        np.testing.assert_allclose(modelo.predict_proba(X), libre.predict_proba(X), atol=1e-6)

    def test_pendiente_inversa_se_anula_sin_restringir_el_intercepto(self):
        X = np.arange(20).reshape(-1, 1)
        y = (X[:, 0] < 3).astype(int)
        modelo = vs.LogisticaNoNegativa().fit(X, y)
        self.assertAlmostEqual(modelo.coef_[0, 0], 0)
        np.testing.assert_allclose(modelo.predict_proba(X)[:, 1], y.mean(), atol=1e-6)
        with self.assertRaises(ValueError):
            vs.LogisticaNoNegativa().fit(X, np.zeros(len(X)))

    def test_multiclase_mapea_por_nombre_y_reemplaza_las_cuatro_señales(self):
        class CincoClases:
            classes_ = list(reversed(vs.CLASES))

            def predict_proba(self, X):
                return np.tile([0.01, 0.02, 0.03, 0.04, 0.90], (len(X), 1))

        generales = pd.DataFrame(0.0, index=[42, 18], columns=[*ef.PESOS, *ef.TIPOS])
        p = vs.probabilidades_tipos(CincoClases(), generales)
        salida = vs.unir_multiclase(generales, p)
        self.assertEqual(list(salida), [*ef.PESOS, *ef.TIPOS])
        np.testing.assert_allclose(salida.iloc[0, 3:], [0.04, 0.03, 0.02, 0.01])
        np.testing.assert_allclose(salida[list(ef.TIPOS)].sum(axis=1), 1 - p["Legitimate"])
        with self.assertRaises(ValueError):
            vs.unir_multiclase(generales, p.iloc[::-1])

    def test_multiclase_entrenada_hasta_el_mes_anterior(self):
        meses = pd.Series(pd.period_range("2026-01", "2026-08", freq="M").repeat(5))
        tipos = pd.Series(list(vs.CLASES) * 8)
        X = pd.DataFrame({"x": np.arange(len(meses))})

        def ajustar(historico, etiquetas):
            self.assertTrue(historico.index.equals(etiquetas.index))
            return historico.index.max()

        def predecir(ultimo, actual):
            self.assertEqual(ultimo, actual.index.min() - 1)
            return pd.DataFrame(0.2, columns=vs.CLASES, index=actual.index)

        with patch.object(vs, "ajustar_multiclase", side_effect=ajustar) as ajuste, \
                patch.object(vs, "probabilidades_tipos", side_effect=predecir):
            p = vs.oof_multiclase(X, tipos, meses)
        self.assertEqual(ajuste.call_count, 7)
        self.assertEqual(list(p.index), list(range(5, 40)))

    def test_historial_excluye_empates_cliente_distinto_y_futuro(self):
        datos = pd.DataFrame([
            ["a", "2026-01-01 10:00:00", 20, "viajes", "web", "PC"],
            ["b", "2026-01-01 10:15:00", 90, "ropa", "app", "Movil"],
            ["a", "2026-01-01 11:00:00", 10, "ropa", "app", "Movil"],
            ["a", "2026-01-01 11:00:00", 60, "ropa", "app", "Movil"],
            ["a", "2026-01-01 13:00:00", 30, "ropa", "app", "Movil"]
        ], index=[11, 20, 44, 55, 99], columns=vs.CONTEXTO)
        datos["is_fraud"] = [0, 0, 1, 0, 1]
        h = vs.historial_cliente(datos)
        self.assertEqual(h.shape, (5, 8))
        self.assertEqual(h["sin_historial"].tolist(), [1, 1, 0, 0, 0])
        for columna in ["categoria_nueva", "dispositivo_nuevo", "canal_nuevo"]:
            self.assertEqual(h[columna].tolist(), [0, 0, 1, 1, 0])
        np.testing.assert_allclose(h.loc[[44, 55], "log_operaciones_previas"], np.log(2))
        self.assertAlmostEqual(h.at[99, "log_operaciones_previas"], np.log(4))
        self.assertAlmostEqual(h.at[99, "log_horas_desde_ultima"], np.log(3))
        self.assertAlmostEqual(h.at[99, "log_monto_categoria"], np.log(31 / 36))
        self.assertAlmostEqual(h.at[99, "log_monto_relativo"], 0.0)
        self.assertLess(h.at[44, "log_monto_relativo"], 0)
        pd.testing.assert_frame_equal(vs.historial_cliente(datos.iloc[:3]), h.iloc[:3])
        pd.testing.assert_frame_equal(vs.historial_cliente(datos.iloc[2:], datos.iloc[:2]), h.iloc[2:])
        pd.testing.assert_frame_equal(vs.historial_cliente(datos.iloc[::-1]).loc[datos.index], h)
        pd.testing.assert_frame_equal(vs.historial_cliente(datos.assign(is_fraud=1)), h)

    def test_escalado_del_historial_conserva_signo_y_excluye_ids(self):
        señales = pd.DataFrame(0.2, columns=[*ef.PESOS, *ef.TIPOS], index=[6, 8])
        historico = pd.DataFrame({"log_monto_relativo": [-1.1, 0.9]}, index=señales.index)
        mezcla = vs.transformar_historial(vs.unir_historial(señales, historico))
        pd.testing.assert_frame_equal(mezcla.iloc[:, :7], ef.log_odds(señales))
        pd.testing.assert_frame_equal(mezcla.iloc[:, 7:], historico)
        with self.assertRaises(ValueError):
            vs.unir_historial(señales, historico.iloc[::-1])


if __name__ == "__main__":
    unittest.main()
