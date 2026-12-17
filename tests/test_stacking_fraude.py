"""Regresiones de caché, validación temporal y métricas de E27 y E30."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import ensambles_fraude as ef
from src.metricas_ensambles import bootstrap_pareado, recall_por_tipo


class PruebasStacking(unittest.TestCase):
    def setUp(self):
        self.meses = pd.Series(pd.period_range("2026-01", "2026-08", freq="M").repeat(8))
        self.y = pd.Series([0, 1, 0, 0, 0, 0, 1, 0] * 8)
        self.oof = pd.DataFrame(
            np.random.default_rng(42).uniform(0.01, 0.3, size=(56, 7)),
            index=range(8, 64), columns=[*ef.PESOS, *ef.TIPOS]
        )

    def test_cache_firma_contenido_y_repara_archivo(self):
        train = pd.DataFrame({f"v{i}": self.y for i in range(35)})
        train["transaction_datetime"] = self.meses.dt.to_timestamp()
        for nombre in ef.IDS:
            train[nombre] = train.index
        train["is_fraud"] = self.y
        train["fraud_type"] = np.where(self.y, ef.TIPOS[0], "Legitimate")
        train["fraud_amount_lost"] = 0
        with TemporaryDirectory() as carpeta, patch.object(
            ef, "generar_oof", return_value=(self.oof, None)
        ) as generar:
            ruta = Path(carpeta) / "oof.npz"
            self.assertFalse(ef.oof_especialistas(train, ruta)[1])
            datos, acierto = ef.oof_especialistas(train.copy(), ruta)
            pd.testing.assert_frame_equal(self.oof, datos, check_exact=True)
            self.assertTrue(acierto)
            self.assertEqual(generar.call_count, 1)
            with np.load(ruta, allow_pickle=False) as copia:
                self.assertEqual(set(copia.files), {"indice", "columnas", "clave", "valores"})
            train.loc[1, "fraud_type"] = ef.TIPOS[1]
            self.assertFalse(ef.oof_especialistas(train, ruta)[1])
            train.loc[1, "v0"] = 100
            self.assertFalse(ef.oof_especialistas(train, ruta)[1])
            self.assertFalse(ef.oof_especialistas(train, ruta, recalcular=True)[1])
            ruta.write_bytes(b"copia incompleta")
            self.assertFalse(ef.oof_especialistas(train, ruta)[1])
            with patch.object(ef.np, "load", side_effect=ef.ErrorCompresion("archivo dañado")):
                self.assertFalse(ef.oof_especialistas(train, ruta)[1])
            self.assertEqual(generar.call_count, 6)
            train.loc[63, "transaction_datetime"] = pd.Timestamp("2026-09-01")
            with self.assertRaises(ValueError):
                ef.oof_especialistas(train, ruta)

    def test_desacuerdo_conserva_signo_y_siete_columnas(self):
        self.oof.iloc[0] = [0.8, 0.5, 0.2, 0.1, 0.05, 0.04, 0.01]
        ampliada = ef.variables_desacuerdo(self.oof)
        pd.testing.assert_frame_equal(ampliada.iloc[:, :7], ef.log_odds(self.oof))
        np.testing.assert_allclose(
            ampliada.iloc[0, 7:], [0.8, np.std([0.8, 0.5, 0.2]), -0.7]
        )
        meta = ef.ajustar_meta(self.oof, self.y.loc[self.oof.index], desacuerdo=True)
        self.assertEqual(meta["logistica"].n_features_in_, 10)
        np.testing.assert_allclose(
            meta.predict_proba(self.oof.iloc[:1])[0], meta.predict_proba(self.oof)[0]
        )

    def test_elastic_net_y_cupos_solo_con_historial(self):
        config = {"C": 0.05, "l1_ratio": 0.5}
        with patch.object(ef, "ajustar_meta", wraps=ef.ajustar_meta) as ajuste:
            cv = ef.validar_meta(self.oof, self.y, self.meses, config=config, tasa_alertas=0.25)
        self.assertEqual(cv["alertas"].tolist(), [2, 2, 2, 2])
        for llamada, limite in zip(ajuste.call_args_list, [32, 40, 48, 56], strict=True):
            self.assertEqual(llamada.args[0].index.tolist(), list(range(8, limite)))
            self.assertEqual(llamada.kwargs, config)
        modelo = ef.ajustar_meta(self.oof, self.y.loc[self.oof.index], **config)
        self.assertEqual(modelo["logistica"].solver, "saga")
        self.assertEqual(modelo["logistica"].n_features_in_, 7)

    def test_bootstrap_equivale_a_repetir_filas_con_empates(self):
        y = np.tile([1, 0, 1, 0, 0, 1], 6)
        scores = {"E25": np.tile([0.2, 0.5, 0.3, 0.2, 0.3, 0.1], 6),
                  "E30": np.tile([0.1, 0.1, 0.3, 0.4, 0.2, 0.1], 6)}
        ic = bootstrap_pareado(y, scores, 9, replicas=50)
        esperado = []
        rng = np.random.default_rng(42)
        for _ in range(50):
            idx = np.sort(rng.integers(0, len(y), len(y)))
            actual = []
            for valores in scores.values():
                actual.append([average_precision_score(y[idx], valores[idx]),
                               y[idx][ef.top_k(valores[idx], 9)].sum()])
            esperado.append(np.subtract(actual[1], actual[0]))
        np.testing.assert_allclose(
            ic.loc["E30"], np.quantile(esperado, [0.025, 0.975], axis=0).T.ravel(), atol=1e-12
        )
        self.assertTrue(ic.loc["E25"].eq(0).all())

    def test_recall_por_tipo_mantiene_cupo_global(self):
        detalle = recall_por_tipo(["A", "B", "A", "Legitimate"], [1, 0, 0, 1], ["A", "B"])
        self.assertEqual(detalle["detectados"].sum(), 1)
        self.assertEqual(detalle["recall"].tolist(), [0.5, 0.0])


if __name__ == "__main__":
    unittest.main()
