"""Pruebas del evaluador de TG-63 con un caso manual y un lote sintético."""

import unittest

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from evaluacion.metricas import evaluar


class PruebasMetricas(unittest.TestCase):
    def test_auc_con_scores_y_alerta_inclusiva(self):
        metricas = evaluar([0, 1, 0, 1], [0.1, 0.5, 0.7, 0.9])
        self.assertAlmostEqual(metricas["precision"], 2 / 3)
        self.assertEqual(metricas["recall"], 1.0)
        self.assertEqual(metricas["roc_auc"], 0.75)

    def test_scores_de_un_clasificador_sintetico(self):
        X, y = make_classification(n_samples=240, class_sep=2, random_state=42)
        X_train, X_valid, y_train, y_valid = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        modelo = LogisticRegression().fit(X_train, y_train)
        scores = modelo.predict_proba(X_valid)[:, 1]
        metricas = evaluar(y_valid, scores)
        self.assertGreater(metricas["roc_auc"], 0.8)
        self.assertTrue(all(0 <= valor <= 1 for valor in metricas.values()))
        self.assertEqual(evaluar(y_valid, scores, umbral=2)["recall"], 0.0)

    def test_lote_sin_ambas_clases(self):
        with self.assertRaisesRegex(ValueError, "ambas clases"):
            evaluar([0, 0], [0.1, 0.3])
