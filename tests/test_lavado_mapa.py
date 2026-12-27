"""Pruebas sintéticas de las variables de lavado: sobre todo, que no vean el futuro."""

import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src import lavado_mapa as lm

TASAS = pd.Series({"US Dollar": 1.0, "Euro": 1.2})


def tabla(filas):
    return lm.preparar(pd.DataFrame([{
        "fecha": pd.Timestamp(fecha), "banco_origen": "1", "cuenta_origen": o,
        "banco_destino": "1", "cuenta_destino": d, "monto_recibido": monto,
        "moneda_recibida": "US Dollar", "monto_pagado": monto, "moneda_pagada": "US Dollar",
        "formato": "ACH", "lavado": 0,
    } for fecha, o, d, monto in filas]))


def aleatoria(n=600):
    rng = np.random.default_rng(0)
    minutos = np.sort(rng.integers(0, 4 * lm.DIA, n))
    return tabla([(pd.Timestamp("2022-09-01") + pd.Timedelta(minutes=int(m)),
                   f"C{rng.integers(12)}", f"C{rng.integers(12)}", float(rng.integers(1, 900)))
                  for m in minutos])


class PruebasLavado(unittest.TestCase):
    def test_cambiar_el_futuro_no_cambia_el_pasado(self):
        datos = aleatoria()
        completo = lm.construir_variables(datos, TASAS)
        for corte in [150, 400]:
            limite = datos["minuto"].iloc[corte]
            pasado = datos.loc[datos["minuto"].le(limite)]
            assert_frame_equal(lm.construir_variables(pasado, TASAS), completo.loc[pasado.index])

    def test_conteos_iguales_a_recorrer_el_pasado(self):
        datos = aleatoria(250)
        X = lm.construir_variables(datos, TASAS)
        for i, fila in datos.iterrows():
            previas = datos.loc[datos["minuto"].lt(fila["minuto"]) & datos["origen"].ne(datos["destino"])]
            o, d = fila["origen"], fila["destino"]
            envios = previas.loc[previas["origen"].eq(o)]
            recientes = envios.loc[envios["minuto"].ge(fila["minuto"] - lm.DIA)]
            self.assertEqual(X.at[i, "origen_envios"], len(envios))
            self.assertAlmostEqual(X.at[i, "origen_usd_24h"], np.log1p(recientes["monto_pagado"].sum()), 4)
            self.assertEqual(X.at[i, "origen_destinos_distintos"], envios["destino"].nunique())
            inverso = previas["origen"].eq(d) & previas["destino"].eq(o)
            self.assertEqual(X.at[i, "par_inverso_previas"], inverso.sum())
            ayer = datos.loc[datos["dia"].lt(fila["dia"]) & datos["origen"].ne(datos["destino"])]
            vuelta = (set(ayer.loc[ayer["origen"].eq(d), "destino"])
                      & set(ayer.loc[ayer["destino"].eq(o), "origen"]))
            self.assertEqual(X.at[i, "ciclos_de_tres"], len(vuelta) if o != d else 0)

    def test_mismo_minuto_no_cuenta(self):
        X = lm.construir_variables(tabla([("2022-09-01 10:00", "A", "B", 5.0),
                                          ("2022-09-01 10:00", "A", "C", 5.0),
                                          ("2022-09-01 10:01", "A", "D", 5.0)]), TASAS)
        self.assertEqual(X["origen_envios"].tolist(), [0, 0, 2])

    def test_ciclo_de_tres(self):
        X = lm.construir_variables(tabla([("2022-09-01 10:00", "A", "B", 9.0),
                                          ("2022-09-01 11:00", "B", "C", 9.0),
                                          ("2022-09-02 09:00", "C", "A", 9.0)]), TASAS)
        self.assertEqual(X["ciclos_de_tres"].tolist(), [0, 0, 1])

    def test_cupo_diario(self):
        alerta = lm.alertas_por_dia([.9, .8, .1, .2, .3], [1, 1, 1, 2, 2], cupo=1)
        self.assertEqual(alerta.tolist(), [True, False, False, False, True])

    def test_etiqueta_fuera_de_las_variables(self):
        datos = aleatoria()
        otra = datos.assign(lavado=1)
        assert_frame_equal(lm.construir_variables(datos, TASAS), lm.construir_variables(otra, TASAS))
        self.assertFalse({"lavado", "origen", "destino", "dia"} & set(lm.CONJUNTOS["mapa"]))

    def test_modelos_iguales_no_tienen_diferencia(self):
        y, s = np.array([0, 1, 0, 1]), np.array([.1, .9, .3, .4])
        intervalo = lm.remuestrear_diferencia(y, s, s, [1, 1, 2, 2], [5, 6, 7, 8], 1, 20)
        self.assertTrue(np.allclose(intervalo.fillna(0), 0))

    def test_regla_simple_prefiere_ach_entre_desconocidos(self):
        X = pd.DataFrame({"formato": ["ACH", "ACH", "Cash"], "par_previas": [0, 3, 0],
                          "misma_cuenta": [0, 0, 0], "mismo_banco": [0, 0, 0],
                          "log_monto_usd": [2.0, 9.0, 9.0]})
        self.assertEqual(lm.regla_simple(X).tolist(), [3.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
