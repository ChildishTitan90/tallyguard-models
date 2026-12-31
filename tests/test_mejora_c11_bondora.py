"""Comprobar el calendario y el tratamiento de probabilidades sin datos reales."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.mejora_c11_bondora import Calibrador, entradas, pesos_temporales


def muestra():
    return pd.DataFrame({
        "PartyId": ["A", "A", "B", "B"],
        "LoanDate": pd.to_datetime(["2017-01-01", "2017-02-01", "2017-02-01", "2017-03-01"]),
        "LoanApplicationStartedDate": pd.to_datetime(["2017-01-01", "2017-02-01", "2017-02-01", "2017-03-01"]),
        "AppliedAmount": [1000, 1200, 1500, 1800],
        "IncomeTotal": [1000, 1200, 1500, 1800],
        "LiabilitiesTotal": [100, 100, 0, 500], "ExistingLiabilities": [1, 1, 0, 3],
        "Country": ["EE", "FI", "EE", "FI"], "Age": [0, 25, 35, 50],
        "Education": [-1, 1, 2, 3], "HomeOwnershipType": [-1, 1, 2, 3],
        "EmploymentDurationCurrentEmployer": ["Other", "UpTo1Year", "UpTo5Years", "Retiree"],
        "VerificationType": [1, 2, 3, 4],
        "default_12m": [0, 1, 1, 0], "Gender": [0, 1, 0, 1],
    })


@pytest.mark.parametrize("metodo", ["intercepto", "sigmoide_reciente"])
def test_calibrar_conserva_roc_auc_y_orden(metodo):
    p = np.linspace(.05, .95, 80)
    y = np.tile([0, 1, 0, 0], 20)
    fechas = pd.Series(pd.date_range("2017-01-01", periods=80))
    
    cal = Calibrador(metodo).fit(p, y, fechas, pd.Timestamp("2020-01-01"))
    resultado = cal.predict(p)
    assert np.all(np.diff(resultado) > 0)
    assert roc_auc_score(y, resultado) == pytest.approx(roc_auc_score(y, p))
    assert cal.coef_[0] > 0


def test_calibrador_rechaza_eventos_no_maduros():
    fechas = pd.Series(pd.to_datetime(["2019-01-01", "2019-02-01"]))
    with pytest.raises(ValueError, match="madurado"):
        Calibrador("intercepto").fit(
            [.1, .5], [0, 1], fechas, pd.Timestamp("2020-01-01")
        )


def test_peso_depende_solo_de_la_antiguedad():
    t = pd.Timestamp("2020-01-01")
    fechas = pd.Series([t - pd.Timedelta(days=365), t - pd.Timedelta(days=730)])
    w = pesos_temporales(fechas, t, 365)
    assert w.iloc[0] / w.iloc[1] == pytest.approx(2)
    with pytest.raises(ValueError):
        pesos_temporales(pd.Series([t]), t, 365)


def test_entradas_no_incorporan_etiquetas_y_no_cambian_por_desenlaces():
    d = muestra()
    x = entradas(d, "C11P")
    assert "Gender" not in x and "default_12m" not in x
    assert pd.isna(x.loc[0, "Age"])
    assert "Country" not in x
    alterado = d.assign(default_12m=1-d["default_12m"], Gender=7, Country="MX")
    pd.testing.assert_frame_equal(x, entradas(alterado, "C11P"))


def test_no_se_admite_calibracion_por_pais():
    with pytest.raises(ValueError, match="desconocido"):
        Calibrador("sigmoide_pais")


def test_calibracion_requiere_ambas_clases():
    with pytest.raises(ValueError, match="ambas clases"):
        Calibrador("intercepto").fit([.1, .3], [0, 0],
            pd.Series(pd.to_datetime(["2017-01-01", "2017-02-01"])),
            pd.Timestamp("2020-01-01"))
