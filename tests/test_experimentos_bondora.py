"""Pruebas sintéticas del protocolo de crédito de Bondora."""

import numpy as np
import pandas as pd
import pytest

from src.experimentos_bondora import (
    VENTANAS,
    actividad_previa,
    cargar_desarrollo,
    historial_previo,
    ventanas_internas,
    entradas_solicitud,
    indices_temporales,
    marcar_revision,
)


@pytest.mark.parametrize("con_reserva", [False, True])
def test_pd12_inclusiva_sin_leer_resultados_fuera_de_desarrollo(tmp_path, con_reserva):
    filas = [
        ("A", "2020-02-29", "2021-02-28"),  # Aniversario en año no bisiesto.
        ("B", "2020-03-01", "2020-03-01"),
        ("C", "2020-03-01", "2021-03-02"),
        ("D", "2021-05-24", ""),
    ]
    if con_reserva:
        filas.extend([
            ("E", "2021-05-25", "ignorar espera"),
            ("F", "2022-05-25", "ignorar prueba"),
            ("G", "2023-05-25", "ignorar inmaduro"),
        ])
    datos = pd.DataFrame(filas, columns=["LoanId", "LoanDate", "DefaultDate"])
    ruta = tmp_path / "prestamos.csv"
    datos.assign(
        PartyId="cliente", ReportAsOfEOD="2024-05-24",
        LoanApplicationStartedDate=datos["LoanDate"] + " 08:00:00",
        Country="EE", Age=35, Gender=0, AppliedAmount=1200, IncomeTotal=1000,
        ExistingLiabilities=1, LiabilitiesTotal=200,
    ).to_csv(ruta, index=False)

    desarrollo, _ = cargar_desarrollo(ruta)
    assert desarrollo.set_index("LoanId")["default_12m"].to_dict() == {
        "A": 1, "B": 1, "C": 0, "D": 0,
    }


def test_entradas_solo_de_solicitud_y_ceros_inconsistentes():
    datos = pd.DataFrame({
        "AppliedAmount": 1200, "IncomeTotal": [1000, 1000, 1000, 0, -5],
        "ExistingLiabilities": [1, 1, 0, 0, 0], "LiabilitiesTotal": [200, 0, 0, 0, 0],
        "LoanId": "id", "Amount": 800, "MonthlyPayment": 95,
        "Status": "Late", "DefaultDate": "2021-03-01", "default_12m": 1,
    }, index=[7, 4, 2, 9, 6])
    x = entradas_solicitud(datos)
    assert x.index.equals(datos.index)
    assert set(x) == {
        "AppliedAmount", "IncomeTotal", "ExistingLiabilities", "LiabilitiesTotal",
        "dti_estimado", "lti_solicitado",
    }
    np.testing.assert_allclose(x["IncomeTotal"], [1000, 1000, 1000, np.nan, np.nan])
    np.testing.assert_allclose(x["LiabilitiesTotal"], [200, np.nan, 0, 0, 0])
    np.testing.assert_allclose(x["dti_estimado"], [20, np.nan, 0, np.nan, np.nan])
    np.testing.assert_allclose(x["lti_solicitado"], [0.1, 0.1, 0.1, np.nan, np.nan])


def test_indices_por_etiqueta_exigen_madurez_y_solicitud_desde_el_corte():
    desde, hasta = pd.Timestamp("2020-05-25"), pd.Timestamp("2021-05-25")
    datos = pd.DataFrame({
        "LoanDate": pd.to_datetime([
            "2019-05-24", "2019-05-25", "2020-05-25",
            "2020-05-26", "2021-05-24", "2021-05-25",
        ]),
    }, index=[83, 77, 35, 41, 98, 12])
    datos["LoanApplicationStartedDate"] = datos["LoanDate"]
    datos.loc[41, "LoanApplicationStartedDate"] = desde - pd.Timedelta(seconds=1)
    entrenamiento, validacion = indices_temporales(datos, desde, hasta)
    assert entrenamiento.equals(pd.Index([83]))
    assert validacion.equals(pd.Index([35, 98]))


def test_cupo_redondea_y_desempata_por_id_conservando_el_orden_original():
    ids = np.array(["Z", "B", "A"] + [f"L{i}" for i in range(13)])
    probabilidades = np.array([0.8, 0.9, 0.8] + [0.1] * 13)
    marca = marcar_revision(probabilidades, ids)
    assert marca.dtype == bool
    np.testing.assert_array_equal(np.flatnonzero(marca), [1, 2])
    np.testing.assert_array_equal(
        marcar_revision(probabilidades[:3], ids[:3]), [False, True, False]
    )


def test_historial_estrictamente_anterior_a_la_solicitud_y_por_cliente():
    # Dos operaciones coinciden el día 03 y otra se solicita antes de ambas.
    d = pd.DataFrame({
        "PartyId": ["A", "A", "B", "A", "A", "A"],
        "LoanDate": pd.to_datetime(["2018-01-" + s for s in ("03", "01", "01", "03", "04", "05")]),
        "LoanApplicationStartedDate": pd.to_datetime([
            "2018-01-" + s + " 12:00" for s in ("03", "01", "01", "03", "02", "05")
        ]),
    }, index=[4, 7, 0, 1, 6, 5])
    assert historial_previo(d).to_dict() == {4: 1, 7: 0, 0: 0, 1: 1, 6: 1, 5: 4}


@pytest.mark.parametrize("inicio", VENTANAS)
def test_madurez_antes_de_calibrar_y_validar(inicio):
    fases = ventanas_internas(inicio)
    a, b = fases["calibración"]
    for fase in ("búsqueda 1", "búsqueda 2"):
        desde, hasta = fases[fase]
        assert desde < hasta and hasta + pd.DateOffset(years=1) <= a
    assert a < b and b + pd.DateOffset(years=1) <= inicio


def test_actividad_excluye_hoy_incluye_dia_90_y_no_usa_futuro():
    hoy = pd.Timestamp("2020-06-30")
    d = pd.DataFrame({
        "PartyId": "A",
        "LoanDate": hoy + pd.to_timedelta([-91, -90, -1, 0, 1, 10], unit="D"),
    })
    d["LoanApplicationStartedDate"] = d["LoanDate"]
    d.loc[4, "LoanApplicationStartedDate"] = hoy + pd.Timedelta(hours=3)
    actividad = actividad_previa(d)
    assert np.isnan(actividad.loc[0, "dias_desde_ultimo"])
    assert actividad.loc[4].tolist() == [3, 2, 1]
    pd.testing.assert_series_equal(actividad.loc[4], actividad_previa(d.iloc[:5]).loc[4])
