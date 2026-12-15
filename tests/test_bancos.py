"""Flujos de 12 meses, indicadores derivados y total del sistema en el panel de bancos."""

import numpy as np
import pandas as pd
import pytest

from lab import bancos, datos


def acumulado_constante(meses: int = 30, flujo: float = 10.0) -> pd.DataFrame:
    """Resultado acumulado en el año de un banco que gana ``flujo`` cada mes."""
    indice = pd.date_range("2024-01-01", periods=meses, freq="MS")
    return pd.DataFrame({"A": flujo * indice.month.to_numpy()}, index=indice, dtype=float)


def test_desacumular_recupera_el_flujo_de_cada_mes():
    mensual = bancos.desacumular(acumulado_constante())
    assert (mensual["A"] == 10.0).all()


def test_flujo_de_12_meses_es_un_resultado_anual_en_cada_mes():
    anual = bancos.flujo_12_meses(acumulado_constante()).dropna()
    assert (anual["A"] == 120.0).all()
    assert anual.index[0] == pd.Timestamp("2024-12-01")


def test_promedio_ponderado_por_cartera():
    indice = pd.date_range("2024-01-01", periods=2, freq="MS")
    ratios = pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, np.nan]}, index=indice)
    pesos = pd.DataFrame({"A": [100.0, 100.0], "B": [300.0, 300.0]}, index=indice)
    sistema = bancos.promedio_ponderado(ratios, pesos)
    assert sistema.iloc[0] == pytest.approx((1 * 100 + 3 * 300) / 400)
    assert sistema.iloc[1] == pytest.approx(2.0)  # sin dato de B, solo pesa A


def test_codigo_de_institucion_de_la_cmf():
    assert bancos.institucion_cmf("CMF_CONT_MOR_90DMAS_CONSOL_COL_AGIFI_TENPOBANK_STO_RAZ_PORC_MONT") == "TENPOBANK"
    assert bancos.institucion_cmf("CMF_CONT_MOR_90DMAS_CONSOL_COL_STO_RAZ_PORC_MONT") is None


def test_indicadores_del_sistema_en_rangos_razonables():
    ultimo = {v: datos.serie_bancaria(v, bancos.SISTEMA).dropna().iloc[-1]
              for v in ("roe", "roa", "costo_riesgo", "eficiencia", "mora90", "solvencia")}
    assert 5 < ultimo["roe"] < 30
    assert 0.3 < ultimo["roa"] < 3
    assert 0.2 < ultimo["costo_riesgo"] < 4
    assert 30 < ultimo["eficiencia"] < 70
    assert 0.5 < ultimo["mora90"] < 6
    assert 10 < ultimo["solvencia"] < 25


def test_todas_las_variables_tienen_total_del_sistema():
    panel = datos.panel_bancos()
    con_sistema = panel.loc[panel["entidad"] == bancos.SISTEMA, "variable"].unique()
    faltan = set(panel["variable"].unique()) - set(con_sistema)
    assert not faltan, f"Variables sin total del sistema: {faltan}"
