"""Volatilidad, correlación, VaR y VAR estructural con datos simulados: propiedades que deben cumplirse."""

import numpy as np
import pandas as pd
import pytest

from lab import correlacion as co
from lab import riesgo, svar
from lab import volatilidad as vo

VERDADEROS = {"mu": 0.0, "omega": 0.05, "alpha[1]": 0.08, "beta[1]": 0.88, "nu": 8.0}


@pytest.fixture(scope="module")
def simulada() -> pd.DataFrame:
    return vo.simular(4000, "garch", VERDADEROS, "t", semilla=3)


def test_el_garch_recupera_sus_parametros(simulada):
    tabla = vo.recuperar(simulada, "garch", VERDADEROS, "t")
    for nombre in ("alpha[1]", "beta[1]"):
        assert tabla.loc[nombre, "dentro de ±2 errores"] == "sí", tabla


def test_la_escala_no_cambia_alfa_ni_beta(simulada):
    x = simulada["datos"]
    normal = vo.ajustar(x, "garch")
    chica = vo.ajustar(x / 1000, "garch")
    assert chica.escala == 1000
    for nombre in ("alpha[1]", "beta[1]"):
        assert chica.parametros.loc[nombre, "coeficiente"] == pytest.approx(normal.parametros.loc[nombre, "coeficiente"],
                                                                            rel=1e-3)
    assert chica.sigma.iloc[-1] * 1000 == pytest.approx(normal.sigma.iloc[-1], rel=1e-3)


def test_ewma_coincide_con_dsaplicado(simulada):
    from dsaplicado.riesgo import volatilidad_ewma

    x = simulada["datos"]
    ajuste = vo.ajustar_ewma(x, 0.94)
    referencia = volatilidad_ewma(x, 0.94)
    np.testing.assert_allclose(ajuste.sigma.to_numpy()[1:], referencia.to_numpy()[1:], rtol=1e-12)


def test_curva_de_impacto_simetrica_en_el_garch_y_asimetrica_en_el_gjr(simulada):
    x = simulada["datos"]
    garch = vo.curva_impacto(vo.ajustar(x, "garch"), x)
    np.testing.assert_allclose(garch["volatilidad"].to_numpy(), garch["volatilidad"].to_numpy()[::-1], rtol=1e-10)
    gjr = vo.ajustar(x, "gjr")
    curva = vo.curva_impacto(gjr, x)
    assert (curva["volatilidad"].iloc[0] > curva["volatilidad"].iloc[-1]) == (gjr.parametros.loc["gamma[1]", "coeficiente"] > 0)


def test_el_pronostico_vuelve_al_largo_plazo(simulada):
    a = vo.ajustar(simulada["datos"], "garch")
    pronostico = vo.pronostico(a, 500)
    assert pronostico.iloc[-1] == pytest.approx(a.vol_largo_plazo, rel=0.02)


def test_fuera_de_muestra_no_mira_el_futuro(simulada):
    x = simulada["datos"]
    inicio = x.index[2500]
    base = vo.fuera_de_muestra(x, ["garch", "ewma"], inicio, "A")["sigmas"]
    alterada = x.copy()
    alterada.iloc[-1] = 50.0  # un dato extremo al final no puede cambiar los pronósticos anteriores
    otra = vo.fuera_de_muestra(alterada, ["garch", "ewma"], inicio, "A")["sigmas"]
    pd.testing.assert_frame_equal(base, otra)


def test_dcc_sin_dinamica_da_la_correlacion_de_la_muestra():
    generador = np.random.default_rng(0)
    z = generador.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], size=3000)
    x = pd.DataFrame(z, columns=["a", "b"], index=pd.bdate_range("2010-01-01", periods=3000))
    resultado = co.estimar(x, ["dcc", "ccc", "movil"], ventana=250)
    assert resultado["dcc"]["a"] < 0.03
    ultima = co.serie_par(resultado["correlaciones"]["ccc"], x.index, 0, 1).iloc[-1]
    assert ultima == pytest.approx(0.6, abs=0.05)


def test_var_historico_y_exposiciones_en_dolares():
    indice = pd.bdate_range("2015-01-01", periods=800)
    generador = np.random.default_rng(1)
    cambios = pd.DataFrame({"f": generador.standard_normal(800)}, index=indice)
    dolar = pd.Series(800.0, index=indice)
    w = riesgo.exposiciones_diarias(cambios, {"f": 2.0}, {"f": True}, dolar)
    assert w["f"].iloc[1:].eq(1600.0).all()
    res = riesgo.pronosticar(cambios, {"f": 1.0}, ["hs", "normal", "ewma"], 0.99, indice[300], ventana=250)
    tabla = riesgo.resumen(res)
    assert set(tabla.index) == {riesgo.METODOS[m] for m in ("hs", "normal", "ewma")}
    # Con datos normales e independientes, el VaR normal al 99% está cerca de 2,33.
    assert res["pronosticos"]["normal"]["var"].mean() == pytest.approx(2.33, abs=0.15)


def test_respuestas_normalizadas_al_tamano_del_shock():
    generador = np.random.default_rng(2)
    n = 400
    y = np.zeros((n, 2))
    for t in range(1, n):
        y[t] = 0.5 * y[t - 1] + generador.standard_normal(2) @ np.array([[1.0, 0.4], [0.0, 1.0]])
    res = svar.estimar(pd.DataFrame(y, columns=["a", "b"], index=pd.date_range("1990-01-01", periods=n, freq="MS")), 1)
    ident = svar.identificar_cholesky(res, 12, 0, repeticiones=50)
    r = svar.respuestas_choque(ident, variable=0, tamano=0.25)
    assert r["central"][0, 0] == pytest.approx(0.25)
    assert r["inferior"][0, 0] == pytest.approx(0.25) and r["superior"][0, 0] == pytest.approx(0.25)
    # La descomposición histórica suma lo observado menos la base.
    tabla = svar.historica_agrupada(res, ident, 1)
    observado = tabla.pop("observado menos base")
    np.testing.assert_allclose(tabla.sum(axis=1).to_numpy(), observado.to_numpy(), atol=1e-8)
