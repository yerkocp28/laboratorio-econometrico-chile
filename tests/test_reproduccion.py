"""El laboratorio reproduce los resultados publicados en finanzas-cuantitativas-banca (proyecto 04).

Las fechas de corte están fijas para que la actualización diaria de los datos no cambie los
números. Si una prueba falla después de actualizar, revisa primero si el Banco Central revisó
la historia de alguna serie.

La actualización automática de los datos no corre estas pruebas (``-m "not reproduccion"``):
una revisión histórica no debe frenar los datos nuevos. Sí corren en cada push.
"""

from datetime import date

import pandas as pd
import pytest

from lab import cointegracion as ci
from lab import datos, riesgo, svar

pytestmark = pytest.mark.reproduccion

FIN_VAR = date(2026, 12, 11)
FIN_MENSUAL = date(2026, 11, 30)


@pytest.fixture(scope="module")
def backtest() -> pd.DataFrame:
    """VaR al 99% de la cartera del notebook 04/03: forward de dólar, swap a 10 años y Tesoro a 10 años."""
    ids = ["dolar", "cobre", "spc_10a", "ust_10a"]
    cambios = datos.preparar(ids, "D", datos.transformaciones_modo(ids, "cambios"), hasta=FIN_VAR)
    niveles = datos.preparar(ids, "D", {}, hasta=FIN_VAR)
    factores = ["dolar", "spc_10a", "ust_10a"]
    cortes = list(pd.date_range("2014-12-31", "2025-12-31", freq="YE"))
    res = riesgo.pronosticar(cambios[factores], {"dolar": 0.1, "spc_10a": -40.0, "ust_10a": -0.0425},
                             ["hs", "ewma", "dcc"], 0.99, ventana=250, lam=0.94,
                             en_dolares={"dolar": True, "ust_10a": True}, dolar=niveles["dolar"], cortes=cortes)
    return riesgo.resumen(res)


def test_backtesting_del_var_como_en_el_notebook(backtest):
    assert backtest.loc["DCC-GARCH", "excepciones"] == 37
    assert backtest.loc["Simulación histórica", "excepciones"] == 49
    assert backtest.loc["EWMA (RiskMetrics)", "excepciones"] == 48
    assert backtest.loc["DCC-GARCH", "esperadas"] == pytest.approx(28.8, abs=0.5)
    assert backtest.loc["DCC-GARCH", "p-valor Kupiec"] > 0.05 > backtest.loc["Simulación histórica", "p-valor Kupiec"]


@pytest.fixture(scope="module")
def var_mensual():
    ids = ["ust_10a", "cobre_mensual", "tpm", "spc_2a", "spc_10a", "dolar"]
    d = datos.preparar(ids, "M", datos.transformaciones_modo(ids, "niveles"), "2010-01-01", FIN_MENSUAL,
                       alinear_dias=False)
    return svar.estimar(d, 2, "ct")


def test_shock_de_tpm_como_en_el_notebook(var_mensual):
    ident = svar.identificar_cholesky(var_mensual, 36, 2)
    r = svar.respuestas_choque(ident, variable=2, tamano=0.25)
    spc2 = 100 * r["central"][:, 3]
    assert spc2[0] == pytest.approx(11, abs=0.6)
    assert spc2[3] == pytest.approx(27, abs=0.6)
    fevd = svar.descomposicion_varianza(ident)
    assert fevd[0, 4, 0] == pytest.approx(0.40, abs=0.02)  # el Tesoro explica 40% de la sorpresa del swap a 10 años
    assert fevd[24, 5, 1] == pytest.approx(0.60, abs=0.02)  # el cobre, 60% de la incertidumbre del dólar a dos años


def test_cointegracion_de_la_curva_como_en_el_notebook():
    d = datos.preparar(["tpm", "spc_2a", "spc_10a"], "M", {}, "2010-01-01", FIN_MENSUAL, alinear_dias=False)
    johansen, tabla = ci.prueba_rango(d, 1, muestra_propia=True)
    assert ci.rango_sugerido(tabla) == 2
    beta = ci.relaciones(johansen, 2)
    assert -1 / beta.loc["spc_10a", "relación 1"] == pytest.approx(0.43, abs=0.01)
    assert ci.prueba_spreads(johansen, 2)["p-valor"] < 0.05
    vecm = ci.estimar_vecm(d, 1, 2)
    assert vecm.alpha[0, 1] == pytest.approx(0.375, abs=0.005)  # la TPM corrige hacia lo que anticipa el swap a 2 años
