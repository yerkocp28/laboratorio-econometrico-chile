"""Alineación al día de mercado, cambio de frecuencia, transformaciones y preparación de las series."""

import numpy as np
import pandas as pd
import pytest

from lab import datos
from lab.catalogo import POR_ID, Serie


def serie_diaria(n: int = 60, inicio: str = "2026-01-05") -> pd.Series:
    indice = pd.bdate_range(inicio, periods=n)
    return pd.Series(np.arange(1.0, n + 1), index=indice)


def test_alinear_fecha_cada_dato_en_el_dia_que_refleja():
    x = serie_diaria(5)
    alineada = datos.alinear(x, 1)
    # El dato publicado el martes (2) queda fechado el lunes.
    assert alineada.iloc[0] == 2.0
    assert alineada.index[0] == x.index[0]
    assert len(alineada) == len(x) - 1
    pd.testing.assert_series_equal(datos.alinear(x, 0), x)


def test_bajar_de_frecuencia_descarta_el_periodo_incompleto():
    x = serie_diaria(35, "2026-01-01")  # termina a mediados de febrero
    mensual = datos.a_frecuencia(x, "M")
    assert list(mensual.index) == [pd.Timestamp("2026-01-01")]
    assert mensual.iloc[0] == pytest.approx(x.loc["2026-01"].mean())
    fin_de_mes = datos.a_frecuencia(x, "M", "fin")
    assert fin_de_mes.iloc[0] == x.loc["2026-01"].iloc[-1]


def test_un_periodo_completo_no_se_descarta():
    x = serie_diaria(22, "2026-01-01")  # 1 al 30 de enero: termina en el último día hábil
    assert list(datos.a_frecuencia(x, "M").index) == [pd.Timestamp("2026-01-01")]


def test_transformaciones_y_unidades():
    tasa, precio = POR_ID["spc_10a"], POR_ID["dolar"]
    x = pd.Series([5.00, 5.10, 5.05])
    assert datos.transformar(x, tasa, "dif", "D").iloc[1] == pytest.approx(10.0)  # puntos base
    p = pd.Series([100.0, 110.0])
    assert datos.transformar(p, precio, "logret", "D").iloc[1] == pytest.approx(100 * np.log(1.1))
    assert datos.unidad_transformada(tasa, "dif") == "pb"
    assert datos.unidad_transformada(precio, "logret") == "%"
    assert datos.unidad_respuesta(tasa, "nivel") == (100.0, "pb")
    with pytest.raises(ValueError):
        datos.transformar(pd.Series([1.0, -1.0]), precio, "log", "D")


def test_modos_respetan_la_unidad_de_cada_serie():
    modos = datos.transformaciones_modo(["spc_10a", "dolar"], "cambios")
    assert modos == {"spc_10a": "dif", "dolar": "logret"}
    assert datos.transformaciones_modo(["spc_10a", "dolar"], "niveles") == {"spc_10a": "nivel", "dolar": "log"}


def test_preparar_cruza_fechas_y_transforma_despues():
    tabla = datos.preparar(["dolar", "spc_10a"], "D", {"dolar": "logret", "spc_10a": "dif"}, desde="2024-01-01",
                           hasta="2024-06-30")
    assert tabla.notna().all().all()
    assert tabla.index.min() >= pd.Timestamp("2024-01-01")
    # El primer cambio no se pierde: se calcula contra el día anterior al inicio.
    assert tabla.index[0] < pd.Timestamp("2024-01-05")


def test_preparar_rechaza_subir_de_frecuencia():
    with pytest.raises(ValueError, match="mensual"):
        datos.preparar(["imacec_de"], "D")


def test_series_por_banco_y_de_sesion():
    s = datos.meta("banco_mora90_consumo_BSAN")
    assert (s.codigo, s.entidad, s.panel) == ("mora90_consumo", "BSAN", "bancos")
    assert len(datos.nivel("banco_roe_BSAN")) > 100
    propia = Serie("csv_x", "Mi serie", "Sesión", "CSV", "x", "M", "precio", "sesion")
    valores = pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2024-01-01", periods=3, freq="MS"))
    extras = {"csv_x": (propia, valores)}
    assert datos.nivel("csv_x", extras).tolist() == [1.0, 2.0, 3.0]


def test_el_catalogo_tiene_datos_para_cada_serie():
    cobertura = datos.cobertura()
    sin_datos = cobertura.loc[cobertura["datos"] == 0, "id"].tolist()
    assert not sin_datos, f"Series del catálogo sin datos: {sin_datos}"
    assert len(cobertura) >= 140
