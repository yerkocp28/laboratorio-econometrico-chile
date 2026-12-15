"""La aplicación carga, no repite ids y cada sección estima con sus valores por defecto."""

import re
from collections import Counter
from datetime import date

import pandas as pd
import pytest

from lab import datos, explorador, tareas

HOY = date.today()


def test_la_aplicacion_carga_sin_ids_repetidos():
    import app

    html = str(app.app_ui)
    ids = Counter(re.findall(r'\sid="([^"]+)"', html))
    repetidos = [i for i, n in ids.items() if n > 1 and not i.startswith(("g", "lb-"))]
    assert not repetidos, f"ids repetidos: {repetidos}"


@pytest.mark.parametrize("modelo", [["garch", "gjr", "egarch", "ewma"]])
def test_volatilidad_por_defecto(modelo):
    p = dict(serie="dolar", frecuencia="D", transformacion="logret", desde=date(2018, 1, 1), hasta=HOY, alinear=True,
             agregacion="promedio", modelos=modelo, p=1, q=1, dist="t", media="Constant", lam=0.94,
             estimar_lambda=False, horizonte=20)
    r = tareas.volatilidad(p, {})
    assert set(r["ajustes"]) == set(modelo)
    assert len(r["lectura"]) >= 3


def test_correlacion_var_estructural_y_cointegracion_por_defecto():
    ids = ["dolar", "cobre", "spc_10a"]
    cor = tareas.correlacion(dict(series=ids, frecuencia="D", transformaciones=datos.transformaciones_modo(ids, "cambios"),
                                  desde=date(2018, 1, 1), hasta=HOY, alinear=True, agregacion="promedio",
                                  metodos=["movil", "ewma", "dcc"], ventana=250, lam=0.94, marginal="garch",
                                  dist="t"), {})
    assert "alineacion" in cor and len(cor["tabla"]) == 3
    ids = ["banca_mora90", "imacec_de", "tpm"]
    sv = tareas.var_estructural(dict(series=ids, frecuencia="M", transformaciones=datos.transformaciones_modo(ids, "niveles"),
                                     desde=date(2022, 1, 1), hasta=HOY, alinear=False, agregacion="promedio", rezagos=1,
                                     tendencia="c", esquema="signos", choque=2, signos={2: 1}, horizonte_signos=0,
                                     bloque=None, aceptadas=200, variable_norm=None, tamano=None, horizonte=12,
                                     repeticiones=0, confianza=0.68), {})
    assert sv["ident"].esquema == "signos" and sv["fevd"].shape[0] == 13
    ids = ["spc_2a", "spc_10a"]
    coi = tareas.cointegracion(dict(series=ids, frecuencia="M", transformaciones={}, desde=date(2010, 1, 1), hasta=HOY,
                                    alinear=False, agregacion="promedio", k_ar_diff=1, muestra_propia=False,
                                    rango_elegido="auto", inicio=date(2018, 1, 1), horizonte=6, rango=None), {})
    assert "tabla" in coi


@pytest.mark.parametrize("factores", [["dolar", "spc_10a"], ["spc_10a", "ust_10a"]])
def test_el_codigo_del_var_reproduce_la_estimacion(factores):
    """También cuando una exposición está en US$ y el dólar no es un factor de la cartera."""
    from lab import codigo, riesgo

    exposiciones = {"dolar": 0.1, "spc_10a": -40.0, "ust_10a": -0.0425}
    en_dolares = {f: f != "spc_10a" for f in factores}
    p = dict(series=factores, transformaciones=datos.transformaciones_modo(factores, "cambios"),
             desde=date(2021, 1, 1), hasta=date(2026, 12, 11), alinear=True,
             exposiciones={f: exposiciones[f] for f in factores}, en_dolares=en_dolares, metodos=["hs", "normal"],
             nivel=0.99, inicio=date(2024, 1, 1), ventana=250, lam=0.94, cada="A", dolar="dolar")
    esperado = tareas.var(p, {})["tabla"]
    espacio = {}
    exec(codigo.riesgo(p), espacio)  # noqa: S102 - código generado por el propio laboratorio
    pd.testing.assert_frame_equal(riesgo.resumen(espacio["resultado"]), esperado)


def test_explorador_busca_sin_tildes_y_lee_csv():
    if explorador.catalogo_bcch().empty:
        pytest.skip("Sin catálogo del Banco Central en datos/.")
    resultados = explorador.buscar("tasa desocupacion", "BCCh", "M")
    assert len(resultados) and resultados["nombre"].str.contains("desocupaci", case=False).all()
    texto = "fecha;serie A;serie B\n31-01-2024;1,5;10\n29-02-2024;1,7;11\n31-03-2024;1,6;\n".encode()
    tabla = explorador.leer_csv(texto)
    assert list(tabla.columns) == ["serie A", "serie B"]
    assert tabla["serie A"].iloc[1] == 1.7
    assert explorador.inferir_frecuencia(tabla["serie A"]) == "M"
    assert explorador.inferir_unidad("Tasa de colocación", pd.Series([1.0])) == "tasa"


def test_las_descargas_usan_la_carpeta_temporal_si_datos_es_de_solo_lectura(tmp_path, monkeypatch):
    archivo = tmp_path / "no_es_carpeta"
    archivo.write_text("x")
    monkeypatch.setattr(explorador, "DEMANDA", archivo / "demanda")  # no se puede crear dentro de un archivo
    explorador.carpeta_demanda.cache_clear()
    try:
        carpeta = explorador.carpeta_demanda()
        assert carpeta.name == "laboratorio_econometrico" and carpeta.exists()
    finally:
        explorador.carpeta_demanda.cache_clear()
