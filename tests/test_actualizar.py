"""La actualización de la CMF se detiene rápido cuando reintentar no sirve y no arrastra a los bancos."""

from datetime import date

import pandas as pd
import pytest
from dsaplicado import cmf

from lab import actualizar, bancos


class ClienteFalso:
    """Responde a cada cuadro con la lista de resultados indicada: un DataFrame o un código HTTP."""

    respuestas: dict[str, list] = {}
    pedidos: list[str] = []

    def __init__(self, clave):
        pass

    def cuadro(self, tag, desde, hasta):
        ClienteFalso.pedidos.append(tag)
        respuesta = ClienteFalso.respuestas[tag].pop(0)
        if isinstance(respuesta, int):
            raise cmf.ErrorCMF(f"{cmf.MENSAJES_HTTP.get(respuesta, 'Error 500.')} Recurso: cuadros/data/{tag}/"
                               f"range/20240401/20241231")
        return respuesta


def _datos(tag: str) -> pd.DataFrame:
    return pd.DataFrame({"fecha": [pd.Timestamp(date.today().replace(day=1))], "codigo_serie": [tag],
                         "nombre": ["Sistema"], "valor": [1.0]})


@pytest.fixture
def cmf_falsa(tmp_path, monkeypatch):
    esperas = []
    monkeypatch.setattr(actualizar, "FUENTES", tmp_path)
    monkeypatch.setattr(bancos, "INICIO_CMF", f"{date.today().year}-01-01")
    monkeypatch.setattr(bancos, "CUADROS_CMF", {"a": "A", "b": "B", "c": "C", "d": "D"})
    monkeypatch.setattr(bancos, "CUADROS_LIQUIDEZ", {})
    monkeypatch.setattr(bancos, "CUADROS_SISTEMA", {})
    monkeypatch.setattr(cmf, "leer_clave", lambda raiz=None: "clave")
    monkeypatch.setattr(cmf, "ClienteCMF", ClienteFalso)
    monkeypatch.setattr(actualizar.time, "sleep", esperas.append)
    ClienteFalso.pedidos = []
    return esperas


def test_sin_clave_se_detiene_sin_consultar(monkeypatch, cmf_falsa):
    def sin_clave(raiz=None):
        raise cmf.ErrorCMF("No se encontró CMF_API_KEY en el entorno ni en el archivo .env.")

    monkeypatch.setattr(cmf, "leer_clave", sin_clave)
    with pytest.raises(actualizar.SinAccesoCMF, match="CMF_API_KEY"):
        actualizar.actualizar_cmf()
    assert ClienteFalso.pedidos == []


@pytest.mark.parametrize("codigo", [401, 429])
def test_clave_rechazada_o_cuota_agotada_se_detienen_sin_esperar(cmf_falsa, codigo):
    ClienteFalso.respuestas = {"A": [_datos("A")], "B": [codigo], "C": [_datos("C")], "D": [_datos("D")]}
    with pytest.raises(actualizar.SinAccesoCMF):
        actualizar.actualizar_cmf()
    assert ClienteFalso.pedidos == ["A", "B"] and cmf_falsa == []
    assert (actualizar.FUENTES / "cmf" / "a.csv").exists()  # lo descargado antes del error queda guardado


def test_sin_datos_no_se_reintenta_y_un_error_pasajero_si(cmf_falsa):
    # La fecha del recurso contiene «404»: un 500 no debe confundirse con «sin datos».
    ClienteFalso.respuestas = {"A": [404], "B": [500, _datos("B")], "C": [403], "D": [_datos("D")]}
    pendientes = actualizar.actualizar_cmf(espera=1.0)
    assert pendientes == [f"c {date.today().year}"]
    assert ClienteFalso.pedidos == ["A", "B", "B", "C", "D"] and cmf_falsa == [1.0]
    assert not (actualizar.FUENTES / "cmf" / "a.csv").exists() and (actualizar.FUENTES / "cmf" / "b.csv").exists()


def test_la_api_caida_detiene_la_actualizacion(cmf_falsa):
    ClienteFalso.respuestas = {t: [500, 500] for t in "ABCD"}
    with pytest.raises(actualizar.SinAccesoCMF, match="3 tramos seguidos"):
        actualizar.actualizar_cmf(reintentos=2, espera=1.0)
    assert ClienteFalso.pedidos == ["A", "A", "B", "B", "C", "C"]


def test_sin_cmf_igual_se_arma_el_panel_de_bancos(monkeypatch, capsys):
    llamados = []

    def cmf_caida(completo=False):
        raise actualizar.SinAccesoCMF("La clave no es válida o no fue enviada.")

    monkeypatch.setattr(actualizar, "actualizar_bancos", lambda completo=False: llamados.append("bancos"))
    monkeypatch.setattr(actualizar, "actualizar_cmf", cmf_caida)
    monkeypatch.setattr(actualizar, "armar_bancos", lambda: llamados.append("panel") or
                        pd.DataFrame({"variable": ["x"], "entidad": ["Z"]}))
    monkeypatch.setattr(actualizar, "escribir_metadatos", lambda: llamados.append("metadatos"))
    monkeypatch.setattr("sys.argv", ["actualizar", "--sin-mercado", "--bancos", "--cmf"])
    actualizar.main()
    assert llamados == ["bancos", "panel", "metadatos"]
    assert "CMF sin actualizar" in capsys.readouterr().err


def test_descargar_fred_omite_la_serie_que_falla_y_avisa(monkeypatch, capsys):
    import pandas as pd
    from dsaplicado import datos

    from lab import catalogo

    def cargar_falso(codigo, carpeta, actualizar=False):
        if codigo == "VIXCLS":
            raise datos.ErrorFRED("La API de FRED respondió 400 al pedir VIXCLS.")
        return pd.Series([4.3], index=pd.DatetimeIndex(["2026-12-17"], name="fecha"), name=codigo)

    monkeypatch.setattr(datos, "cargar_fred", cargar_falso)
    series = [s for s in catalogo.SERIES if s.fuente == "FRED" and s.codigo in ("DGS10", "VIXCLS")]
    tabla = actualizar.descargar_fred(series, date(2026, 12, 1))
    assert list(tabla.columns) == [s.id for s in series if s.codigo == "DGS10"]
    assert "VIXCLS" in capsys.readouterr().err
