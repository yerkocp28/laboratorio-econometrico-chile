"""El explorador lee CSV en formatos chileno y estadounidense, limpia los nombres y respeta los topes diarios."""

import json
import re
from datetime import date

import pandas as pd
import pytest
from dsaplicado import bcch

from lab import explorador


@pytest.mark.parametrize("texto, esperado", [
    ("fecha;a\n31-01-2024;1.234,5\n29-02-2024;2.345,6\n", [1234.5, 2345.6]),          # chileno, con miles
    ('fecha,a\n2024-01-31,"1,234.5"\n2024-02-29,"2,000.25"\n', [1234.5, 2000.25]),    # estadounidense, con miles
    ("fecha;a\n31-01-2024;1.234.567\n29-02-2024;950\n", [1234567.0, 950.0]),           # enteros con puntos de miles
    ("fecha;a\n31-01-2024;1,5\n29-02-2024;1.234,5\n", [1.5, 1234.5]),                 # unos valores con miles y otros no
    ("fecha;a\n31-01-2024;1.5\n29-02-2024;2.25\n", [1.5, 2.25]),                       # punto decimal con punto y coma
    ("fecha;a\n31-01-2024;5,2%\n29-02-2024;$ 1.000,0\n", [5.2, 1000.0]),              # símbolos
    ("fecha\ta\n2024-01-31\t1,5\n2024-02-29\t2,5\n", [1.5, 2.5]),                      # tabulación: coma decimal
])
def test_lee_numeros_con_separador_de_miles(texto, esperado):
    tabla = explorador.leer_csv(texto.encode())
    assert tabla["a"].tolist() == pytest.approx(esperado)


def test_los_nombres_de_la_sesion_no_inyectan_html():
    nombre = '<img src=x onerror="alert(1)"> tasa'
    serie = explorador.serie_de_sesion(explorador.id_seguro("csv", "mi archivo", nombre), nombre, "CSV", nombre,
                                       "tasa", "M")
    assert not set("<>\"'`") & set(serie.nombre + serie.codigo)
    assert serie.nombre.endswith("tasa")
    assert re.fullmatch(r"csv_mi_archivo_[\w.-]+_tasa", serie.id)


def test_las_descargas_del_banco_central_tienen_tope_diario(tmp_path, monkeypatch):
    pedidas = []

    class ClienteFalso:
        def __init__(self, token, **opciones):
            pass

        def serie(self, codigo, inicio, fin):
            pedidas.append(codigo)
            return pd.Series([1.0, 2.0], index=pd.to_datetime(["2024-01-31", "2024-02-29"]))

    monkeypatch.setattr(explorador, "carpeta_demanda", lambda: tmp_path)
    monkeypatch.setattr(explorador, "CUOTA_BCCH", 2)
    monkeypatch.setattr(bcch, "leer_token", lambda raiz=None: "token")
    monkeypatch.setattr(bcch, "ClienteBCCh", ClienteFalso)
    # Un registro de otro día no cuenta.
    (tmp_path / "cuota.json").write_text(json.dumps({"fecha": "2000-01-01", "BCCh": 99}), encoding="utf-8")
    explorador.descargar_bcch("A")
    explorador.descargar_bcch("A")  # la segunda vez sale de la caché y no gasta cupo
    explorador.descargar_bcch("B")
    with pytest.raises(ValueError, match="tope de 2 descargas"):
        explorador.descargar_bcch("C")
    assert pedidas == ["A", "B"] and explorador.consultas_hoy("BCCh") == 2
    assert explorador.consultas_hoy("CMF") == 0
    assert json.loads((tmp_path / "cuota.json").read_text(encoding="utf-8"))["fecha"] == date.today().isoformat()
