"""Catálogo de series del laboratorio: fuente, código, frecuencia, unidad y desfase de publicación.

Hay tres paneles en ``datos/``:

- ``diario``: mercado chileno y externo, una columna por serie y una fila por fecha publicada.
- ``mensual``: actividad, precios, empleo, expectativas y sector externo.
- ``bancos``: estados financieros por banco (Banco Central, con datos de la CMF) e indicadores de la
  base BEST de la CMF, en formato largo. El catálogo trae el total del sistema; cada banco se
  agrega desde la sección Datos.

La unidad decide qué transformaciones tienen sentido y en qué se miden los cambios:

- ``tasa``: tasa de interés en porcentaje. Sus cambios se miden en puntos base.
- ``pct``: razón en porcentaje, como la morosidad o el desempleo. Sus cambios, en puntos porcentuales.
- ``var``: una variación porcentual ya calculada, como el IPC mensual. Sus cambios, en puntos porcentuales.
- ``precio``, ``indice`` y ``monto``: niveles positivos. Sus cambios se miden como retornos logarítmicos en %.
- ``flujo`` y ``otro``: niveles que pueden ser negativos, como un resultado de 12 meses. Sus cambios, en su unidad.

``desfase`` son los días hábiles que la serie llega atrasada respecto del día de mercado que
refleja. El dólar observado que el Banco Central publica un día es el promedio del día hábil
anterior, y el cobre de la Bolsa de Metales de Londres se registra dos días hábiles después.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from cuantbanca import datos as cd

NOMBRES_PLAZO = {
    "1m": "1 mes", "3m": "3 meses", "6m": "6 meses", "90d": "90 días", "180d": "180 días", "360d": "360 días",
    "1a": "1 año", "2a": "2 años", "3a": "3 años", "4a": "4 años", "5a": "5 años", "7a": "7 años", "10a": "10 años",
    "20a": "20 años", "30a": "30 años",
}

UNIDADES = {
    "tasa": "% anual",
    "pct": "%",
    "var": "%",
    "precio": "precio",
    "indice": "índice",
    "monto": "millones de pesos",
    "flujo": "millones de pesos en 12 meses",
    "otro": "nivel",
}
NIVELES_POSITIVOS = {"precio", "indice", "monto"}


@dataclass(frozen=True)
class Serie:
    id: str
    nombre: str
    grupo: str
    fuente: str  # "BCCh", "FRED", "CMF" o "BCCh (CMF)"
    codigo: str
    frecuencia: str  # "D" diaria, "M" mensual, "T" trimestral, "A" anual
    unidad: str
    panel: str = "diario"  # "diario", "mensual", "bancos" o "sesion"
    desfase: int = 0
    nota: str = ""
    entidad: str | None = None  # solo para el panel de bancos
    etiquetas: tuple[str, ...] = field(default_factory=tuple)

    @property
    def positiva(self) -> bool:
        return self.unidad in NIVELES_POSITIVOS


def _por_plazo(codigos: dict[str, str], prefijo: str, nombre: str, grupo: str, fuente: str = "BCCh") -> list[Serie]:
    return [Serie(f"{prefijo}_{plazo}", f"{nombre} {NOMBRES_PLAZO[plazo]}", grupo, fuente, codigo, "D", "tasa")
            for codigo, plazo in codigos.items()]


DIARIAS: list[Serie] = [
    Serie("tpm", "TPM", "Política monetaria", "BCCh", "F022.TPM.TIN.D001.NO.Z.D", "D", "tasa",
          nota="Escalonada: cambia solo en las reuniones. No sirve para modelos de volatilidad diaria."),
    Serie("tib", "Tasa interbancaria", "Política monetaria", "BCCh", "F022.TIB.TIP.D001.NO.Z.D", "D", "tasa"),
    *_por_plazo(cd.SWAP_PESOS, "spc", "Swap cámara", "Swap cámara en pesos"),
    *_por_plazo(cd.SWAP_UF, "spcuf", "Swap cámara UF", "Swap cámara en UF"),
    *_por_plazo(cd.BONOS_PESOS, "bcp", "Bono en pesos", "Bonos del BCCh y la Tesorería"),
    *_por_plazo(cd.BONOS_UF, "bcu", "Bono en UF", "Bonos del BCCh y la Tesorería"),
    Serie("ci_1en1", "Compensación inflacionaria 1 año en 1", "Compensación inflacionaria", "BCCh",
          "F022.SWFW.TAS.E1X1.Z.Z.D", "D", "tasa"),
    Serie("ci_3en2", "Compensación inflacionaria 3 años en 2", "Compensación inflacionaria", "BCCh",
          "F022.SWFW.TAS.E3X2.Z.Z.D", "D", "tasa"),
    Serie("ci_5en5", "Compensación inflacionaria 5 años en 5", "Compensación inflacionaria", "BCCh",
          "F022.SWFW.TAS.E5X5.Z.Z.D", "D", "tasa"),
    Serie("dolar", "Dólar observado", "Monedas", "BCCh", "F073.TCO.PRE.Z.D", "D", "precio", desfase=1,
          nota="Promedio de las operaciones del día hábil anterior al de publicación."),
    Serie("euro", "Euro", "Monedas", "BCCh", "F072.CLP.EUR.N.O.D", "D", "precio", desfase=1,
          nota="Pesos por euro, calculado con el dólar observado: llega con su mismo desfase."),
    Serie("libra", "Libra esterlina", "Monedas", "BCCh", "F072.CLP.GBP.N.O.D", "D", "precio", desfase=1),
    Serie("yen", "Yen", "Monedas", "BCCh", "F072.CLP.JPY.N.O.D", "D", "precio", desfase=1),
    Serie("yuan", "Yuan", "Monedas", "BCCh", "F072.CLP.CNY.N.O.D", "D", "precio", desfase=1),
    Serie("real", "Real brasileño", "Monedas", "BCCh", "F072.CLP.BRL.N.O.D", "D", "precio", desfase=1),
    Serie("peso_mx", "Peso mexicano", "Monedas", "BCCh", "F072.CLP.MXN.N.O.D", "D", "precio", desfase=1),
    Serie("tcm", "Tipo de cambio multilateral", "Monedas", "BCCh", "F073.TCM.IND.199502.D", "D", "indice", desfase=1),
    Serie("uf", "UF", "Monedas", "BCCh", "F073.UFF.PRE.Z.D", "D", "precio",
          nota="Se calcula con el IPC del mes anterior: es determinística, no tiene volatilidad de mercado."),
    Serie("cobre", "Cobre, US$ por libra", "Materias primas", "BCCh", "F019.PPB.PRE.100.D", "D", "precio", desfase=2,
          nota="Bolsa de Metales de Londres, registrada dos días hábiles después."),
    Serie("wti", "Petróleo WTI, US$ por barril", "Materias primas", "BCCh", "F019.PPB.PRE.41B.D", "D", "precio"),
    Serie("oro", "Oro, US$ por onza", "Materias primas", "BCCh", "F019.PPB.PRE.44.D", "D", "precio", desfase=1,
          nota="Llega un día hábil después: su correlación con el dólar global es máxima con un día de rezago."),
    Serie("plata", "Plata, US$ por onza", "Materias primas", "BCCh", "F019.PPB.PRE.45.D", "D", "precio", desfase=1,
          nota="Llega un día hábil después, como el oro."),
    Serie("litio", "Litio, US$ por kilo", "Materias primas", "BCCh", "F019.PPB.PRE.37.D", "D", "precio",
          nota="Publicación irregular: conviene usarla en frecuencia semanal o mensual."),
    Serie("fed", "Tasa de la Fed, límite superior", "Tasas de política externas", "BCCh", "F019.TPM.TIN.10.D", "D", "tasa"),
    Serie("bce", "Tasa del Banco Central Europeo", "Tasas de política externas", "BCCh", "F019.TPM.TIN.20.D", "D", "tasa"),
    Serie("selic", "Tasa de política de Brasil", "Tasas de política externas", "BCCh", "F019.TPM.TIN.BRA.D", "D", "tasa"),
    *_por_plazo(cd.TESORO_EEUU, "ust", "Tesoro EE.UU.", "Tesoro de EE.UU.", fuente="FRED"),
    Serie("vix", "VIX, volatilidad implícita del S&P 500", "Mercados globales", "FRED", "VIXCLS", "D", "indice"),
    Serie("dolar_global", "Dólar global, índice amplio", "Mercados globales", "FRED", "DTWEXBGS", "D", "indice"),
]

MENSUALES: list[Serie] = [
    Serie("imacec", "Imacec", "Actividad", "BCCh", "F032.IMC.IND.Z.Z.EP18.Z.Z.0.M", "M", "indice", "mensual",
          nota="Serie original, con estacionalidad: usa la variación en 12 meses."),
    Serie("imacec_de", "Imacec desestacionalizado", "Actividad", "BCCh", "F032.IMC.IND.Z.Z.EP18.Z.Z.1.M", "M", "indice",
          "mensual"),
    Serie("imacec_nm_de", "Imacec no minero desestacionalizado", "Actividad", "BCCh", "F032.IMC.IND.Z.Z.EP18.N03.Z.1.M",
          "M", "indice", "mensual"),
    Serie("imacec_m_de", "Imacec minero desestacionalizado", "Actividad", "BCCh", "F032.IMC.IND.Z.Z.EP18.03.Z.1.M", "M",
          "indice", "mensual"),
    Serie("ipc", "IPC, índice", "Precios", "BCCh", "G073.IPC.IND.2023.M", "M", "indice", "mensual"),
    Serie("ipc_mensual", "IPC, variación mensual", "Precios", "BCCh", "G073.IPC.VAR.2023.M", "M", "var", "mensual"),
    Serie("ipc_anual", "IPC, variación en 12 meses", "Precios", "BCCh", "G073.IPC.V12.2023.M", "M", "pct", "mensual"),
    Serie("ipcsv_anual", "IPC sin volátiles, variación en 12 meses", "Precios", "BCCh", "G073.IPCSV.V12.2023.M", "M",
          "pct", "mensual"),
    Serie("eee_ipc_11m", "Inflación esperada en 11 meses (EEE)", "Expectativas", "BCCh", "F089.IPC.V12.14.M", "M", "pct",
          "mensual"),
    Serie("eee_ipc_23m", "Inflación esperada en 23 meses (EEE)", "Expectativas", "BCCh", "F089.IPC.V12.15.M", "M", "pct",
          "mensual"),
    Serie("eee_tpm", "TPM esperada en la próxima reunión (EEE)", "Expectativas", "BCCh", "F089.TPM.TAS.11.M", "M", "tasa",
          "mensual"),
    Serie("eee_imacec", "Imacec esperado del mes (EEE)", "Expectativas", "BCCh", "F089.IMC.V12.10.M", "M", "pct",
          "mensual"),
    Serie("eof_tpm_12m", "TPM esperada en 12 meses (EOF)", "Expectativas", "BCCh", "F089.EOF.TPM.12MS.D", "M", "tasa",
          "mensual", nota="Encuesta quincenal: se usa el último dato de cada mes."),
    Serie("eof_tpm_24m", "TPM esperada en 24 meses (EOF)", "Expectativas", "BCCh", "F089.EOF.TPM.24MS.D", "M", "tasa",
          "mensual", nota="Encuesta quincenal: se usa el último dato de cada mes."),
    Serie("desempleo", "Tasa de desempleo, desestacionalizada", "Mercado laboral", "BCCh", "F049.DES.TAS.INE.10.M", "M",
          "pct", "mensual"),
    Serie("tcr", "Tipo de cambio real", "Sector externo", "BCCh", "F073.TCR.IND.199101.M", "M", "indice", "mensual"),
    Serie("cobre_mensual", "Cobre, promedio mensual", "Sector externo", "BCCh", "F019.PPB.PRE.40.M", "M", "precio",
          "mensual"),
]

# Códigos que se descargan como diarios y se guardan en el panel mensual con el último dato del mes.
MENSUALES_DESDE_DIARIO = {"eof_tpm_12m", "eof_tpm_24m"}


def series_bancarias() -> list[Serie]:
    """Indicadores del sistema bancario: el catálogo trae el total; cada banco se agrega en la sección Datos.

    Solo entran las variables que tienen datos en el panel: un cuadro de la CMF que aún no se descarga no
    aparece vacío en los selectores.
    """
    from pathlib import Path

    import pandas as pd

    from lab import bancos

    ruta = Path(__file__).resolve().parents[1] / "datos" / "bancos.csv.gz"
    disponibles = None
    if ruta.exists():
        panel = pd.read_csv(ruta, usecols=["entidad", "variable"], dtype=str)
        disponibles = set(panel.loc[panel["entidad"] == bancos.SISTEMA, "variable"])
    return [bancos.serie_bancaria(v, bancos.SISTEMA) for v in bancos.VARIABLES_SISTEMA
            if disponibles is None or v in disponibles]


def catalogo() -> list[Serie]:
    return [*DIARIAS, *MENSUALES, *series_bancarias()]


SERIES: list[Serie] = catalogo()
POR_ID: dict[str, Serie] = {s.id: s for s in SERIES}
GRUPOS: list[str] = list(dict.fromkeys(s.grupo for s in SERIES))


def opciones(series: list[Serie] | None = None, frecuencias: set[str] | None = None) -> dict[str, dict[str, str]]:
    """Opciones agrupadas para un selector: {grupo: {id: nombre}}."""
    agrupado: dict[str, dict[str, str]] = {}
    for s in series if series is not None else SERIES:
        if frecuencias and s.frecuencia not in frecuencias:
            continue
        agrupado.setdefault(s.grupo, {})[s.id] = s.nombre
    return agrupado
