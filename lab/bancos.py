"""Datos por banco: estados financieros del Banco Central (con datos de la CMF) e indicadores de la CMF.

El Banco Central publica en su Base de Datos Estadísticos los estados financieros mensuales de cada
banco, desde 2008, en códigos ``F022.<partida>.STO.Z.<banco>.CLP.M``. Los saldos son de fin de mes y
los resultados vienen acumulados en el año calendario: aquí se convierten en flujos de 12 meses.

La CMF publica en su base BEST indicadores que la base del Banco Central no tiene: solvencia de
Basilea III, morosidad de 90 días o más, cartera deteriorada y provisiones, por cartera, desde fines
de 2021. Su API permite 100 consultas al día, así que los cuadros se guardan en caché.

El panel de bancos tiene formato largo: fecha, entidad, variable y valor.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

SISTEMA = "Z"


@dataclass(frozen=True)
class Partida:
    codigo: str
    nombre: str
    grupo: str
    unidad: str  # "MM$", "MMM$" o "MMUS$"
    flujo: bool = False  # resultado acumulado en el año, no saldo


PARTIDAS = [
    Partida("TAC", "Activos totales", "balance", "MM$"),
    Partida("TPA", "Pasivos totales", "balance", "MM$"),
    Partida("TPAT", "Patrimonio", "balance", "MM$"),
    Partida("COL", "Colocaciones", "balance", "MM$"),
    Partida("DTO", "Depósitos totales", "balance", "MM$"),
    Partida("OCB", "Obligaciones con bancos", "balance", "MM$"),
    Partida("IFD", "Instrumentos de deuda (inversiones)", "balance", "MM$"),
    Partida("IFDE", "Instrumentos de deuda emitidos", "balance", "MM$"),
    Partida("IFCR", "Instrumentos de capital regulatorio emitidos", "balance", "MM$"),
    Partida("MIR", "Margen de intereses y reajustes", "resultados", "MM$", True),
    Partida("INC", "Comisiones netas", "resultados", "MM$", True),
    Partida("RFN", "Resultado financiero neto", "resultados", "MM$", True),
    Partida("OIN", "Otros ingresos", "resultados", "MM$", True),
    Partida("IOP", "Ingresos operacionales", "resultados", "MM$", True),
    Partida("TGO", "Gastos operacionales", "resultados", "MM$", True),
    Partida("ROPC", "Resultado operacional antes de pérdidas crediticias", "resultados", "MM$", True),
    Partida("GPCR", "Gasto por pérdidas crediticias", "resultados", "MM$", True),
    Partida("ROAI", "Resultado operacional", "resultados", "MM$", True),
    Partida("REC", "Resultado del ejercicio", "resultados", "MM$", True),
    Partida("RAP", "Resultado atribuible a los propietarios", "resultados", "MM$", True),
    Partida("CTOBI", "Colocaciones totales por tipo de deudor", "colocaciones", "MMM$"),
    Partida("COMBI", "Colocaciones comerciales", "colocaciones", "MMM$"),
    Partida("CEMP", "Colocaciones a empresas", "colocaciones", "MMM$"),
    Partida("CMXBI", "Colocaciones de comercio exterior", "colocaciones", "MMM$"),
    Partida("CONBI", "Colocaciones de consumo", "colocaciones", "MMM$"),
    Partida("VIVBI", "Colocaciones de vivienda", "colocaciones", "MMM$"),
    Partida("DEP1", "Depósitos y captaciones en pesos", "captaciones", "MMM$"),
    Partida("DEPOV1", "Depósitos a la vista en pesos", "captaciones", "MMM$"),
    Partida("DEPOC1", "Depósitos a plazo en pesos", "captaciones", "MMM$"),
    Partida("DEPMN1", "Depósitos en moneda nacional", "captaciones", "MMM$"),
    Partida("DEP2", "Depósitos y captaciones en moneda extranjera", "captaciones", "MMUS$"),
    Partida("DEV2", "Depósitos a la vista en moneda extranjera", "captaciones", "MMUS$"),
    Partida("DPZ2", "Depósitos a plazo en moneda extranjera", "captaciones", "MMUS$"),
    Partida("DOL1", "Letras de crédito", "captaciones", "MMM$"),
    Partida("DVR1", "Ventas con pacto de retrocompra", "captaciones", "MMM$"),
    Partida("TIFN1", "Inversiones en moneda nacional", "inversiones", "MMM$"),
    Partida("TIFE2", "Inversiones en moneda extranjera", "inversiones", "MM$"),
    Partida("DBC1", "Documentos del Banco Central", "inversiones", "MMM$"),
    Partida("DTGR1", "Documentos de la Tesorería", "inversiones", "MMM$"),
    Partida("DIFP1", "Documentos de otras instituciones financieras", "inversiones", "MMM$"),
    Partida("DOIN1", "Otras inversiones en moneda nacional", "inversiones", "MMM$"),
    Partida("IFE2", "Inversiones en el exterior", "inversiones", "MM$"),
]
POR_PARTIDA = {p.codigo: p for p in PARTIDAS}
FACTOR_A_MM = {"MM$": 1.0, "MMM$": 1_000.0}


@dataclass(frozen=True)
class Banco:
    codigo: str  # código del Banco Central
    nombre: str
    best: str | None = None  # código de la institución en la base BEST de la CMF
    vigente: bool = True


BANCOS = [
    Banco("BDCH", "Banco de Chile", "BCHI"),
    Banco("BSAN", "Santander", "BSANT"),
    Banco("BEST", "BancoEstado", "BECH"),
    Banco("BBCI", "BCI", "BCI"),
    Banco("BIYC", "Itaú", "BITAUCORP"),
    Banco("BSCO", "Scotiabank", "BSCOT"),
    Banco("BBIC", "Bice", "BICE"),
    Banco("BSEC", "Security", "BSEC"),
    Banco("BCON", "Consorcio", "BCON"),
    Banco("BINT", "Internacional", "BINTE"),
    Banco("BFAL", "Falabella", "BFALA"),
    Banco("BRIP", "Ripley", "BRIPL"),
    Banco("BTAN", "Tanner", "TANNERBD"),
    Banco("BTPO", "Tenpo", "TENPOBANK"),
    Banco("BBTG", "BTG Pactual", "BBTGP"),
    Banco("BHS", "HSBC", "HSBC"),
    Banco("BJPM", "JP Morgan", "JPMGC"),
    Banco("BCHI", "Bank of China", "BKCH"),
    Banco("BCC", "China Construction Bank", "CHCONBANK"),
    Banco("BCOR", "Corpbanca", "BCORP", False),
    Banco("BBVA", "BBVA", "BBVA", False),
    Banco("BPEN", "Penta", "BPENTA", False),
    Banco("BPAR", "Paris", "BPARI", False),
    Banco("BRAB", "Rabobank", "RBANK", False),
    Banco("BBR", "Do Brasil", "BBRA", False),
    Banco("BNAR", "Nación Argentina", "BNARG", False),
    Banco("BDE", "Deutsche Bank", None, False),
    Banco("BDNB", "DnB NOR", None, False),
    Banco("BTOK", "Tokyo-Mitsubishi", None, False),
    Banco("BSUD", "Sudamericano", None, False),
]
POR_BANCO = {b.codigo: b for b in BANCOS}
NOMBRE_ENTIDAD = {SISTEMA: "Sistema bancario", **{b.codigo: b.nombre for b in BANCOS}}

# Cuadros por banco de la base BEST de la CMF.
CUADROS_CMF = {
    "solvencia": "CMF_BCOS_IND_BASILEA3_PATEFE_APR_AGIFI_STO_RAZ_PORC_MONT",
    "capital_basico": "CMF_BCOS_IND_BASILEA3_CAPBAS_APR_AGIFI_STO_RAZ_PORC_MONT",
    "capital_nivel1": "CMF_BCOS_IND_BASILEA3_CAPN1_APR_AGIFI_STO_RAZ_PORC_MONT",
    "mora90": "CMF_CONT_MOR_90DMAS_CONSOL_COL_AGIFI_STO_RAZ_PORC_MONT",
    "mora90_comercial": "CMF_CONT_MOR_90DMAS_CONSOL_CCO_AGIFI_STO_RAZ_PORC_MONT",
    "mora90_consumo": "CMF_CONT_MOR_90DMAS_CONSOL_CCS_AGIFI_STO_RAZ_PORC_MONT",
    "mora90_vivienda": "CMF_CONT_MOR_90DMAS_CONSOL_CHV_AGIFI_STO_RAZ_PORC_MONT",
    "deteriorada": "CMF_CONT_CARDETER_CONSOL_CCA_AGIFI_STO_RAZ_PORC_MONT",
    "deteriorada_comercial": "CMF_CONT_CARDETER_CONSOL_CCO_AGIFI_STO_RAZ_PORC_MONT",
    "deteriorada_consumo": "CMF_CONT_CARDETER_CONSOL_CCS_AGIFI_STO_RAZ_PORC_MONT",
    "deteriorada_vivienda": "CMF_CONT_CARDETER_CONSOL_CHV_AGIFI_STO_RAZ_PORC_MONT",
    "provisiones": "CMF_CONT_RIESGOCRED_PROV_CCA_AGIFI_STO_RAZ_PORC_MONT",
    "provisiones_comercial": "CMF_CONT_RIESGOCRED_PROV_CCO_AGIFI_STO_RAZ_PORC_MONT",
    "provisiones_consumo": "CMF_CONT_RIESGOCRED_PROV_CCS_AGIFI_STO_RAZ_PORC_MONT",
    "provisiones_vivienda": "CMF_CONT_RIESGOCRED_PROV_CHV_AGIFI_STO_RAZ_PORC_MONT",
}
# Liquidez: la CMF publica el LCR y el NSFR solo como distribución del sistema (promedio y percentiles).
CUADROS_LIQUIDEZ = {
    "lcr": "CMF_BCOS_IND_LIQ_LCR_STO_RAZ_PORC_MONT",
    "nsfr": "CMF_BCOS_IND_LIQ_NSFR_STO_RAZ_PORC_MONT",
}
# Los cuadros por banco de riesgo de crédito no traen el total del sistema: la CMF lo publica aparte.
CUADROS_SISTEMA = {
    "mora90_sistema": "CMF_CONT_MOR_90DMAS_CONSOL_STO_RAZ_PORC_MONT",
    "deteriorada_sistema": "CMF_CONT_CARDETER_CONSOL_STO_RAZ_PORC_MONT",
    "provisiones_sistema": "CMF_CONT_RIESGOCRED_PROV_ALL_STO_RAZ_PORC_MONT",
}
SERIES_SISTEMA = {
    "CMF_CONT_MOR_90DMAS_CONSOL_COL_STO_RAZ_PORC_MONT": "mora90",
    "CMF_CONT_MOR_90DMAS_CONSOL_CCO_STO_RAZ_PORC_MONT": "mora90_comercial",
    "CMF_CONT_MOR_90DMAS_CONSOL_CCS_STO_RAZ_PORC_MONT": "mora90_consumo",
    "CMF_CONT_MOR_90DMAS_CONSOL_CHV_STO_RAZ_PORC_MONT": "mora90_vivienda",
    "CMF_CONT_CARDETER_CONSOL_CCA_STO_RAZ_PORC_MONT": "deteriorada",
    "CMF_CONT_CARDETER_CONSOL_CCO_STO_RAZ_PORC_MONT": "deteriorada_comercial",
    "CMF_CONT_CARDETER_CONSOL_CCS_STO_RAZ_PORC_MONT": "deteriorada_consumo",
    "CMF_CONT_CARDETER_CONSOL_CHV_STO_RAZ_PORC_MONT": "deteriorada_vivienda",
    "CMF_CONT_RIESGOCRED_PROV_CCA_STO_RAZ_PORC_MONT": "provisiones",
}
# Si falta el cuadro del sistema, se usa el promedio de los bancos ponderado por la cartera correspondiente.
PESO_SISTEMA = {"": "COL", "_comercial": "COMBI", "_consumo": "CONBI", "_vivienda": "VIVBI"}
INICIO_CMF = "2021-11-01"


@dataclass(frozen=True)
class Variable:
    codigo: str
    nombre: str
    grupo: str
    unidad: str  # unidad del catálogo: "monto", "flujo" o "pct"
    fuente: str
    nota: str = ""
    solo_sistema: bool = False


NOMBRES_CMF = {
    "solvencia": "Patrimonio efectivo sobre activos ponderados por riesgo",
    "capital_basico": "Capital básico sobre activos ponderados por riesgo",
    "capital_nivel1": "Capital nivel 1 sobre activos ponderados por riesgo",
    "mora90": "Morosidad de 90 días o más",
    "mora90_comercial": "Morosidad de 90 días o más, comercial",
    "mora90_consumo": "Morosidad de 90 días o más, consumo",
    "mora90_vivienda": "Morosidad de 90 días o más, vivienda",
    "deteriorada": "Cartera deteriorada",
    "deteriorada_comercial": "Cartera deteriorada, comercial",
    "deteriorada_consumo": "Cartera deteriorada, consumo",
    "deteriorada_vivienda": "Cartera deteriorada, vivienda",
    "provisiones": "Provisiones sobre colocaciones",
    "provisiones_comercial": "Provisiones sobre colocaciones, comercial",
    "provisiones_consumo": "Provisiones sobre colocaciones, consumo",
    "provisiones_vivienda": "Provisiones sobre colocaciones, vivienda",
}
GRUPO_CMF = {"solvencia": "Solvencia", "capital_basico": "Solvencia", "capital_nivel1": "Solvencia"}

GRUPOS_PARTIDA = {"balance": "Balance", "resultados": "Resultados en 12 meses", "colocaciones": "Colocaciones",
                  "captaciones": "Captaciones", "inversiones": "Inversiones"}

VARIABLES: dict[str, Variable] = {}
for _p in PARTIDAS:
    VARIABLES[_p.codigo] = Variable(
        _p.codigo, f"{_p.nombre}{' en 12 meses' if _p.flujo else ''}", GRUPOS_PARTIDA[_p.grupo],
        "flujo" if _p.flujo else "monto", "BCCh (CMF)",
        "Suma de los últimos 12 meses del resultado mensual." if _p.flujo else "")
for _c, _n in NOMBRES_CMF.items():
    VARIABLES[_c] = Variable(
        _c, _n, GRUPO_CMF.get(_c, "Riesgo de crédito"), "pct", "CMF",
        "Base BEST de la CMF, desde fines de 2021." + ("" if _c in GRUPO_CMF else
                                                       " El total del sistema es el cuadro de sistema de la CMF; si aún "
                                                       "no se descarga, el promedio de los bancos ponderado por sus "
                                                       "colocaciones de esa cartera."))
for _c, _n in {"lcr_pp": "LCR, promedio del sistema", "lcr_p50": "LCR, mediana de los bancos",
               "nsfr_pp": "NSFR, promedio del sistema", "nsfr_p50": "NSFR, mediana de los bancos"}.items():
    VARIABLES[_c] = Variable(_c, _n, "Liquidez", "pct", "CMF", "La CMF publica solo la distribución del sistema.", True)
DERIVADAS = {
    "roe": Variable("roe", "ROE: resultado en 12 meses sobre patrimonio", "Rentabilidad", "pct", "BCCh (CMF)",
                    "Resultado del ejercicio de 12 meses sobre el patrimonio promedio de 12 meses."),
    "roa": Variable("roa", "ROA: resultado en 12 meses sobre activos", "Rentabilidad", "pct", "BCCh (CMF)",
                    "Resultado del ejercicio de 12 meses sobre los activos promedio de 12 meses."),
    "costo_riesgo": Variable("costo_riesgo", "Costo de riesgo: gasto en pérdidas crediticias sobre colocaciones",
                             "Riesgo de crédito", "pct", "BCCh (CMF)",
                             "Gasto por pérdidas crediticias de 12 meses sobre las colocaciones promedio."),
    "eficiencia": Variable("eficiencia", "Eficiencia: gastos sobre ingresos operacionales", "Rentabilidad", "pct",
                           "BCCh (CMF)", "Gastos operacionales de 12 meses sobre ingresos operacionales de 12 meses."),
    "margen": Variable("margen", "Margen de intereses sobre activos", "Rentabilidad", "pct", "BCCh (CMF)",
                       "Margen de intereses y reajustes de 12 meses sobre los activos promedio."),
    "col_uf": Variable("col_uf", "Colocaciones en UF", "Balance", "monto", "BCCh (CMF)",
                       "Colocaciones divididas por la UF de fin de mes: su variación es el crecimiento real."),
}
VARIABLES.update(DERIVADAS)

# Lo que el catálogo muestra para el total del sistema.
VARIABLES_SISTEMA = [*DERIVADAS, *NOMBRES_CMF, "lcr_pp", "lcr_p50", "nsfr_pp", "nsfr_p50",
                     *[p.codigo for p in PARTIDAS]]


def serie_bancaria(variable: str, entidad: str):
    """La serie del catálogo para una variable y un banco (o el sistema)."""
    from lab.catalogo import Serie

    v = VARIABLES[variable]
    nombre_entidad = NOMBRE_ENTIDAD.get(entidad, entidad)
    sufijo = "" if entidad == SISTEMA else f" · {nombre_entidad}"
    grupo = f"Sistema bancario: {v.grupo.lower()}" if entidad == SISTEMA else f"Bancos: {nombre_entidad}"
    unidad = "monto" if v.unidad == "monto" else ("flujo" if v.unidad == "flujo" else "pct")
    return Serie(f"banca_{variable}" if entidad == SISTEMA else f"banco_{variable}_{entidad}", f"{v.nombre}{sufijo}",
                 grupo, v.fuente, variable, "M", unidad, "bancos", nota=v.nota, entidad=entidad)


# --- Armado del panel -----------------------------------------------------------------


def desacumular(acumulado: pd.DataFrame) -> pd.DataFrame:
    """Flujo de cada mes a partir del resultado acumulado en el año calendario.

    En enero el flujo es el acumulado; en los demás meses, la diferencia con el mes anterior
    del mismo año. Si falta el mes anterior, el flujo queda vacío.
    """
    acumulado = acumulado.sort_index().asfreq("MS")
    mensual = acumulado.diff()
    enero = acumulado.index.month == 1
    mensual.loc[enero] = acumulado.loc[enero]
    return mensual


def flujo_12_meses(acumulado: pd.DataFrame) -> pd.DataFrame:
    """Suma móvil de 12 meses de los flujos mensuales: un resultado anual en cada mes, sin estacionalidad."""
    return desacumular(acumulado).rolling(12, min_periods=12).sum()


def a_millones(tabla: pd.DataFrame, partida: Partida, dolar_mensual: pd.Series) -> pd.DataFrame:
    if partida.unidad == "MMUS$":
        return tabla.mul(dolar_mensual.reindex(tabla.index), axis=0)
    return tabla * FACTOR_A_MM[partida.unidad]


def institucion_cmf(codigo_serie: str) -> str | None:
    """Código BEST de la institución en una serie de un cuadro por institución."""
    coincidencia = re.search(r"AGIFI_([A-Z0-9]+?)_(?:STO|PORC|MM)", codigo_serie)
    return coincidencia.group(1) if coincidencia else None


def tabla_cmf(crudo: pd.DataFrame) -> pd.DataFrame:
    """Cuadro por institución de la CMF como tabla ancha: fecha por código de banco del Banco Central."""
    por_best = {b.best: b.codigo for b in BANCOS if b.best}
    por_best["SISTBANC"] = SISTEMA
    crudo = crudo.copy()
    crudo["entidad"] = [por_best.get(institucion_cmf(c) or "") for c in crudo["codigo_serie"]]
    crudo = crudo.dropna(subset=["entidad"])
    crudo["fecha"] = pd.to_datetime(crudo["fecha"]).dt.to_period("M").dt.to_timestamp()
    return crudo.pivot_table(index="fecha", columns="entidad", values="valor", aggfunc="last")


def tabla_liquidez(crudo: pd.DataFrame, nombre: str) -> pd.DataFrame:
    """LCR o NSFR del sistema: promedio ponderado y mediana."""
    crudo = crudo.copy()
    crudo["estadistico"] = crudo["codigo_serie"].str.extract(r"_(PP|P25|P50|P75)_STO")[0].str.lower()
    crudo["fecha"] = pd.to_datetime(crudo["fecha"]).dt.to_period("M").dt.to_timestamp()
    ancha = crudo.dropna(subset=["estadistico"]).pivot_table(index="fecha", columns="estadistico", values="valor",
                                                              aggfunc="last")
    return pd.DataFrame({f"{nombre}_{e}": ancha[e] for e in ("pp", "p50") if e in ancha})


def _promedio_12(tabla: pd.DataFrame) -> pd.DataFrame:
    return tabla.asfreq("MS").rolling(12, min_periods=12).mean()


def _gasto_positivo(flujo: pd.DataFrame) -> pd.DataFrame:
    """Los gastos vienen con signo negativo en los estados financieros: se muestran como positivos."""
    mediana = np.nanmedian(flujo.to_numpy()) if flujo.notna().any().any() else 0.0
    return -flujo if mediana < 0 else flujo


def derivadas(anchas: dict[str, pd.DataFrame], uf_mensual: pd.Series) -> dict[str, pd.DataFrame]:
    """ROE, ROA, costo de riesgo, eficiencia, margen y colocaciones en UF, por entidad."""
    salida = {}
    if {"REC", "TPAT"} <= anchas.keys():
        salida["roe"] = 100 * anchas["REC"] / _promedio_12(anchas["TPAT"])
    if {"REC", "TAC"} <= anchas.keys():
        salida["roa"] = 100 * anchas["REC"] / _promedio_12(anchas["TAC"])
    if {"MIR", "TAC"} <= anchas.keys():
        salida["margen"] = 100 * anchas["MIR"] / _promedio_12(anchas["TAC"])
    if {"GPCR", "COL"} <= anchas.keys():
        salida["costo_riesgo"] = 100 * _gasto_positivo(anchas["GPCR"]) / _promedio_12(anchas["COL"])
    if {"TGO", "IOP"} <= anchas.keys():
        salida["eficiencia"] = 100 * _gasto_positivo(anchas["TGO"]) / anchas["IOP"]
    if "COL" in anchas:
        salida["col_uf"] = anchas["COL"].div(uf_mensual.reindex(anchas["COL"].index), axis=0)
    return {k: v.replace([np.inf, -np.inf], np.nan) for k, v in salida.items()}


def tabla_sistema(crudo: pd.DataFrame) -> dict[str, pd.Series]:
    """Series del total del sistema de los cuadros de riesgo de crédito de la CMF, por variable."""
    crudo = crudo[crudo["codigo_serie"].isin(SERIES_SISTEMA)].copy()
    crudo["fecha"] = pd.to_datetime(crudo["fecha"]).dt.to_period("M").dt.to_timestamp()
    ancha = crudo.pivot_table(index="fecha", columns="codigo_serie", values="valor", aggfunc="last")
    return {SERIES_SISTEMA[c]: ancha[c] for c in ancha.columns}


def promedio_ponderado(ratios: pd.DataFrame, pesos: pd.DataFrame) -> pd.Series:
    """Promedio de los bancos ponderado por su cartera, en las fechas donde hay ratios y pesos."""
    bancos = [c for c in ratios.columns if c != SISTEMA and c in pesos.columns]
    r = ratios[bancos]
    w = pesos.reindex(index=r.index, columns=bancos).where(r.notna())
    return (r * w).sum(axis=1, min_count=1) / w.sum(axis=1, min_count=1)


def armar_panel(partidas_crudas: dict[str, pd.DataFrame], cuadros_cmf: dict[str, pd.DataFrame],
                cuadros_liquidez: dict[str, pd.DataFrame], dolar_mensual: pd.Series,
                uf_mensual: pd.Series, cuadros_sistema: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Panel largo de bancos: fecha, entidad, variable y valor.

    ``partidas_crudas`` son las tablas anchas del Banco Central (fecha por código de banco),
    ``cuadros_cmf``, ``cuadros_liquidez`` y ``cuadros_sistema`` los cuadros de la CMF tal como
    los entrega su API.
    """
    anchas: dict[str, pd.DataFrame] = {}
    for codigo, tabla in partidas_crudas.items():
        partida = POR_PARTIDA[codigo]
        tabla = a_millones(tabla.sort_index(), partida, dolar_mensual)
        bancos = [c for c in tabla.columns if c != SISTEMA]
        # El sistema es la suma de los bancos, consistente en todas las partidas: el código del sistema de
        # la base del Banco Central es otra serie, en otra escala, en las colocaciones.
        tabla[SISTEMA] = tabla[bancos].sum(axis=1, min_count=1)
        anchas[codigo] = flujo_12_meses(tabla) if partida.flujo else tabla.asfreq("MS")
    anchas.update(derivadas(anchas, uf_mensual))
    for nombre, crudo in cuadros_cmf.items():
        if len(crudo):
            anchas[nombre] = tabla_cmf(crudo)
    oficiales: dict[str, pd.Series] = {}
    for crudo in (cuadros_sistema or {}).values():
        if len(crudo):
            oficiales.update(tabla_sistema(crudo))
    for nombre in NOMBRES_CMF:
        if nombre not in anchas or nombre in GRUPO_CMF:
            continue
        tabla = anchas[nombre]
        if nombre in oficiales:
            tabla[SISTEMA] = oficiales[nombre].reindex(tabla.index)
        elif SISTEMA not in tabla:
            sufijo = next((s for s in PESO_SISTEMA if s and nombre.endswith(s)), "")
            pesos = anchas.get(PESO_SISTEMA[sufijo])
            if pesos is not None:
                tabla[SISTEMA] = promedio_ponderado(tabla, pesos)
    for nombre, crudo in cuadros_liquidez.items():
        if len(crudo):
            for variable, serie in tabla_liquidez(crudo, nombre).items():
                anchas[variable] = serie.to_frame(SISTEMA)
    partes = []
    for variable, tabla in anchas.items():
        larga = tabla.rename_axis("fecha").rename_axis("entidad", axis=1).stack().rename("valor").reset_index()
        larga["variable"] = variable
        partes.append(larga)
    panel = pd.concat(partes, ignore_index=True).dropna(subset=["valor"])
    return panel[["fecha", "entidad", "variable", "valor"]].sort_values(["variable", "entidad", "fecha"]).reset_index(
        drop=True)


def entidades_con_datos(panel: pd.DataFrame, variable: str) -> list[str]:
    """Entidades con datos de una variable, con el sistema primero y los bancos vigentes antes que los históricos."""
    presentes = set(panel.loc[panel["variable"] == variable, "entidad"])
    orden = [SISTEMA] + [b.codigo for b in BANCOS if b.vigente] + [b.codigo for b in BANCOS if not b.vigente]
    return [e for e in orden if e in presentes]
