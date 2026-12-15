"""Lectura de los paneles, alineación al día de mercado, cambio de frecuencia y transformaciones.

La aplicación nunca descarga datos del catálogo: lee los paneles de ``datos/``, que arma
``lab.actualizar``. Las series que el usuario agrega desde el explorador o desde un CSV viven en
la sesión y llegan a estas funciones como ``extras``.

Convenciones:

- Las series se guardan en nivel. Las transformaciones se aplican después de alinear y de llevar
  todas las series a una frecuencia y a un conjunto de fechas comunes, para que los cambios de
  todas las columnas cubran los mismos días.
- Los cambios de las tasas se miden en puntos base; los de razones y variaciones, en puntos
  porcentuales; los de niveles positivos, como retornos logarítmicos en porcentaje.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from lab.catalogo import NIVELES_POSITIVOS, POR_ID, Serie

RAIZ = Path(__file__).resolve().parents[1]
CARPETA = RAIZ / "datos"

FRECUENCIAS = {"D": "Diaria", "S": "Semanal", "M": "Mensual", "T": "Trimestral"}
ORDEN_FRECUENCIA = {"D": 0, "S": 1, "M": 2, "T": 3, "A": 4}
PERIODOS_POR_ANIO = {"D": 252, "S": 52, "M": 12, "T": 4, "A": 1}
REGLA = {"S": "W-FRI", "M": "MS", "T": "QS"}

TRANSFORMACIONES = {
    "nivel": "Nivel",
    "dif": "Cambio",
    "logret": "Retorno logarítmico",
    "log": "Logaritmo × 100",
    "var12": "Variación en 12 meses",
}


# --- Paneles ------------------------------------------------------------------------------


@cache
def panel_diario() -> pd.DataFrame:
    return _leer(CARPETA / "diario.csv.gz")


@cache
def panel_mensual() -> pd.DataFrame:
    return _leer(CARPETA / "mensual.csv.gz")


@cache
def panel_bancos() -> pd.DataFrame:
    ruta = CARPETA / "bancos.csv.gz"
    if not ruta.exists():
        return pd.DataFrame(columns=["fecha", "entidad", "variable", "valor"])
    return pd.read_csv(ruta, parse_dates=["fecha"], dtype={"entidad": str, "variable": str})


def _leer(ruta: Path) -> pd.DataFrame:
    if not ruta.exists():
        return pd.DataFrame(index=pd.DatetimeIndex([], name="fecha"))
    return pd.read_csv(ruta, index_col="fecha", parse_dates=True)


def limpiar_cache() -> None:
    for funcion in (panel_diario, panel_mensual, panel_bancos):
        funcion.cache_clear()


def serie_bancaria(variable: str, entidad: str) -> pd.Series:
    panel = panel_bancos()
    filas = panel[(panel["variable"] == variable) & (panel["entidad"] == entidad)]
    return pd.Series(filas["valor"].to_numpy(), index=pd.DatetimeIndex(filas["fecha"], name="fecha")).sort_index()


def meta(id_: str, extras: dict | None = None) -> Serie:
    """Metadatos de una serie del catálogo, de un banco o de la sesión."""
    if extras and id_ in extras:
        return extras[id_][0]
    if id_ in POR_ID:
        return POR_ID[id_]
    if id_.startswith("banco_"):
        from lab import bancos

        variable, entidad = _partes_banco(id_)
        return bancos.serie_bancaria(variable, entidad)
    raise KeyError(f"Serie desconocida: {id_}")


def _partes_banco(id_: str) -> tuple[str, str]:
    from lab import bancos

    resto = id_.removeprefix("banco_")
    for variable in sorted(bancos.VARIABLES, key=len, reverse=True):
        if resto.startswith(variable + "_"):
            return variable, resto[len(variable) + 1:]
    raise KeyError(f"Serie bancaria desconocida: {id_}")


def nivel(id_: str, extras: dict | None = None) -> pd.Series:
    """Serie en nivel, sin datos faltantes, tal como se publica."""
    s = meta(id_, extras)
    if extras and id_ in extras:
        datos = extras[id_][1]
    elif s.panel == "diario":
        datos = panel_diario()[s.id] if s.id in panel_diario() else pd.Series(dtype=float)
    elif s.panel == "mensual":
        datos = panel_mensual()[s.id] if s.id in panel_mensual() else pd.Series(dtype=float)
    elif s.panel == "bancos":
        datos = serie_bancaria(s.codigo, s.entidad)
    else:
        raise KeyError(f"La serie {id_} no tiene datos en esta sesión.")
    datos = pd.to_numeric(datos, errors="coerce").dropna().sort_index()
    datos.index.name = "fecha"
    return datos.rename(id_)


# --- Alineación, frecuencia y transformaciones --------------------------------------------


def alinear(serie: pd.Series, desfase: int) -> pd.Series:
    """Fecha cada dato en el día de mercado que refleja.

    Con desfase d, el valor publicado en la k+d-ésima fecha de la serie se asigna a su k-ésima
    fecha. Así el dólar observado que se publica el martes, que es el promedio del lunes, queda
    fechado el lunes.
    """
    if desfase <= 0 or len(serie) <= desfase:
        return serie
    return pd.Series(serie.to_numpy()[desfase:], index=serie.index[:-desfase], name=serie.name)


def a_frecuencia(serie: pd.Series, destino: str, como: str = "promedio") -> pd.Series:
    """Lleva una serie a una frecuencia más baja: promedio del período o último dato."""
    if destino == "D" or serie.empty:
        return serie
    agrupado = serie.resample(REGLA[destino])
    salida = (agrupado.mean() if como == "promedio" else agrupado.last()).dropna()
    # Un período que todavía no termina no es comparable con los completos: el promedio de diez días de un mes
    # no es el promedio del mes. Se descarta si el último dato queda a más de cuatro días del cierre del período.
    periodo = {"S": "W-FRI", "M": "M", "T": "Q"}[destino]
    cierre = serie.index[-1].to_period(periodo).end_time.normalize()
    if len(salida) and serie.index[-1] < cierre - pd.Timedelta(days=4):
        salida = salida.iloc[:-1]
    return salida


def transformaciones_validas(s: Serie, frecuencia: str) -> dict[str, str]:
    validas = {"nivel": TRANSFORMACIONES["nivel"], "dif": TRANSFORMACIONES["dif"]}
    if s.unidad in NIVELES_POSITIVOS:
        validas = {"nivel": "Nivel", "logret": TRANSFORMACIONES["logret"], "log": TRANSFORMACIONES["log"]}
    if frecuencia == "M":
        validas["var12"] = TRANSFORMACIONES["var12"] if s.unidad in NIVELES_POSITIVOS else "Cambio en 12 meses"
    return validas


def sugerida(s: Serie, uso: str) -> str:
    """Transformación por defecto: cambios para la volatilidad y el riesgo, niveles para VAR y VECM."""
    if uso in ("volatilidad", "correlacion", "riesgo"):
        return "logret" if s.unidad in NIVELES_POSITIVOS else "dif"
    return "log" if s.unidad in NIVELES_POSITIVOS else "nivel"


MODOS = {
    "cambios": "Cambios: pb en tasas, retornos en precios",
    "niveles": "Niveles: tasas en %, precios en log × 100",
    "nivel": "Niveles sin transformar",
    "var12": "Variación en 12 meses",
}


def transformaciones_modo(ids: list[str], modo: str, extras: dict | None = None) -> dict[str, str]:
    """Transformación de cada serie según un modo común, respetando su unidad."""
    salida = {}
    for id_ in ids:
        s = meta(id_, extras)
        if modo == "cambios":
            salida[id_] = "logret" if s.unidad in NIVELES_POSITIVOS else "dif"
        elif modo == "niveles":
            salida[id_] = "log" if s.unidad in NIVELES_POSITIVOS else "nivel"
        else:
            salida[id_] = modo
    return salida


def unidad_respuesta(s: Serie, transformacion: str) -> tuple[float, str]:
    """Factor y unidad para mostrar cambios de una serie transformada: las tasas en nivel, en puntos base."""
    if s.unidad == "tasa" and transformacion == "nivel":
        return 100.0, "pb"
    if transformacion in ("log", "logret") or (transformacion == "var12" and s.unidad in NIVELES_POSITIVOS):
        return 1.0, "%"
    if s.unidad in ("pct", "var") and transformacion == "nivel":
        return 1.0, "pp"
    return 1.0, unidad_transformada(s, transformacion)


def unidad_transformada(s: Serie, transformacion: str) -> str:
    """Unidad de la serie transformada, para ejes, tablas y textos."""
    if transformacion in ("logret", "log"):
        return "%"
    if transformacion == "var12":
        return "%" if s.unidad in NIVELES_POSITIVOS else ("pb" if s.unidad == "tasa" else "pp")
    if transformacion == "dif":
        return {"tasa": "pb", "pct": "pp", "var": "pp"}.get(s.unidad, "")
    return {"tasa": "%", "pct": "%", "var": "%"}.get(s.unidad, "")


def transformar(x: pd.Series, s: Serie, transformacion: str, frecuencia: str) -> pd.Series:
    """Aplica una transformación a una serie en nivel."""
    escala = 100.0 if s.unidad == "tasa" else 1.0  # cambios de tasas en puntos base
    if transformacion == "nivel":
        return x
    if transformacion == "dif":
        return escala * x.diff()
    if transformacion in ("logret", "log", "var12") and s.unidad in NIVELES_POSITIVOS and (x <= 0).any():
        raise ValueError(f"{s.nombre} tiene valores no positivos: no admite logaritmos.")
    if transformacion == "logret":
        return 100 * np.log(x).diff()
    if transformacion == "log":
        return 100 * np.log(x)
    if transformacion == "var12":
        rezago = {"M": 12, "T": 4, "S": 52, "D": 252}[frecuencia]
        if s.unidad in NIVELES_POSITIVOS:
            return 100 * (x / x.shift(rezago) - 1)
        return escala * x.diff(rezago)
    raise ValueError(f"Transformación desconocida: {transformacion}")


def frecuencia_minima(ids: list[str], extras: dict | None = None) -> str:
    """La frecuencia más baja entre las series: el destino más alto posible para todas."""
    frecuencias = [meta(i, extras).frecuencia for i in ids]
    return max(frecuencias, key=lambda f: ORDEN_FRECUENCIA.get(f, 0)) if frecuencias else "D"


def frecuencias_posibles(ids: list[str], extras: dict | None = None) -> dict[str, str]:
    minima = ORDEN_FRECUENCIA.get(frecuencia_minima(ids, extras), 0)
    return {f: n for f, n in FRECUENCIAS.items() if ORDEN_FRECUENCIA[f] >= minima}


def preparar(ids: list[str], frecuencia: str, transformaciones: dict[str, str] | None = None,
             desde=None, hasta=None, alinear_dias: bool = True, agregacion: str = "promedio",
             extras: dict | None = None) -> pd.DataFrame:
    """Tabla lista para estimar: series alineadas, en una frecuencia común, transformadas y sin faltantes.

    Las series se alinean al día de mercado, se llevan a la frecuencia pedida y se cruzan en
    las fechas donde todas tienen dato. Recién ahí se transforman, para que los cambios de todas
    las columnas cubran los mismos períodos.
    """
    if not ids:
        raise ValueError("Elige al menos una serie.")
    transformaciones = transformaciones or {}
    niveles = {}
    for id_ in ids:
        s = meta(id_, extras)
        if ORDEN_FRECUENCIA.get(s.frecuencia, 0) > ORDEN_FRECUENCIA[frecuencia]:
            raise ValueError(f"{s.nombre} es {FRECUENCIAS.get(s.frecuencia, s.frecuencia).lower()}: "
                             f"no se puede llevar a frecuencia {FRECUENCIAS[frecuencia].lower()}.")
        x = nivel(id_, extras)
        if alinear_dias and s.frecuencia == "D":
            x = alinear(x, s.desfase)
        if s.frecuencia != frecuencia:
            x = a_frecuencia(x, frecuencia, agregacion)
        elif frecuencia in ("M", "T"):
            x.index = x.index.to_period("M" if frecuencia == "M" else "Q").to_timestamp()
            x = x.groupby(level=0).last()
        niveles[id_] = x
    tabla = pd.DataFrame(niveles).dropna()
    if desde is not None:
        # Se conserva el período anterior al inicio, para que el primer cambio no se pierda.
        previos = tabla.index[tabla.index < pd.Timestamp(desde)]
        inicio = previos[-13] if len(previos) >= 13 else (previos[0] if len(previos) else pd.Timestamp(desde))
        tabla = tabla.loc[inicio:]
    if hasta is not None:
        tabla = tabla.loc[: pd.Timestamp(hasta)]
    salida = pd.DataFrame({
        id_: transformar(tabla[id_], meta(id_, extras), transformaciones.get(id_, "nivel"), frecuencia) for id_ in ids
    }).replace([np.inf, -np.inf], np.nan).dropna()
    if desde is not None:
        salida = salida.loc[pd.Timestamp(desde):]
    if salida.empty:
        raise ValueError("Las series elegidas no tienen fechas en común en ese rango.")
    return salida


def etiqueta(id_: str, transformacion: str, extras: dict | None = None) -> str:
    """Nombre corto con la transformación y la unidad, para leyendas y tablas."""
    s = meta(id_, extras)
    unidad = unidad_transformada(s, transformacion)
    if transformacion == "nivel":
        return s.nombre
    texto = {"dif": "cambio", "logret": "retorno", "log": "log", "var12": "12 meses"}[transformacion]
    return f"{s.nombre} ({texto}{', ' + unidad if unidad else ''})"


def anualizar(volatilidad, frecuencia: str):
    """Volatilidad por período llevada a un año, con la regla de la raíz del tiempo."""
    return volatilidad * np.sqrt(PERIODOS_POR_ANIO.get(frecuencia, 252))


def cobertura() -> pd.DataFrame:
    """Primera y última fecha de cada serie del catálogo, para la guía y las pruebas."""
    filas = []
    for s in POR_ID.values():
        try:
            x = nivel(s.id)
        except KeyError:
            continue
        filas.append({"id": s.id, "serie": s.nombre, "grupo": s.grupo, "fuente": s.fuente, "frecuencia": s.frecuencia,
                      "desde": x.index.min() if len(x) else pd.NaT, "hasta": x.index.max() if len(x) else pd.NaT,
                      "datos": len(x)})
    return pd.DataFrame(filas)
