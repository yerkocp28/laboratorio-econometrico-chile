"""Correlación dinámica entre varias series: móvil, EWMA, constante (CCC) y DCC(1,1).

- **Móvil.** Correlación muestral de una ventana fija que termina el día anterior.
- **EWMA.** La covarianza de RiskMetrics, S_t = lam S_{t-1} + (1 - lam) x_{t-1} x_{t-1}'.
- **CCC.** Volatilidades GARCH y una correlación constante (Bollerslev, 1990).
- **DCC(1,1).** Volatilidades GARCH y una correlación que cambia cada día (Engle, 2002):
  Q_t = (1 - a - b) Qbar + a z_{t-1} z_{t-1}' + b Q_{t-1}.

La estimación en dos etapas, la correlación EWMA y la recursión DCC vienen de ``cuantbanca``.
En todos los métodos la correlación del día t usa información hasta t - 1.
"""

from __future__ import annotations

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from cuantbanca import econometria as ec

from lab import volatilidad

METODOS = {"movil": "Móvil", "ewma": "EWMA", "ccc": "Constante (CCC)", "dcc": "DCC(1,1)"}


def movil(x: pd.DataFrame, ventana: int) -> np.ndarray:
    """Correlación de una ventana que termina en t - 1, como arreglo [t, i, j]. Antes de la primera ventana, NaN."""
    k = x.shape[1]
    salida = np.full((len(x), k, k), np.nan)
    valores = x.to_numpy()
    for t in range(ventana, len(x)):
        salida[t] = np.corrcoef(valores[t - ventana: t].T)
    return salida


def ewma(x: pd.DataFrame, lam: float = 0.94, ventana_inicial: int = 60) -> np.ndarray:
    return ec.a_correlacion(ec.covarianza_ewma(x.to_numpy(), lam, ventana_inicial))


def estimar(x: pd.DataFrame, metodos: list[str], ventana: int = 250, lam: float = 0.94, modelo_marginal: str = "garch",
            dist: str = "t") -> dict:
    """Correlaciones de cada método y, para CCC y DCC, volatilidades y parámetros.

    El DCC se estima en dos etapas: primero un GARCH por serie, luego a y b sobre los residuos
    estandarizados. El CCC usa los mismos GARCH y la correlación de esos residuos.
    """
    salida: dict = {"correlaciones": {}, "fechas": x.index, "columnas": list(x.columns)}
    if "movil" in metodos:
        salida["correlaciones"]["movil"] = movil(x, ventana)
    if "ewma" in metodos:
        salida["correlaciones"]["ewma"] = ewma(x, lam)
    if {"ccc", "dcc"} & set(metodos):
        ajustes = {c: volatilidad.ajustar(x[c], modelo_marginal, 1, 1, dist, "Constant") for c in x.columns}
        sigma = pd.DataFrame({c: a.sigma for c, a in ajustes.items()})
        z = pd.DataFrame({c: a.z for c, a in ajustes.items()}).dropna()
        salida["sigma"] = sigma
        salida["marginales"] = ajustes
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dcc = ec.ajustar_dcc(z.to_numpy())
        r_dcc = ec.correlaciones_dcc(z.to_numpy(), dcc["a"], dcc["b"], dcc["qbar"])
        d = 1 / np.sqrt(np.diag(dcc["qbar"]))
        constante = dcc["qbar"] * np.outer(d, d)
        posiciones = x.index.get_indexer(z.index)
        completo = np.full((len(x), x.shape[1], x.shape[1]), np.nan)
        if "dcc" in metodos:
            completo[posiciones] = r_dcc
            salida["correlaciones"]["dcc"] = completo.copy()
            salida["dcc"] = dcc
        if "ccc" in metodos:
            completo[posiciones] = constante
            salida["correlaciones"]["ccc"] = completo
        salida["correlacion_constante"] = constante
    return salida


def pares(columnas: list[str]) -> list[tuple[int, int]]:
    return list(combinations(range(len(columnas)), 2))


def serie_par(correlaciones: np.ndarray, fechas: pd.DatetimeIndex, i: int, j: int) -> pd.Series:
    return pd.Series(correlaciones[:, i, j], index=fechas).dropna()


def tabla_ultima(resultado: dict, nombres: dict[str, str]) -> pd.DataFrame:
    """Última correlación de cada par con cada método, y el promedio de la muestra."""
    columnas = resultado["columnas"]
    filas = {}
    for i, j in pares(columnas):
        fila = {}
        for metodo, r in resultado["correlaciones"].items():
            s = serie_par(r, resultado["fechas"], i, j)
            fila[f"{METODOS[metodo]}, último"] = s.iloc[-1] if len(s) else np.nan
            fila[f"{METODOS[metodo]}, promedio"] = s.mean() if len(s) else np.nan
        filas[f"{nombres.get(columnas[i], columnas[i])} con {nombres.get(columnas[j], columnas[j])}"] = fila
    return pd.DataFrame(filas).T


def matriz_en(correlaciones: np.ndarray, fechas: pd.DatetimeIndex, fecha) -> tuple[pd.Timestamp, np.ndarray]:
    """La matriz de correlación vigente en una fecha (o el último dato anterior)."""
    posicion = fechas.searchsorted(pd.Timestamp(fecha), side="right") - 1
    posicion = int(np.clip(posicion, 0, len(fechas) - 1))
    while posicion > 0 and np.isnan(correlaciones[posicion]).any():
        posicion -= 1
    return fechas[posicion], correlaciones[posicion]


def efecto_alineacion(sin_alinear: pd.DataFrame, alineadas: pd.DataFrame, nombres: dict[str, str]) -> pd.DataFrame:
    """Correlación muestral de cada par con las fechas tal como se publican y alineadas al día de mercado."""
    filas = {}
    columnas = list(alineadas.columns)
    for i, j in pares(columnas):
        a, b = columnas[i], columnas[j]
        filas[f"{nombres.get(a, a)} con {nombres.get(b, b)}"] = {
            "publicadas": sin_alinear[a].corr(sin_alinear[b]), "alineadas": alineadas[a].corr(alineadas[b])}
    tabla = pd.DataFrame(filas).T
    tabla["diferencia"] = tabla["alineadas"] - tabla["publicadas"]
    return tabla
