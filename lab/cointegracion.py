"""Cointegración y VECM: rango de Johansen, relaciones de largo plazo, ajuste y pronóstico.

El procedimiento de Johansen con la constante restringida al espacio de cointegración viene de
``cuantbanca.econometria``: es el caso natural para tasas de interés, sin tendencia pero con spreads
de media distinta de cero. Los valores críticos de la prueba de la traza se simulan, porque las
tablas publicadas no siempre cubren este caso ni el tamaño de la muestra.

Las velocidades de ajuste con sus errores estándar y los pronósticos usan el VECM de statsmodels
con ``deterministic="ci"``, que es el mismo modelo.
"""

from __future__ import annotations

import warnings
from functools import cache

import numpy as np
import pandas as pd
from cuantbanca import econometria as ec

from lab.datos import CARPETA

ARCHIVO_CRITICOS = CARPETA / "johansen_traza.csv.gz"
DIMENSIONES = range(1, 7)


def generar_criticos(n_obs: int = 500, repeticiones: int = 4000, semilla: int = 0) -> pd.DataFrame:
    """Simula la distribución de la traza para k - r = 1, ..., 6 y la guarda en ``datos/``."""
    _, simulaciones = ec.valores_criticos_traza(list(DIMENSIONES), n_obs=n_obs, repeticiones=repeticiones,
                                                semilla=semilla)
    tabla = pd.DataFrame({str(d): v for d, v in simulaciones.items()})
    tabla.to_csv(ARCHIVO_CRITICOS, index=False, compression="gzip", float_format="%.6g")
    return tabla


@cache
def simulaciones_guardadas() -> dict[int, np.ndarray]:
    if not ARCHIVO_CRITICOS.exists():
        return {}
    tabla = pd.read_csv(ARCHIVO_CRITICOS)
    return {int(c): tabla[c].to_numpy() for c in tabla.columns}


def simulaciones(k: int, n_obs: int | None = None, repeticiones: int = 1000) -> dict[int, np.ndarray]:
    """Distribuciones de la traza: las guardadas (500 observaciones) o simuladas para ``n_obs``."""
    if n_obs is None:
        guardadas = simulaciones_guardadas()
        if all(d in guardadas for d in range(1, k + 1)):
            return guardadas
    _, simuladas = ec.valores_criticos_traza(list(range(1, k + 1)), n_obs=n_obs or 500, repeticiones=repeticiones)
    return simuladas


def prueba_rango(datos: pd.DataFrame, k_ar_diff: int, muestra_propia: bool = False) -> tuple[ec.Johansen, pd.DataFrame]:
    if datos.shape[1] > max(DIMENSIONES):
        raise ValueError(f"La prueba de rango admite hasta {max(DIMENSIONES)} variables.")
    jres = ec.johansen(datos, k_ar_diff)
    sims = simulaciones(datos.shape[1], jres.n_obs if muestra_propia else None)
    tabla = ec.prueba_rango(jres, sims)
    tabla["máximo autovalor"] = jres.maximo
    return jres, tabla


def rango_sugerido(tabla: pd.DataFrame, nivel: float = 0.05) -> int:
    """El primer rango que no se rechaza en la prueba secuencial de la traza."""
    for r, p in enumerate(tabla["p-valor"]):
        if p >= nivel:
            return r
    return len(tabla)


def estimar_vecm(datos: pd.DataFrame, k_ar_diff: int, rango: int):
    from statsmodels.tsa.vector_ar.vecm import VECM

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return VECM(datos, k_ar_diff=k_ar_diff, coint_rank=rango, deterministic="ci").fit()


def relaciones(jres: ec.Johansen, rango: int) -> pd.DataFrame:
    """Vectores de cointegración normalizados: identidad en las primeras ``rango`` variables."""
    return jres.beta(rango)


def velocidades(vecm, nombres: list[str]) -> pd.DataFrame:
    """Alfa con su estadístico t: cuánto corrige cada variable un desequilibrio de cada relación, por período."""
    alfa = pd.DataFrame(vecm.alpha, index=nombres, columns=[f"relación {i + 1}" for i in range(vecm.alpha.shape[1])])
    t = pd.DataFrame(vecm.tvalues_alpha, index=nombres, columns=alfa.columns)
    return pd.concat({"alfa": alfa, "estadístico t": t}, axis=1)


def desequilibrios(datos: pd.DataFrame, beta: pd.DataFrame) -> pd.DataFrame:
    """beta' y_t + c: la distancia de cada relación a su equilibrio en cada período."""
    b = beta.to_numpy()
    valores = np.column_stack([datos.to_numpy(), np.ones(len(datos))]) @ b
    return pd.DataFrame(valores, index=datos.index, columns=beta.columns)


def vida_media(alfa: np.ndarray, beta: pd.DataFrame) -> np.ndarray:
    return ec.vida_media_desequilibrio(np.asarray(alfa), beta.iloc[:-1].to_numpy())


def tendencias(alfa: np.ndarray, nombres: list[str]) -> pd.DataFrame:
    pesos = ec.tendencias_comunes(np.asarray(alfa))
    return pd.DataFrame(pesos, index=nombres, columns=[f"tendencia {i + 1}" for i in range(pesos.shape[1])])


def prueba_spreads(jres: ec.Johansen, rango: int) -> dict:
    """¿Son las relaciones de largo plazo combinaciones de spreads? Equivale a que los coeficientes sumen cero.

    Es la hipótesis de expectativas de la curva (Johansen y Juselius, 1990): las tasas se mueven
    una a una en el largo plazo y solo sus diferencias son estacionarias.
    """
    k = len(jres.nombres)
    h = np.zeros((k + 1, k))
    for j in range(1, k):
        h[0, j - 1], h[j, j - 1] = 1.0, -1.0
    h[k, k - 1] = 1.0
    return ec.prueba_restriccion_beta(jres, h, rango)


def pronostico_fuera_muestra(datos: pd.DataFrame, k_ar_diff: int, rango: int, inicio, horizonte: int = 12) -> dict:
    """Pronósticos a ``horizonte`` períodos con origen móvil: VECM, VAR en diferencias y caminata aleatoria.

    En cada origen desde ``inicio`` se reestiman los modelos con la historia hasta ese período.
    Devuelve los errores de cada modelo y variable, y la prueba de Diebold-Mariano del VECM
    contra los otros dos.
    """
    from dsaplicado.series import prueba_diebold_mariano
    from statsmodels.tsa.api import VAR

    inicio = pd.Timestamp(inicio)
    origenes = [t for t in datos.index if t >= inicio and datos.index.get_loc(t) + horizonte < len(datos)]
    if len(origenes) < 12:
        raise ValueError("Quedan menos de 12 orígenes de pronóstico: adelanta el inicio de la prueba.")
    errores = {m: [] for m in ("VECM", "VAR en diferencias", "Caminata aleatoria")}
    fechas = []
    for origen in origenes:
        posicion = datos.index.get_loc(origen)
        historia = datos.iloc[: posicion + 1]
        real = datos.iloc[posicion + horizonte].to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            vecm = estimar_vecm(historia, k_ar_diff, rango)
            errores["VECM"].append(real - vecm.predict(steps=horizonte)[-1])
            diferencias = historia.diff().dropna()
            var = VAR(diferencias).fit(max(k_ar_diff, 1))
            cambios = var.forecast(diferencias.to_numpy()[-var.k_ar:], horizonte).sum(axis=0)
            errores["VAR en diferencias"].append(real - (historia.iloc[-1].to_numpy() + cambios))
        errores["Caminata aleatoria"].append(real - historia.iloc[-1].to_numpy())
        fechas.append(datos.index[posicion + horizonte])
    nombres = list(datos.columns)
    tablas = {m: pd.DataFrame(e, index=pd.DatetimeIndex(fechas, name="fecha"), columns=nombres) for m, e in errores.items()}
    rmse = pd.DataFrame({m: np.sqrt((t**2).mean()) for m, t in tablas.items()})
    pruebas = {}
    for variable in nombres:
        for rival in ("VAR en diferencias", "Caminata aleatoria"):
            dm = prueba_diebold_mariano(tablas["VECM"][variable].to_numpy(), tablas[rival][variable].to_numpy(),
                                        horizonte)
            pruebas[(variable, rival)] = {"estadístico": dm["estadistico"], "p-valor": dm["p_valor"]}
    return {"errores": tablas, "rmse": rmse, "dm": pd.DataFrame(pruebas).T, "origenes": len(origenes)}
