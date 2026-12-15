"""VAR estructural: especificación, diagnóstico, identificación, respuestas al impulso y descomposiciones.

La forma reducida se estima con statsmodels. La identificación, las bandas por bootstrap, las
restricciones de signo y la descomposición histórica vienen de ``cuantbanca.econometria``.

Dos esquemas de identificación:

- **Recursivo (Cholesky).** El orden de las variables es el supuesto: una variable no reacciona en
  el mismo período a los shocks de las que vienen después. Se identifican todos los shocks.
- **Restricciones de signo.** Se identifica un solo shock por el signo de sus respuestas en los
  primeros períodos (Rubio-Ramírez, Waggoner y Zha, 2010). Con un bloque, solo se rotan sus
  columnas: las variables anteriores no responden en el impacto, como en una economía pequeña
  y abierta. El resultado es un conjunto de modelos: se informa la mediana punto a punto, sus
  percentiles y el modelo más cercano a la mediana (Fry y Pagan, 2011) para las descomposiciones.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from cuantbanca import econometria as ec

TENDENCIAS = {"c": "Constante", "ct": "Constante y tendencia", "n": "Sin términos determinísticos"}
CRITERIOS = {"aic": "AIC", "bic": "BIC", "hqic": "HQ", "fpe": "FPE"}


def estimar(datos: pd.DataFrame, rezagos: int, tendencia: str = "c"):
    from statsmodels.tsa.api import VAR

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return VAR(datos).fit(rezagos, trend=tendencia)


def seleccion_rezagos(datos: pd.DataFrame, maximo: int = 12, tendencia: str = "c") -> tuple[pd.DataFrame, dict]:
    """Criterios de información por número de rezagos y el elegido por cada uno."""
    from statsmodels.tsa.api import VAR

    maximo = int(min(maximo, max(1, (len(datos) - 10) // (datos.shape[1] + 1) - 1)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        orden = VAR(datos).select_order(maxlags=maximo, trend=tendencia)
    tabla = pd.DataFrame({CRITERIOS[c]: getattr(orden, "ics")[c] for c in CRITERIOS},
                         index=pd.RangeIndex(0, maximo + 1, name="rezagos"))
    elegidos = {CRITERIOS[c]: int(orden.selected_orders[c]) for c in CRITERIOS}
    return tabla, elegidos


def raices(res) -> np.ndarray:
    """Módulo de los valores propios de la matriz compañera: el VAR es estable si todos son menores que uno."""
    k, p = res.neqs, res.k_ar
    companera = np.zeros((k * p, k * p))
    companera[:k, :] = np.hstack(list(res.coefs))
    if p > 1:
        companera[k:, :-k] = np.eye(k * (p - 1))
    return np.sort(np.abs(np.linalg.eigvals(companera)))[::-1]


def granger(res) -> pd.DataFrame:
    """p-valor de la prueba F de que la columna no causa en el sentido de Granger a la fila."""
    nombres = res.names
    tabla = pd.DataFrame(np.nan, index=nombres, columns=nombres)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for causada in nombres:
            for causante in nombres:
                if causada != causante:
                    tabla.loc[causada, causante] = res.test_causality(causada, [causante], kind="f").pvalue
    return tabla


def diagnostico(res, rezagos_blancura: int | None = None) -> pd.DataFrame:
    """Blancura de los residuos (Portmanteau), normalidad y estabilidad."""
    filas = []
    rezagos_blancura = rezagos_blancura or max(res.k_ar + 2, min(12, res.nobs // 5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            blancura = res.test_whiteness(nlags=rezagos_blancura, adjusted=True)
            filas.append(("Portmanteau ajustado", float(blancura.pvalue), f"{rezagos_blancura} rezagos",
                          "Residuos sin autocorrelación"))
        except (ValueError, np.linalg.LinAlgError):
            pass
        normalidad = res.test_normality()
        filas.append(("Normalidad (Jarque-Bera multivariado)", float(normalidad.pvalue), "", "Residuos normales"))
    modulo = raices(res)[0]
    filas.append(("Raíz más grande, en módulo", float(modulo), "estable" if modulo < 1 else "inestable",
                  "Menor que 1: el VAR es estable"))
    return pd.DataFrame(filas, columns=["prueba", "valor", "detalle", "lectura"]).set_index("prueba")


@dataclass
class Identificacion:
    esquema: str
    impacto: np.ndarray  # matriz B completa, k x k: u_t = B e_t
    choque: int  # columna del shock de interés
    respuestas: np.ndarray  # [h, variable, shock] del modelo central
    muestras: np.ndarray | None = None  # respuestas al shock de interés de cada muestra o rotación: [n, h, variable]
    extra: dict = field(default_factory=dict)


def _completar_base(q: np.ndarray, columna: int, generador: np.random.Generator) -> np.ndarray:
    """Matriz ortogonal cuya columna ``columna`` es el vector unitario q."""
    k = len(q)
    aleatoria = generador.standard_normal((k, k))
    aleatoria[:, 0] = q
    base, _ = np.linalg.qr(aleatoria)
    base[:, 0] *= np.sign(base[:, 0] @ q)
    orden = list(range(1, k))
    orden.insert(columna, 0)
    return base[:, orden]


def identificar_cholesky(res, horizonte: int, choque: int, repeticiones: int = 0, semilla: int = 0) -> Identificacion:
    """Identificación recursiva, con bandas por bootstrap de residuos si ``repeticiones`` > 0."""
    impacto = ec.impacto_cholesky(res)
    respuestas = ec.impulso_respuesta(res, impacto, horizonte)
    ident = Identificacion("cholesky", impacto, choque, respuestas)
    if repeticiones > 0:
        datos = pd.DataFrame(res.model.endog, columns=res.names, index=res.model.data.row_labels)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            muestras = ec.bootstrap_respuestas(datos, res.k_ar, res.trend, ec.impacto_cholesky, horizonte,
                                               repeticiones, semilla)
        ident.muestras = muestras[:, :, :, choque]
    return ident


def identificar_signos(res, horizonte: int, choque: int, signos: dict[int, int], horizonte_signos: int = 0,
                       bloque: list[int] | None = None, aceptadas: int = 1000, semilla: int = 0) -> Identificacion:
    """Un shock identificado por signos. ``choque`` es la variable que el shock mueve "propiamente".

    El modelo central es la rotación más cercana a la mediana punto a punto de todas las aceptadas
    (Fry y Pagan, 2011): así sus respuestas, su descomposición de varianza y la histórica son
    coherentes entre sí, cosa que la mediana punto a punto no garantiza.
    """
    vectores = ec.restricciones_signo(res, signos, horizonte_signos, bloque, aceptadas, semilla=semilla)
    phi = np.asarray(res.ma_rep(horizonte))  # [h, variable, variable]
    todas = np.einsum("hij,aj->ahi", phi, vectores)  # [aceptada, h, variable]
    mediana = np.median(todas, axis=0)
    dispersion = todas.std(axis=0)
    dispersion[dispersion == 0] = 1.0
    distancia = (((todas - mediana) / dispersion) ** 2).sum(axis=(1, 2))
    central = vectores[int(np.argmin(distancia))]
    p = ec.impacto_cholesky(res)
    q = np.linalg.solve(p, central)
    q = q / np.linalg.norm(q)
    impacto = p @ _completar_base(q, choque, np.random.default_rng(semilla))
    respuestas = ec.impulso_respuesta(res, impacto, horizonte)
    return Identificacion("signos", impacto, choque, respuestas, todas, {"aceptadas": len(vectores)})


def respuestas_choque(ident: Identificacion, variable: int | None = None, tamano: float | None = None,
                      confianza: float = 0.68, acumular: list[bool] | None = None) -> dict:
    """Respuestas al shock de interés [h, variable], con bandas y, si se pide, normalizadas y acumuladas.

    Con ``tamano``, el shock se escala para que ``variable`` se mueva ``tamano`` unidades en el
    impacto. Cada muestra se escala por su propio impacto, y se descartan las que casi no mueven
    esa variable (menos de un quinto de la mediana), porque escalarlas daría respuestas explosivas.
    """
    central = ident.respuestas[:, :, ident.choque].copy()
    muestras = None if ident.muestras is None else ident.muestras.copy()
    descartadas = 0
    if tamano is not None and variable is not None:
        base = central[0, variable]
        if abs(base) < 1e-12:
            raise ValueError("El shock no mueve esa variable en el impacto: elige otra para normalizar.")
        central *= tamano / base
        if muestras is not None:
            impactos = muestras[:, 0, variable]
            umbral = 0.2 * np.median(np.abs(impactos))
            utiles = (np.abs(impactos) >= umbral) & (np.sign(impactos) == np.sign(base))
            descartadas = int((~utiles).sum())
            muestras = muestras[utiles] * (tamano / impactos[utiles])[:, None, None]
    if acumular is not None and any(acumular):
        mascara = np.asarray(acumular)
        central = np.where(mascara, np.cumsum(central, axis=0), central)
        if muestras is not None:
            muestras = np.where(mascara, np.cumsum(muestras, axis=1), muestras)
    salida = {"central": central, "inferior": None, "superior": None, "mediana": None, "descartadas": descartadas,
              "muestras": 0 if muestras is None else len(muestras)}
    if muestras is not None and len(muestras):
        cola = (1 - confianza) / 2
        salida["inferior"] = np.quantile(muestras, cola, axis=0)
        salida["superior"] = np.quantile(muestras, 1 - cola, axis=0)
        salida["mediana"] = np.median(muestras, axis=0)
    return salida


def descomposicion_varianza(ident: Identificacion) -> np.ndarray:
    """[h, variable, shock]. Con signos, solo la columna del shock identificado tiene interpretación."""
    return ec.descomposicion_varianza(ident.respuestas)


def descomposicion_historica(res, ident: Identificacion) -> tuple[pd.DataFrame, np.ndarray]:
    return ec.descomposicion_historica(res, ident.impacto)


def nombres_choques(nombres: list[str], ident: Identificacion) -> list[str]:
    if ident.esquema == "cholesky":
        return [f"Shock de {n}" for n in nombres]
    return [f"Shock identificado ({nombres[ident.choque]})" if j == ident.choque else "Resto de los shocks"
            for j in range(len(nombres))]


def historica_agrupada(res, ident: Identificacion, variable: int, nombres: list[str] | None = None) -> pd.DataFrame:
    """Contribuciones de cada shock a una variable, desviada de su trayectoria base.

    Con signos, los shocks no identificados se suman en "resto de los shocks".
    """
    base, contribuciones = descomposicion_historica(res, ident)
    nombres = nombres_choques(list(nombres or res.names), ident)
    tabla = pd.DataFrame(contribuciones[:, variable, :], index=base.index, columns=range(len(nombres)))
    if ident.esquema == "signos":
        otros = [j for j in range(len(nombres)) if j != ident.choque]
        tabla = pd.DataFrame({nombres[ident.choque]: tabla[ident.choque], "Resto de los shocks": tabla[otros].sum(axis=1)})
    else:
        tabla.columns = nombres
    tabla["observado menos base"] = res.model.endog[res.k_ar:, variable] - base.iloc[:, variable].to_numpy()
    return tabla
