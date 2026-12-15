"""VaR y Expected Shortfall de una cartera lineal, pronosticados fuera de muestra y evaluados.

La cartera es una suma de exposiciones a factores: el resultado del día es sum w_i x_i, donde x_i
es el cambio del factor (en puntos base o en %) y w_i el resultado por unidad de cambio. Una
exposición en dólares se convierte a pesos con el dólar del día anterior. Los métodos:

- **Simulación histórica:** la cartera de hoy revaluada con los cambios de los factores de una ventana
  móvil, y el cuantil de esos resultados.
- **Normal:** media y desviación de esos mismos resultados.
- **EWMA:** covarianza de RiskMetrics de los factores, con lambda fijo.
- **GARCH de la cartera:** un GARCH t sobre el resultado de la cartera.
- **Simulación histórica filtrada:** el cuantil empírico de los residuos estandarizados del GARCH,
  escalado por la volatilidad de mañana (Barone-Adesi, Giannopoulos y Vosper, 1999).
- **GARCH con correlación constante (CCC)** y **DCC-GARCH:** un GARCH por factor y la correlación
  constante o dinámica, con la función ``garch_dcc_fuera_de_muestra`` de ``cuantbanca``.

El VaR y el ES se expresan como pérdidas positivas. El pronóstico del día t usa datos hasta t - 1.
Las pruebas de Kupiec, Christoffersen y el semáforo de Basilea vienen de ``dsaplicado``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from cuantbanca import econometria as ec
from scipy import stats

from lab import volatilidad

METODOS = {
    "hs": "Simulación histórica",
    "normal": "Normal, ventana móvil",
    "ewma": "EWMA (RiskMetrics)",
    "garch": "GARCH t de la cartera",
    "fhs": "Simulación histórica filtrada",
    "ccc": "GARCH con correlación constante",
    "dcc": "DCC-GARCH",
}
MULTIVARIADOS = {"ewma", "ccc", "dcc"}


def exposiciones_diarias(cambios: pd.DataFrame, exposiciones: dict[str, float], en_dolares: dict[str, bool] | None = None,
                        dolar: pd.Series | None = None) -> pd.DataFrame:
    """Resultado por unidad de cada factor, día a día.

    Una exposición marcada en dólares es una sensibilidad en millones de US$ por unidad del factor
    y se convierte a millones de pesos con el dólar del día anterior, como lo haría la tesorería.
    """
    en_dolares = en_dolares or {}
    w = pd.DataFrame({c: float(exposiciones.get(c, 0.0)) for c in cambios.columns}, index=cambios.index)
    if any(en_dolares.get(c) for c in cambios.columns):
        if dolar is None:
            raise ValueError("Las exposiciones en dólares necesitan el dólar observado.")
        previo = dolar.reindex(dolar.index.union(cambios.index)).ffill().shift(1).reindex(cambios.index)
        for c in cambios.columns:
            if en_dolares.get(c):
                w[c] = w[c] * previo
    return w


def resultado_cartera(cambios: pd.DataFrame, w: pd.DataFrame) -> pd.Series:
    return (cambios * w).sum(axis=1).rename("resultado")


def _es_normal(sigma, nivel: float, media=0.0):
    z = stats.norm.ppf(nivel)
    return sigma * stats.norm.pdf(z) / (1 - nivel) - media


def _escenarios(cambios: pd.DataFrame, w: pd.DataFrame, ventana: int):
    """Resultados de la cartera de hoy con los cambios de los últimos ``ventana`` días: revaluación histórica."""
    x, pesos = cambios.to_numpy(), w.to_numpy()
    for t in range(ventana, len(cambios)):
        if np.isfinite(pesos[t]).all():
            yield t, x[t - ventana: t] @ pesos[t]


def _historico(cambios: pd.DataFrame, w: pd.DataFrame, nivel: float, ventana: int) -> pd.DataFrame:
    filas, fechas = [], []
    corte = max(1, int(np.floor(ventana * (1 - nivel))))
    for t, escenarios in _escenarios(cambios, w, ventana):
        ordenados = np.sort(escenarios)
        filas.append((-np.quantile(escenarios, 1 - nivel), -ordenados[:corte].mean()))
        fechas.append(cambios.index[t])
    return pd.DataFrame(filas, index=fechas, columns=["var", "es"])


def _normal(cambios: pd.DataFrame, w: pd.DataFrame, nivel: float, ventana: int) -> pd.DataFrame:
    filas, fechas = [], []
    z = stats.norm.ppf(nivel)
    for t, escenarios in _escenarios(cambios, w, ventana):
        media, sigma = escenarios.mean(), escenarios.std(ddof=1)
        filas.append((z * sigma - media, _es_normal(sigma, nivel, media)))
        fechas.append(cambios.index[t])
    return pd.DataFrame(filas, index=fechas, columns=["var", "es"])


def _ewma(cambios: pd.DataFrame, w: pd.DataFrame, nivel: float, lam: float) -> pd.DataFrame:
    covarianzas = ec.covarianza_ewma(cambios.to_numpy(), lam)
    sigma = np.sqrt(np.einsum("ti,tij,tj->t", w.to_numpy(), covarianzas, w.to_numpy()))
    z = stats.norm.ppf(nivel)
    return pd.DataFrame({"var": z * sigma, "es": _es_normal(sigma, nivel)}, index=cambios.index).iloc[60:]


def _garch_cartera(r: pd.Series, nivel: float, cortes: list, filtrada: bool) -> pd.DataFrame:
    """GARCH(1,1) t sobre el resultado, reestimado en cada corte y extendido con parámetros fijos."""
    espec = volatilidad.especificacion("garch", 1, 1, "t", "Constant")
    bloques = []
    for i, corte in enumerate(cortes):
        siguiente = cortes[i + 1] if i + 1 < len(cortes) else r.index[-1]
        a = volatilidad.ajustar(r.loc[:corte], "garch", 1, 1, "t", "Constant")
        sigma = volatilidad._sigma_fija(r.loc[:siguiente], a.escala, espec, a.resultado.params)
        prueba = (sigma.index > corte) & (sigma.index <= siguiente)
        s = sigma.loc[prueba]
        mu = a.media
        if filtrada:
            z = ((r.loc[:corte] - mu) / sigma.loc[:corte]).dropna().to_numpy()
            q = np.quantile(z, 1 - nivel)
            cola = z[z <= q]
            var = -(mu + q * s)
            es = -(mu + cola.mean() * s)
        else:
            nu = max(float(a.resultado.params["nu"]), 2.1)
            ajuste = np.sqrt((nu - 2) / nu)
            q = stats.t.ppf(nivel, nu)
            var = q * ajuste * s - mu
            es = stats.t.pdf(q, nu) * (nu + q**2) / ((nu - 1) * (1 - nivel)) * ajuste * s - mu
        bloques.append(pd.DataFrame({"var": var, "es": es}))
    return pd.concat(bloques)


def _garch_correlacion(cambios: pd.DataFrame, w: pd.DataFrame, nivel: float, cortes: list) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        salida = ec.garch_dcc_fuera_de_muestra(cambios, cortes)
    sigmas = salida["volatilidades"][list(cambios.columns)]
    pesos = w.reindex(sigmas.index).to_numpy()
    z = stats.norm.ppf(nivel)
    resultado = {}
    for clave, correlaciones in (("dcc", salida["dcc"]), ("ccc", salida["ccc"])):
        s = ec.volatilidad_cartera(pesos, sigmas.to_numpy(), correlaciones)
        resultado[clave] = pd.DataFrame({"var": z * s, "es": _es_normal(s, nivel)}, index=sigmas.index)
    resultado["parametros_dcc"] = salida["parametros_dcc"]
    resultado["volatilidades"] = sigmas
    resultado["correlaciones_dcc"] = salida["dcc"]
    return resultado


def pronosticar(cambios: pd.DataFrame, exposiciones: dict[str, float], metodos: list[str], nivel: float = 0.99,
                inicio=None, ventana: int = 250, lam: float = 0.94, cada: str = "A",
                en_dolares: dict[str, bool] | None = None, dolar: pd.Series | None = None,
                cortes: list | None = None) -> dict:
    """VaR y ES de cada método para cada día de la prueba, desde ``inicio``.

    ``cortes`` permite fijar las fechas de reestimación; si no, se calculan desde ``inicio`` con
    la frecuencia ``cada``.
    """
    w = exposiciones_diarias(cambios, exposiciones, en_dolares, dolar)
    r = resultado_cartera(cambios, w)
    if cortes is None:
        inicio = pd.Timestamp(inicio) if inicio is not None else r.index[min(len(r) - 1, max(ventana, len(r) // 3))]
        if (r.index < inicio).sum() < 250:
            raise ValueError("Deja al menos 250 datos antes del inicio de la prueba para estimar.")
        cortes = volatilidad.cortes_reestimacion(r.index, inicio, cada)
    else:
        cortes = [r.index[r.index <= pd.Timestamp(c)][-1] for c in cortes if (r.index <= pd.Timestamp(c)).any()]
    pronosticos, extra = {}, {}
    for metodo in metodos:
        if metodo == "hs":
            pronosticos[metodo] = _historico(cambios, w, nivel, ventana)
        elif metodo == "normal":
            pronosticos[metodo] = _normal(cambios, w, nivel, ventana)
        elif metodo == "ewma":
            pronosticos[metodo] = _ewma(cambios, w, nivel, lam)
        elif metodo in ("garch", "fhs"):
            pronosticos[metodo] = _garch_cartera(r, nivel, cortes, filtrada=metodo == "fhs")
    if {"ccc", "dcc"} & set(metodos):
        multiples = _garch_correlacion(cambios, w, nivel, cortes)
        for clave in ("ccc", "dcc"):
            if clave in metodos:
                pronosticos[clave] = multiples[clave]
        extra["parametros_dcc"] = multiples["parametros_dcc"]
    prueba = r.index[r.index > cortes[0]]
    pronosticos = {m: p.reindex(prueba) for m, p in pronosticos.items()}
    return {"resultado": r.loc[prueba], "pronosticos": pronosticos, "nivel": nivel, "cortes": cortes,
            "exposiciones": w.loc[prueba], **extra}


def contribuciones(cambios: pd.DataFrame, w: pd.DataFrame, nivel: float = 0.99) -> pd.DataFrame:
    """Riesgo aislado de cada factor frente al de la cartera: la diferencia es la diversificación."""
    resultado = cambios * w
    z = stats.norm.ppf(nivel)
    tabla = pd.DataFrame({"desviación diaria": resultado.std(), "VaR normal aislado": z * resultado.std()})
    tabla.loc["Suma, sin diversificar"] = tabla.sum()
    total = resultado.sum(axis=1)
    tabla.loc["Cartera"] = [total.std(), z * total.std()]
    return tabla


def z2_acerbi_szekely(r: pd.Series, var: pd.Series, es: pd.Series, nivel: float) -> float:
    """Estadístico Z2 de Acerbi y Székely (2014) para el ES: cerca de 0 si el ES es correcto, positivo si lo subestima."""
    datos = pd.concat([r.rename("r"), var.rename("var"), es.rename("es")], axis=1).dropna()
    excepcion = (datos["r"] < -datos["var"]).astype(float)
    return float((-datos["r"] * excepcion / datos["es"]).sum() / (len(datos) * (1 - nivel)) - 1)


def resumen(resultado: dict) -> pd.DataFrame:
    """Backtesting de cada método: excepciones, Kupiec, Christoffersen, semáforo, severidad y ES."""
    from dsaplicado.riesgo import excepciones, prueba_christoffersen, prueba_kupiec, semaforo_basilea

    r, nivel = resultado["resultado"], resultado["nivel"]
    filas = {}
    for metodo, p in resultado["pronosticos"].items():
        datos = pd.concat([r, p], axis=1).dropna()
        if datos.empty:
            continue
        exc = excepciones(datos["resultado"], datos["var"])
        kup = prueba_kupiec(exc, nivel)
        ind = prueba_christoffersen(exc)
        ultimos = int(exc.iloc[-250:].sum())
        dias = exc.index[exc == 1]
        perdida = -datos.loc[dias, "resultado"]
        filas[METODOS[metodo]] = {
            "días": len(datos), "excepciones": int(kup["excepciones"]), "esperadas": kup["esperadas"],
            "tasa, %": 100 * kup["tasa"], "p-valor Kupiec": kup["p_valor"], "p-valor Christoffersen": ind["p_valor"],
            "excepciones último año": ultimos, "semáforo último año": semaforo_basilea(ultimos),
            "VaR promedio": datos["var"].mean(), "ES promedio": datos["es"].mean(),
            "pérdida media / VaR en excepciones": (perdida / datos.loc[dias, "var"]).mean() if len(dias) else np.nan,
            "Z2 del ES": z2_acerbi_szekely(datos["resultado"], datos["var"], datos["es"], nivel),
        }
    return pd.DataFrame(filas).T
