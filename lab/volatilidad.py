"""Modelos de volatilidad univariada: EWMA de RiskMetrics y la familia GARCH.

- **EWMA.** sigma2_t = lam sigma2_{t-1} + (1 - lam) x2_{t-1}. Un solo parámetro, sin reversión a
  una media de largo plazo: un shock pesa para siempre, aunque cada vez menos.
- **GARCH(p, q).** sigma2_t = omega + sum alfa_i e2_{t-i} + sum beta_j sigma2_{t-j}. La volatilidad
  vuelve a su nivel de largo plazo omega / (1 - persistencia).
- **GJR-GARCH.** Agrega gamma 1[e_{t-1} < 0] e2_{t-1}: las caídas suben la volatilidad más que las alzas.
- **EGARCH.** Modela el logaritmo de la varianza: no necesita restricciones de signo y captura la
  asimetría con el signo del shock estandarizado.

La estimación usa ``arch``. Aquí está lo que se agrega para el laboratorio: escala automática de la
serie, persistencia, vida media y volatilidad de largo plazo de cada modelo, curva de impacto de
noticias, diagnóstico de los residuos estandarizados, comparación fuera de muestra con las pérdidas
QLIKE y MSE, la prueba de Diebold-Mariano, el conjunto de confianza de modelos (MCS) y simulación.

La volatilidad del día t usa información hasta t - 1: es un pronóstico a un período.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats

MODELOS = {
    "ewma": "EWMA",
    "garch": "GARCH",
    "gjr": "GJR-GARCH",
    "egarch": "EGARCH",
}
DISTRIBUCIONES = {"normal": "Normal", "t": "t de Student", "skewt": "t asimétrica", "ged": "Error generalizado"}
MEDIAS = {"Zero": "Cero", "Constant": "Constante", "AR": "AR(1)"}


@dataclass
class Ajuste:
    """Resultado de un modelo de volatilidad, en las unidades de la serie."""

    clave: str
    nombre: str
    sigma: pd.Series
    z: pd.Series
    parametros: pd.DataFrame
    log_verosimilitud: float
    n_parametros: int
    persistencia: float
    varianza_largo_plazo: float
    distribucion: str
    convergio: bool = True
    escala: float = 1.0
    media: float = 0.0
    resultado: object = None  # resultado de arch, para pronosticar
    lam: float | None = None
    extra: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.z.notna().sum())

    @property
    def aic(self) -> float:
        return -2 * self.log_verosimilitud + 2 * self.n_parametros

    @property
    def bic(self) -> float:
        return -2 * self.log_verosimilitud + math.log(max(self.n, 1)) * self.n_parametros

    @property
    def vida_media(self) -> float:
        p = self.persistencia
        return float(np.log(0.5) / np.log(p)) if 0 < p < 1 else np.inf

    @property
    def vol_largo_plazo(self) -> float:
        v = self.varianza_largo_plazo
        return float(np.sqrt(v)) if v is not None and np.isfinite(v) and v > 0 else np.nan


def factor_escala(x: pd.Series) -> float:
    """Potencia de 10 que deja la desviación de la serie entre 1 y 10, donde ``arch`` optimiza bien."""
    desviacion = float(np.nanstd(x))
    if not np.isfinite(desviacion) or desviacion == 0 or 1 <= desviacion < 1000:
        return 1.0
    return float(10.0 ** (-math.floor(math.log10(desviacion))))


# --- EWMA -----------------------------------------------------------------------------------


def _varianza_ewma(x: np.ndarray, lam: float, inicial: float) -> np.ndarray:
    varianza = np.empty(len(x))
    varianza[0] = inicial
    for t in range(1, len(x)):
        varianza[t] = lam * varianza[t - 1] + (1 - lam) * x[t - 1] ** 2
    return varianza


def _verosimilitud_normal(x: np.ndarray, varianza: np.ndarray) -> float:
    return float(-0.5 * np.sum(np.log(2 * np.pi) + np.log(varianza) + x**2 / varianza))


def ajustar_ewma(x: pd.Series, lam: float = 0.94, estimar: bool = False, inicio: int = 30) -> Ajuste:
    """EWMA con media cero. Con ``estimar=True``, lambda maximiza la verosimilitud normal."""
    valores = x.to_numpy(dtype=float)
    inicial = float(np.mean(valores[: min(len(valores), inicio)] ** 2))
    if estimar:
        objetivo = lambda l: -_verosimilitud_normal(valores[1:], _varianza_ewma(valores, l, inicial)[1:])  # noqa: E731
        lam = float(optimize.minimize_scalar(objetivo, bounds=(0.80, 0.9995), method="bounded").x)
    varianza = _varianza_ewma(valores, lam, inicial)
    sigma = pd.Series(np.sqrt(varianza), index=x.index, name="EWMA")
    log_v = _verosimilitud_normal(valores[1:], varianza[1:])
    parametros = pd.DataFrame({"coeficiente": [lam], "error estándar": [np.nan], "estadístico t": [np.nan],
                               "p-valor": [np.nan]}, index=["lambda"])
    return Ajuste("ewma", f"EWMA (λ = {lam:.3f})", sigma, (x / sigma).rename("z"), parametros, log_v,
                  1 if estimar else 0, lam, np.nan, "normal", lam=lam)


# --- Familia GARCH ----------------------------------------------------------------------------


def especificacion(modelo: str, p: int = 1, q: int = 1, dist: str = "t", media: str = "Constant") -> dict:
    vol, o = {"garch": ("GARCH", 0), "gjr": ("GARCH", 1), "egarch": ("EGARCH", 1)}[modelo]
    espec = {"mean": media, "vol": vol, "p": p, "o": o, "q": q, "dist": dist, "rescale": False}
    if media == "AR":
        espec["lags"] = 1
    return espec


def nombre_modelo(modelo: str, p: int = 1, q: int = 1, dist: str = "t") -> str:
    if modelo == "ewma":
        return "EWMA"
    sufijo = {"normal": "", "t": " t", "skewt": " t asim.", "ged": " GED"}[dist]
    return f"{MODELOS[modelo]}({p},{q}){sufijo}"


def _parametro(par: pd.Series, prefijo: str) -> float:
    return float(sum(v for k, v in par.items() if k.startswith(prefijo)))


def persistencia(par: pd.Series, modelo: str, kappa: float = 0.5) -> float:
    """Suma que mide cuánto dura un shock de varianza. En el GJR, gamma pesa por la probabilidad de un shock negativo."""
    if modelo == "egarch":
        return _parametro(par, "beta[")
    return _parametro(par, "alpha[") + _parametro(par, "beta[") + kappa * _parametro(par, "gamma[")


def varianza_largo_plazo(par: pd.Series, modelo: str) -> float:
    p = persistencia(par, modelo)
    omega = float(par["omega"])
    if modelo == "egarch":
        return float(np.exp(omega / (1 - p))) if p < 1 else np.inf
    return omega / (1 - p) if p < 1 else np.inf


def _desescalar(parametros: pd.DataFrame, f: float, modelo: str, beta: float) -> pd.DataFrame:
    """Lleva la media y omega a la escala de la serie original; los demás parámetros no cambian."""
    if f == 1.0:
        return parametros
    salida = parametros.copy()
    for nombre in salida.index:
        if nombre in ("mu", "Const"):
            salida.loc[nombre, ["coeficiente", "error estándar"]] /= f
        elif nombre == "omega" and modelo != "egarch":
            salida.loc[nombre, ["coeficiente", "error estándar"]] /= f**2
        elif nombre == "omega":
            salida.loc[nombre, "coeficiente"] -= 2 * (1 - beta) * math.log(f)
    return salida


def ajustar(x: pd.Series, modelo: str, p: int = 1, q: int = 1, dist: str = "t", media: str = "Constant",
            lam: float = 0.94, estimar_lambda: bool = False) -> Ajuste:
    """Estima un modelo de volatilidad sobre la serie ``x`` (cambios o retornos)."""
    if modelo == "ewma":
        return ajustar_ewma(x, lam, estimar_lambda)
    from arch import arch_model

    f = factor_escala(x)
    espec = especificacion(modelo, p, q, dist, media)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = arch_model(x * f, **espec).fit(disp="off", show_warning=False, options={"maxiter": 500})
    par = res.params
    parametros = pd.DataFrame({"coeficiente": par, "error estándar": res.std_err, "estadístico t": res.tvalues,
                               "p-valor": res.pvalues})
    pers = persistencia(par, modelo)
    parametros = _desescalar(parametros, f, modelo, _parametro(par, "beta["))
    sigma = (res.conditional_volatility / f).rename(nombre_modelo(modelo, p, q, dist))
    v_largo = varianza_largo_plazo(par, modelo) / f**2
    mu = float(par.get("mu", par.get("Const", 0.0))) / f
    n = int(res.nobs)
    return Ajuste(modelo, nombre_modelo(modelo, p, q, dist), sigma, res.std_resid.rename("z"), parametros,
                  float(res.loglikelihood) + n * math.log(f), len(par), pers, v_largo, dist,
                  convergio=res.convergence_flag == 0, escala=f, media=mu, resultado=res)


def ajustar_varios(x: pd.Series, modelos: list[str], p: int = 1, q: int = 1, dist: str = "t",
                   media: str = "Constant", lam: float = 0.94, estimar_lambda: bool = False) -> dict[str, Ajuste]:
    return {m: ajustar(x, m, p, q, dist, media, lam, estimar_lambda) for m in modelos}


def comparar(ajustes: dict[str, Ajuste], frecuencia: str = "D") -> pd.DataFrame:
    """Tabla comparativa: verosimilitud, criterios de información, persistencia y volatilidades."""
    from lab.datos import anualizar

    filas = {}
    for a in ajustes.values():
        filas[a.nombre] = {
            "log-verosimilitud": a.log_verosimilitud, "parámetros": a.n_parametros, "AIC": a.aic, "BIC": a.bic,
            "persistencia": a.persistencia, "vida media": a.vida_media,
            "vol. actual anualizada": anualizar(float(a.sigma.iloc[-1]), frecuencia),
            "vol. largo plazo anualizada": anualizar(a.vol_largo_plazo, frecuencia),
            "convergió": "sí" if a.convergio else "no",
        }
    return pd.DataFrame(filas).T


# --- Lecturas del modelo ------------------------------------------------------------------------


def curva_impacto(a: Ajuste, x: pd.Series, desviaciones: float = 4.0, puntos: int = 81) -> pd.DataFrame:
    """Curva de impacto de noticias: volatilidad de mañana según el shock de hoy.

    Parte con la varianza de ayer en su nivel de largo plazo (o la varianza muestral, en la EWMA)
    y cambia solo el shock de hoy, de -k a +k desviaciones. Una curva asimétrica muestra que las
    caídas y las alzas no pesan lo mismo.
    """
    base = a.varianza_largo_plazo if np.isfinite(a.varianza_largo_plazo) else float(np.var(x))
    s = math.sqrt(base)
    e = np.linspace(-desviaciones * s, desviaciones * s, puntos)
    if a.clave == "ewma":
        varianza = a.lam * base + (1 - a.lam) * e**2
    else:
        par = a.parametros["coeficiente"]
        beta = _parametro(par, "beta[")
        if a.clave == "egarch":
            z = e / s
            omega = float(par["omega"])
            log_v = omega + float(par.get("alpha[1]", 0)) * (np.abs(z) - math.sqrt(2 / math.pi)) + float(
                par.get("gamma[1]", 0)) * z + beta * math.log(base)
            varianza = np.exp(log_v)
        else:
            alfa1, gamma1 = float(par.get("alpha[1]", 0)), float(par.get("gamma[1]", 0))
            resto = _parametro(par, "alpha[") - alfa1 + 0.5 * (_parametro(par, "gamma[") - gamma1)
            varianza = float(par["omega"]) + (alfa1 + gamma1 * (e < 0)) * e**2 + (resto + beta) * base
    return pd.DataFrame({"shock": e, "volatilidad": np.sqrt(varianza)})


def pronostico(a: Ajuste, horizonte: int = 20) -> pd.Series:
    """Volatilidad pronosticada para cada período futuro, h = 1, ..., horizonte."""
    if a.clave == "ewma":
        x_ultimo = float(a.z.iloc[-1] * a.sigma.iloc[-1])
        siguiente = math.sqrt(a.lam * a.sigma.iloc[-1] ** 2 + (1 - a.lam) * x_ultimo**2)
        return pd.Series(siguiente, index=pd.RangeIndex(1, horizonte + 1, name="h"))
    metodo = "simulation" if a.clave == "egarch" and horizonte > 1 else "analytic"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pron = a.resultado.forecast(horizon=horizonte, reindex=False, method=metodo, simulations=2000)
    varianza = pron.variance.iloc[-1].to_numpy() / a.escala**2
    return pd.Series(np.sqrt(varianza), index=pd.RangeIndex(1, horizonte + 1, name="h"))


def diagnostico_residuos(a: Ajuste) -> pd.DataFrame:
    """Pruebas sobre los residuos estandarizados: si el modelo es bueno, no deben quedar efectos ARCH."""
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

    z = a.z.dropna()
    lb = acorr_ljungbox(z, lags=[10])
    lb2 = acorr_ljungbox(z**2, lags=[10])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        lm = het_arch(z, nlags=5)
    jb = stats.jarque_bera(z)
    filas = [
        ("Ljung-Box residuos, 10 rezagos", float(lb["lb_pvalue"].iloc[0]), "Sin autocorrelación en la media"),
        ("Ljung-Box cuadrados, 10 rezagos", float(lb2["lb_pvalue"].iloc[0]), "Sin efectos ARCH remanentes"),
        ("ARCH-LM, 5 rezagos", float(lm[1]), "Sin efectos ARCH remanentes"),
        ("Jarque-Bera", float(jb.pvalue), "Residuos normales"),
    ]
    tabla = pd.DataFrame(filas, columns=["prueba", "p-valor", "hipótesis nula"]).set_index("prueba")
    tabla["asimetría"] = [np.nan, np.nan, np.nan, float(stats.skew(z))]
    tabla["curtosis exceso"] = [np.nan, np.nan, np.nan, float(stats.kurtosis(z))]
    return tabla


def cuantiles_qq(a: Ajuste, puntos: int = 200) -> pd.DataFrame:
    """Cuantiles teóricos de la distribución estimada frente a los empíricos de los residuos estandarizados."""
    z = np.sort(a.z.dropna().to_numpy())
    pits = (np.arange(1, len(z) + 1) - 0.5) / len(z)
    if a.resultado is not None:
        distribucion = a.resultado.model.distribution
        nombres = distribucion.parameter_names()
        teoricos = distribucion.ppf(pits, a.resultado.params[nombres].to_numpy() if nombres else None)
    else:
        teoricos = stats.norm.ppf(pits)
    indices = np.unique(np.linspace(0, len(z) - 1, min(puntos, len(z))).astype(int))
    return pd.DataFrame({"teórico": np.asarray(teoricos)[indices], "empírico": z[indices]})


# --- Comparación fuera de muestra ---------------------------------------------------------------


def cortes_reestimacion(indice: pd.DatetimeIndex, inicio, cada: str) -> list[pd.Timestamp]:
    """Fechas de reestimación: el último dato antes de ``inicio`` y luego cada año, semestre o trimestre."""
    inicio = pd.Timestamp(inicio)
    regla = {"A": "YS", "S": "6MS", "T": "QS", "M": "MS"}[cada]
    fechas = pd.date_range(inicio, indice[-1], freq=regla)
    if len(fechas) == 0 or fechas[0] > inicio:
        fechas = fechas.insert(0, inicio)
    cortes = []
    for fecha in fechas:
        previos = indice[indice < fecha]
        if len(previos):
            cortes.append(previos[-1])
    return sorted(set(cortes))


def _sigma_fija(x: pd.Series, f: float, espec: dict, parametros: pd.Series) -> pd.Series:
    """Volatilidad con parámetros fijos sobre una serie más larga que la de estimación: no mira el futuro."""
    from arch import arch_model

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fijo = arch_model(x * f, **espec).fix(parametros.to_numpy())
    return fijo.conditional_volatility / f


def fuera_de_muestra(x: pd.Series, modelos: list[str], inicio, cada: str = "A", p: int = 1, q: int = 1,
                     dist: str = "t", media: str = "Constant", lam: float = 0.94,
                     estimar_lambda: bool = False) -> dict:
    """Pronósticos de volatilidad a un período, estimados con los datos disponibles en cada corte.

    En cada corte se estima cada modelo con la historia hasta ese día y, con los parámetros fijos,
    se calcula la volatilidad hasta el corte siguiente. La volatilidad del día t solo usa datos
    hasta t - 1, así que cada pronóstico es fuera de muestra. El proxy de la varianza realizada es x².
    """
    cortes = cortes_reestimacion(x.index, inicio, cada)
    if not cortes:
        raise ValueError("El inicio de la prueba deja muy pocos datos para estimar.")
    pronosticos = {}
    for modelo in modelos:
        nombre = nombre_modelo(modelo, p, q, dist)
        if modelo == "ewma":
            l = ajustar_ewma(x.loc[: cortes[0]], lam, estimar_lambda).lam if estimar_lambda else lam
            ajuste = ajustar_ewma(x, l)
            pronosticos[f"EWMA (λ = {l:.3f})"] = ajuste.sigma.loc[x.index > cortes[0]]
            continue
        partes = []
        espec = especificacion(modelo, p, q, dist, media)
        for i, corte in enumerate(cortes):
            siguiente = cortes[i + 1] if i + 1 < len(cortes) else x.index[-1]
            a = ajustar(x.loc[:corte], modelo, p, q, dist, media)
            res = a.resultado
            sigma = _sigma_fija(x.loc[:siguiente], a.escala, espec, res.params)
            partes.append(sigma.loc[(sigma.index > corte) & (sigma.index <= siguiente)])
        pronosticos[nombre] = pd.concat(partes)
    sigmas = pd.DataFrame(pronosticos).dropna()
    realizado = (x.reindex(sigmas.index) ** 2).rename("realizada")
    varianza = sigmas**2
    # QLIKE = log sigma2 + x2 / sigma2 (Patton, 2011): robusta al ruido del proxy x2, castiga más subestimar.
    qlike = np.log(varianza) + varianza.rdiv(realizado, axis=0)
    mse = varianza.rsub(realizado, axis=0) ** 2
    return {"sigmas": sigmas, "realizada": realizado, "qlike": qlike, "mse": mse, "cortes": cortes}


def diebold_mariano(perdida_a: np.ndarray, perdida_b: np.ndarray, horizonte: int = 1) -> dict:
    """Diebold-Mariano sobre el diferencial de pérdidas, con la corrección de Harvey, Leybourne y Newbold.

    Un estadístico negativo indica que el modelo A tiene menor pérdida que el B.
    """
    d = np.asarray(perdida_a, dtype=float) - np.asarray(perdida_b, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return {"estadístico": np.nan, "p-valor": np.nan}
    centrado = d - d.mean()
    gamma = [np.dot(centrado[k:], centrado[: n - k]) / n for k in range(horizonte)]
    varianza = (gamma[0] + 2 * sum(gamma[1:])) / n
    if varianza <= 0:
        return {"estadístico": np.nan, "p-valor": np.nan}
    correccion = np.sqrt((n + 1 - 2 * horizonte + horizonte * (horizonte - 1) / n) / n)
    estadistico = correccion * d.mean() / np.sqrt(varianza)
    return {"estadístico": float(estadistico), "p-valor": float(2 * stats.t.sf(abs(estadistico), df=n - 1))}


def resumen_fuera_de_muestra(resultado: dict, tamano_mcs: float = 0.10, repeticiones: int = 500) -> pd.DataFrame:
    """Pérdida promedio de cada modelo, Diebold-Mariano contra el mejor y el conjunto de confianza de modelos.

    El MCS de Hansen, Lunde y Nason (2011) es el grupo de modelos que no se puede distinguir del
    mejor con la confianza pedida: con muestras cortas puede incluirlos a todos.
    """
    from arch.bootstrap import MCS

    qlike, mse = resultado["qlike"], resultado["mse"]
    mejor = qlike.mean().idxmin()
    filas = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mcs = MCS(qlike, size=tamano_mcs, reps=repeticiones, method="R", seed=0)
        mcs.compute()
    pvalores_mcs = mcs.pvalues["Pvalue"] if "Pvalue" in mcs.pvalues else mcs.pvalues.iloc[:, 0]
    for modelo in qlike.columns:
        dm = diebold_mariano(qlike[modelo].to_numpy(), qlike[mejor].to_numpy()) if modelo != mejor else {
            "estadístico": np.nan, "p-valor": np.nan}
        filas[modelo] = {
            "QLIKE promedio": qlike[modelo].mean(), "MSE promedio": mse[modelo].mean(),
            "QLIKE relativo al mejor": qlike[modelo].mean() - qlike[mejor].mean(),
            "Diebold-Mariano contra el mejor": dm["estadístico"], "p-valor DM": dm["p-valor"],
            "p-valor MCS": float(pvalores_mcs.get(modelo, np.nan)),
            "en el MCS": "sí" if modelo in mcs.included else "no",
        }
    return pd.DataFrame(filas).T.sort_values("QLIKE promedio")


# --- Simulación ---------------------------------------------------------------------------------


def simular(n: int, modelo: str, parametros: dict, dist: str = "t", semilla: int = 0) -> pd.DataFrame:
    """Simula una serie con un GARCH, GJR o EGARCH de parámetros conocidos.

    ``parametros`` usa los nombres de ``arch``: mu, omega, alpha[1], gamma[1], beta[1] y nu
    (o eta y lambda en la t asimétrica). Devuelve los datos y la volatilidad verdadera.
    """
    from arch.univariate import EGARCH, GARCH, ConstantMean, GeneralizedError, Normal, SkewStudent, StudentsT

    generador = np.random.default_rng(semilla)
    distribucion = {"normal": Normal, "t": StudentsT, "skewt": SkewStudent, "ged": GeneralizedError}[dist](
        seed=generador)
    modelo_arch = ConstantMean(None)
    modelo_arch.volatility = EGARCH(p=1, o=1, q=1) if modelo == "egarch" else GARCH(p=1, o=1 if modelo == "gjr" else 0, q=1)
    modelo_arch.distribution = distribucion
    nombres = ["mu", "omega", "alpha[1]"] + (["gamma[1]"] if modelo in ("gjr", "egarch") else []) + ["beta[1]"]
    nombres += {"normal": [], "t": ["nu"], "skewt": ["eta", "lambda"], "ged": ["nu"]}[dist]
    valores = [float(parametros[k]) for k in nombres]
    sim = modelo_arch.simulate(valores, nobs=n, burn=500)
    indice = pd.bdate_range("2000-01-03", periods=n, name="fecha")
    return pd.DataFrame({"datos": sim["data"].to_numpy(), "volatilidad": sim["volatility"].to_numpy()}, index=indice)


def recuperar(simulado: pd.DataFrame, modelo: str, parametros: dict, dist: str = "t") -> pd.DataFrame:
    """Estima el modelo sobre los datos simulados y compara con los parámetros verdaderos."""
    a = ajustar(simulado["datos"], modelo, 1, 1, dist, "Constant")
    estimados = a.parametros
    filas = {}
    for nombre, verdadero in parametros.items():
        if nombre in estimados.index:
            filas[nombre] = {"verdadero": verdadero, "estimado": estimados.loc[nombre, "coeficiente"],
                             "error estándar": estimados.loc[nombre, "error estándar"]}
    tabla = pd.DataFrame(filas).T
    tabla["dentro de ±2 errores"] = np.where(
        (tabla["estimado"] - tabla["verdadero"]).abs() <= 2 * tabla["error estándar"], "sí", "no")
    return tabla
