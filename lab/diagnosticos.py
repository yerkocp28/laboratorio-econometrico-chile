"""Diagnóstico de series antes de estimar: estadísticos, raíz unitaria, autocorrelación y efectos ARCH.

Un modelo de volatilidad necesita una serie estacionaria, sin autocorrelación fuerte en la media
y con agrupamiento de la volatilidad: la prueba ARCH-LM y la autocorrelación de los cuadrados lo
muestran. Un VAR en niveles tolera raíces unitarias, pero un VECM las necesita.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats


def estadisticos(tabla: pd.DataFrame) -> pd.DataFrame:
    """Resumen de cada columna: tamaño, momentos, extremos y normalidad."""
    filas = {}
    for columna, x in tabla.items():
        x = x.dropna()
        jb = stats.jarque_bera(x) if len(x) > 7 else None
        filas[columna] = {
            "datos": len(x), "desde": x.index.min(), "hasta": x.index.max(), "media": x.mean(), "desviación": x.std(),
            "asimetría": stats.skew(x), "curtosis exceso": stats.kurtosis(x), "mínimo": x.min(), "máximo": x.max(),
            "p-valor Jarque-Bera": jb.pvalue if jb is not None else np.nan,
        }
    return pd.DataFrame(filas).T


def raiz_unitaria(tabla: pd.DataFrame) -> pd.DataFrame:
    """ADF (nula: raíz unitaria) y KPSS (nula: estacionaria). Cuando coinciden, la conclusión es sólida."""
    from statsmodels.tsa.stattools import adfuller, kpss

    filas = {}
    for columna, x in tabla.items():
        x = x.dropna()
        if len(x) < 20 or x.std() == 0:
            filas[columna] = {"p-valor ADF": np.nan, "p-valor KPSS": np.nan, "conclusión": "pocos datos"}
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p_adf = adfuller(x, autolag="AIC")[1]
            p_kpss = kpss(x, regression="c", nlags="auto")[1]
        if p_adf < 0.05 and p_kpss >= 0.05:
            conclusion = "estacionaria"
        elif p_adf >= 0.05 and p_kpss < 0.05:
            conclusion = "raíz unitaria"
        else:
            conclusion = "no concluyente"
        filas[columna] = {"p-valor ADF": p_adf, "p-valor KPSS": p_kpss, "conclusión": conclusion}
    return pd.DataFrame(filas).T


def autocorrelaciones(x: pd.Series, rezagos: int = 20) -> pd.DataFrame:
    """Autocorrelación simple y parcial de la serie y de sus cuadrados, con la banda de 95%."""
    from statsmodels.tsa.stattools import acf, pacf

    x = x.dropna()
    rezagos = int(min(rezagos, max(1, len(x) // 4)))
    centrada = x - x.mean()
    return pd.DataFrame({
        "acf": acf(x, nlags=rezagos, fft=True)[1:],
        "pacf": pacf(x, nlags=rezagos, method="ywm")[1:],
        "acf cuadrados": acf(centrada**2, nlags=rezagos, fft=True)[1:],
        "banda": 1.96 / np.sqrt(len(x)),
    }, index=pd.Index(range(1, rezagos + 1), name="rezago"))


def ljung_box(x: pd.Series, rezagos: tuple[int, ...] = (5, 10, 20)) -> pd.DataFrame:
    """Ljung-Box sobre la serie (autocorrelación) y sobre sus cuadrados (efectos ARCH)."""
    from statsmodels.stats.diagnostic import acorr_ljungbox

    x = x.dropna()
    rezagos = tuple(r for r in rezagos if r < len(x) // 2) or (max(1, len(x) // 4),)
    nivel = acorr_ljungbox(x, lags=list(rezagos))
    cuadrados = acorr_ljungbox((x - x.mean()) ** 2, lags=list(rezagos))
    return pd.DataFrame({"p-valor serie": nivel["lb_pvalue"].to_numpy(),
                         "p-valor cuadrados": cuadrados["lb_pvalue"].to_numpy()},
                        index=pd.Index(rezagos, name="rezagos"))


def arch_lm(x: pd.Series, rezagos: int = 5) -> dict:
    """Prueba ARCH-LM de Engle: la nula es que no hay agrupamiento de la volatilidad."""
    from statsmodels.stats.diagnostic import het_arch

    x = x.dropna()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        lm, p_lm, _, _ = het_arch(x - x.mean(), nlags=rezagos)
    return {"estadístico": float(lm), "p-valor": float(p_lm), "rezagos": rezagos}


def correlaciones_cruzadas(a: pd.Series, b: pd.Series, desfases: range = range(-3, 4)) -> pd.Series:
    """Correlación de a en t con b en t + k. El máximo en k distinto de cero delata un desfase de fechas."""
    juntas = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    return pd.Series({k: juntas["a"].corr(juntas["b"].shift(-k)) for k in desfases}, name="correlación")


def proporcion_ceros(x: pd.Series) -> float:
    x = x.dropna()
    return float((x == 0).mean()) if len(x) else np.nan


def alertas(x: pd.Series, uso: str, frecuencia: str, nombre: str) -> list[tuple[str, str]]:
    """Advertencias sobre la serie para el uso elegido: (nivel, texto), con nivel "alto" o "medio"."""
    avisos = []
    x = x.dropna()
    n = len(x)
    if uso == "volatilidad":
        minimo = 500 if frecuencia == "D" else 120
        if n < minimo:
            avisos.append(("alto", f"{nombre}: {n} datos. Un GARCH necesita idealmente más de {minimo}: con menos, "
                                   "la persistencia queda mal estimada."))
        ceros = proporcion_ceros(x)
        if ceros > 0.3:
            avisos.append(("alto", f"{nombre}: {ceros:.0%} de los cambios son cero. Es una serie escalonada, como la TPM: "
                                   "su volatilidad no es la de un precio de mercado."))
        if n > 30:
            unidad = raiz_unitaria(x.to_frame("x")).loc["x", "conclusión"]
            if unidad == "raíz unitaria":
                avisos.append(("alto", f"{nombre}, tal como entra al modelo, parece tener raíz unitaria. Si está en "
                                       "niveles, usa cambios o retornos; si ya son cambios, la muestra puede ser corta."))
            try:
                if arch_lm(x)["p-valor"] > 0.10:
                    avisos.append(("medio", f"{nombre}: la prueba ARCH-LM no detecta agrupamiento de la volatilidad "
                                            "(p > 0,10). Un GARCH puede no mejorar a una volatilidad constante."))
            except (ValueError, np.linalg.LinAlgError):
                pass
    return avisos
