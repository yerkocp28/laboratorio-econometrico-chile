"""Textos del laboratorio: fichas de cada modelo, glosario y lecturas automáticas de los resultados.

Las fichas llevan la ecuación en LaTeX (la página la dibuja con KaTeX), la idea, los supuestos y las
limitaciones. Las lecturas convierten un resultado en frases con sus números, como hace el monitor
de mercado con la lectura del día.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from lab.formato import con_signo, num


@dataclass(frozen=True)
class Ficha:
    nombre: str
    idea: str
    ecuacion: str
    supuestos: tuple[str, ...]
    limitaciones: tuple[str, ...]
    referencia: str


FICHAS: dict[str, Ficha] = {
    "ewma": Ficha(
        "EWMA de RiskMetrics",
        "La varianza de mañana es un promedio ponderado entre la de hoy y el último cambio al cuadrado. Los pesos "
        "caen geométricamente: con λ = 0,94, el dato de hace un mes pesa la cuarta parte que el de ayer.",
        r"\sigma^2_t = \lambda\,\sigma^2_{t-1} + (1-\lambda)\,x^2_{t-1}",
        ("Media cero.", "Un solo parámetro, igual para todas las series si se usa el valor de RiskMetrics."),
        ("No tiene volatilidad de largo plazo: el pronóstico es plano para cualquier horizonte.",
         "Es un IGARCH sin constante: los shocks nunca se olvidan del todo."),
        "J.P. Morgan/Reuters (1996), RiskMetrics Technical Document.",
    ),
    "garch": Ficha(
        "GARCH(p, q)",
        "La varianza depende de los shocks recientes (α) y de su propio pasado (β), y vuelve a un nivel de largo "
        "plazo. La persistencia α + β dice cuánto dura un shock; su vida media, en cuántos períodos se disipa la mitad.",
        r"\sigma^2_t = \omega + \sum_{i=1}^{q}\alpha_i\,\varepsilon^2_{t-i} + \sum_{j=1}^{p}\beta_j\,\sigma^2_{t-j}"
        r",\qquad \bar\sigma^2 = \frac{\omega}{1-\sum\alpha_i-\sum\beta_j}",
        ("ω > 0, α ≥ 0, β ≥ 0 y persistencia menor que 1 para que exista la varianza de largo plazo.",
         "Shocks estandarizados independientes con la distribución elegida."),
        ("Simétrico: un alza y una caída del mismo tamaño mueven igual la volatilidad.",
         "Con persistencia cerca de 1, la volatilidad de largo plazo queda mal estimada."),
        "Bollerslev (1986), Journal of Econometrics 31.",
    ),
    "gjr": Ficha(
        "GJR-GARCH",
        "Agrega un término que solo se activa con shocks negativos. Si γ > 0, las caídas suben la volatilidad más "
        "que las alzas: el efecto apalancamiento de las acciones. En el dólar el signo suele invertirse.",
        r"\sigma^2_t = \omega + (\alpha + \gamma\,\mathbb{1}[\varepsilon_{t-1}<0])\,\varepsilon^2_{t-1} + \beta\,\sigma^2_{t-1}",
        ("Las mismas del GARCH, con α + γ ≥ 0.", "La persistencia usa γ ponderado por la probabilidad de un shock negativo."),
        ("La asimetría es un salto en cero: el tamaño del shock no cambia la asimetría.",),
        "Glosten, Jagannathan y Runkle (1993), Journal of Finance 48.",
    ),
    "egarch": Ficha(
        "EGARCH",
        "Modela el logaritmo de la varianza, así que no necesita restricciones de signo. γ mide la asimetría con el "
        "signo del shock estandarizado y α su tamaño.",
        r"\ln\sigma^2_t = \omega + \alpha\left(|z_{t-1}| - \sqrt{2/\pi}\right) + \gamma\,z_{t-1} + \beta\ln\sigma^2_{t-1}",
        ("La persistencia es β.", "z es el shock estandarizado, ε / σ."),
        ("El pronóstico a varios períodos no tiene fórmula cerrada: se simula.",
         "La volatilidad de largo plazo que se informa ignora la corrección de Jensen."),
        "Nelson (1991), Econometrica 59.",
    ),
    "dcc": Ficha(
        "Correlación condicional dinámica DCC(1,1)",
        "Primero se estima un GARCH por serie y se estandarizan sus shocks. Luego la matriz Q sigue una recursión "
        "tipo GARCH, y la correlación del día es Q normalizada. a mide cuánto reacciona la correlación a los shocks "
        "conjuntos y b cuánto la recuerda.",
        r"Q_t = (1-a-b)\,\bar Q + a\,z_{t-1}z_{t-1}' + b\,Q_{t-1},\qquad R_t = \mathrm{diag}(Q_t)^{-1/2}\,Q_t\,"
        r"\mathrm{diag}(Q_t)^{-1/2}",
        ("Estimación en dos etapas: los GARCH univariados no dependen de la correlación.", "a, b ≥ 0 y a + b < 1."),
        ("Los mismos a y b para todos los pares.", "Con muchas series, a tiende a cero."),
        "Engle (2002), Journal of Business & Economic Statistics 20.",
    ),
    "var_riesgo": Ficha(
        "VaR y Expected Shortfall",
        "El VaR al 99% es la pérdida que solo se supera uno de cada cien días. El ES es la pérdida promedio en ese "
        "1% de peores días: mide el tamaño de la cola, no solo dónde empieza.",
        r"\mathrm{VaR}_\alpha = -q_{1-\alpha}(R),\qquad \mathrm{ES}_\alpha = -\mathbb{E}[R \mid R \le q_{1-\alpha}(R)]",
        ("El pronóstico de cada día usa datos hasta el día anterior.",
         "La cartera es lineal en los factores: resultado = suma de exposición por cambio."),
        ("Un VaR normal subestima las colas si los cambios tienen curtosis.",
         "Con exposiciones fijas no hay rebalanceo ni gamma."),
        "Comité de Basilea, MAR33 y MAR99 (backtesting).",
    ),
    "kupiec": Ficha(
        "Kupiec, Christoffersen y semáforo",
        "Kupiec contrasta si la tasa de excepciones es la esperada (1% al 99%). Christoffersen, si las excepciones "
        "llegan independientes o en rachas. El semáforo de Basilea cuenta excepciones en 250 días: verde hasta 4, "
        "amarillo de 5 a 9 y rojo desde 10.",
        r"LR_{uc} = -2\ln\frac{(1-p)^{n-x}p^x}{(1-\hat p)^{n-x}\hat p^x} \sim \chi^2_1",
        ("p-valor bajo: el VaR está mal calibrado (Kupiec) o reacciona tarde (Christoffersen).",),
        ("Con pocas excepciones esperadas, las pruebas tienen poca potencia.",),
        "Kupiec (1995); Christoffersen (1998); Comité de Basilea (1996).",
    ),
    "z2": Ficha(
        "Prueba Z2 de Acerbi y Székely",
        "Compara la pérdida en los días de excepción con el ES pronosticado. Si el ES es correcto, Z2 está cerca de "
        "cero; si es positivo, las pérdidas en la cola son mayores que lo pronosticado.",
        r"Z_2 = \sum_t \frac{-R_t\,\mathbb{1}_t}{T\,(1-\alpha)\,\mathrm{ES}_t} - 1",
        ("Para α = 97,5%, el valor crítico al 5% está cerca de 0,7 en muchas distribuciones.",),
        ("Su distribución depende del modelo: el valor crítico es una guía, no una tabla.",),
        "Acerbi y Székely (2014), Risk.",
    ),
    "svar": Ficha(
        "VAR estructural",
        "Un VAR describe cómo cada variable depende de los rezagos de todas. Sus residuos están correlacionados: "
        "para hablar de un shock de la TPM hay que identificarlo. La identificación recursiva supone que una "
        "variable no reacciona en el mismo período a las que vienen después en el orden.",
        r"y_t = c + \sum_{i=1}^{p} A_i\,y_{t-i} + u_t,\qquad u_t = B\,e_t,\qquad \mathbb{E}[e_te_t'] = I",
        ("Estabilidad: todas las raíces de la matriz compañera dentro del círculo unitario.",
         "Con identificación recursiva, B es el factor de Cholesky de la covarianza de u."),
        ("El orden es un supuesto, no un resultado: cámbialo para ver qué conclusiones son robustas.",
         "Las bandas por bootstrap ignoran la incertidumbre del número de rezagos."),
        "Sims (1980); Kilian y Lütkepohl (2017), Structural Vector Autoregressive Analysis.",
    ),
    "signos": Ficha(
        "Restricciones de signo",
        "En vez de un orden, se pide que el shock mueva ciertas variables en cierta dirección durante los primeros "
        "períodos. Se prueban rotaciones al azar del factor de Cholesky y se guardan las que cumplen: el resultado "
        "es un conjunto de modelos, no uno.",
        r"B = P\,Q,\quad Q'Q = I,\qquad \text{se aceptan las } Q \text{ con } \mathrm{signo}(\Phi_h B_{\cdot j}) "
        r"\text{ pedido para } h \le H",
        ("Con un bloque, solo se rotan sus columnas: las variables anteriores no responden en el impacto.",),
        ("La banda mezcla incertidumbre de identificación, no de estimación.",
         "La mediana punto a punto no es un modelo: las descomposiciones usan el modelo más cercano a ella."),
        "Rubio-Ramírez, Waggoner y Zha (2010); Fry y Pagan (2011).",
    ),
    "fevd": Ficha(
        "Descomposición de varianza e histórica",
        "La descomposición de varianza reparte el error de pronóstico de cada variable entre los shocks. La "
        "histórica reparte su trayectoria observada: cuánto de cada movimiento vino de cada shock.",
        r"y_t = \text{base}_t + \sum_j \sum_{s=0}^{t-1} \Phi_s\,B_{\cdot j}\,e_{j,t-s}",
        ("Shocks ortogonales de varianza uno.",),
        ("Con signos, solo el shock identificado tiene interpretación: el resto se agrupa.",),
        "Kilian y Lütkepohl (2017), capítulo 4.",
    ),
    "johansen": Ficha(
        "Cointegración de Johansen y VECM",
        "Varias series con raíz unitaria pueden moverse juntas en el largo plazo: una combinación de ellas es "
        "estacionaria. El VECM separa esa relación (β) de la velocidad con que cada variable corrige los "
        "desequilibrios (α).",
        r"\Delta y_t = \alpha\,(\beta' y_{t-1} + c) + \sum_{i=1}^{k}\Gamma_i\,\Delta y_{t-i} + \varepsilon_t",
        ("Constante restringida al espacio de cointegración: sin tendencia, pero con spreads de media distinta de cero.",
         "Valores críticos simulados para ese caso."),
        ("β solo está identificado salvo normalización: se fija la identidad en las primeras variables.",
         "Un rango mal elegido cambia toda la lectura."),
        "Johansen (1988, 1991); Johansen y Juselius (1990).",
    ),
    "qlike": Ficha(
        "Comparación de pronósticos: QLIKE, Diebold-Mariano y MCS",
        "Para comparar pronósticos de volatilidad se usa x² como proxy de la varianza realizada. QLIKE castiga más "
        "subestimar que sobreestimar y es robusta al ruido del proxy. Diebold-Mariano contrasta si la diferencia de "
        "pérdidas entre dos modelos es significativa; el MCS es el grupo de modelos que no se distinguen del mejor.",
        r"\mathrm{QLIKE}_t = \ln\hat\sigma^2_t + \frac{x_t^2}{\hat\sigma^2_t}",
        ("Pronósticos fuera de muestra, con parámetros estimados en cada corte.",),
        ("Con muestras cortas, el MCS puede incluir a todos los modelos.",),
        "Patton (2011); Diebold y Mariano (1995); Hansen, Lunde y Nason (2011).",
    ),
}


@dataclass(frozen=True)
class Termino:
    nombre: str
    corto: str
    grupo: str


GLOSARIO: dict[str, Termino] = {
    "persistencia": Termino("Persistencia", "Cuánto dura un shock de volatilidad. En un GARCH(1,1) es α + β; cerca de 1, "
                                            "los shocks se olvidan muy lento.", "Volatilidad"),
    "vida_media": Termino("Vida media", "Períodos para que se disipe la mitad de un shock de volatilidad: ln(0,5) / "
                                        "ln(persistencia).", "Volatilidad"),
    "vol_largo": Termino("Volatilidad de largo plazo", "El nivel al que vuelve la volatilidad de un GARCH: raíz de ω / "
                                                       "(1 − persistencia), anualizada.", "Volatilidad"),
    "impacto_noticias": Termino("Curva de impacto de noticias", "Volatilidad de mañana según el shock de hoy, con todo "
                                                                "lo demás en su nivel de largo plazo.", "Volatilidad"),
    "arch_lm": Termino("Prueba ARCH-LM", "Contrasta si los cuadrados de la serie se autocorrelacionan: si hay "
                                         "agrupamiento de la volatilidad. p bajo: conviene un GARCH.", "Diagnóstico"),
    "ljung_box": Termino("Ljung-Box", "Contrasta si las primeras autocorrelaciones son cero en conjunto. Sobre los "
                                      "residuos de un modelo, p alto es bueno.", "Diagnóstico"),
    "adf_kpss": Termino("ADF y KPSS", "Pruebas de raíz unitaria con nulas opuestas. ADF supone raíz unitaria y KPSS "
                                      "estacionariedad: cuando coinciden, la conclusión es sólida.", "Diagnóstico"),
    "qq": Termino("Gráfico de cuantiles", "Si los puntos siguen la diagonal, los residuos tienen la distribución "
                                          "supuesta. Colas que se abren: más eventos extremos que los supuestos.",
                  "Diagnóstico"),
    "aic": Termino("AIC y BIC", "Verosimilitud penalizada por el número de parámetros. Más bajo es mejor; el BIC "
                                "castiga más y prefiere modelos simples.", "Diagnóstico"),
    "alineacion": Termino("Alineación al día de mercado", "El dólar observado llega con un día de desfase y el cobre "
                                                          "con dos. Alinear las fechas evita medir correlaciones de "
                                                          "días distintos.", "Datos"),
    "transformacion": Termino("Transformación", "Las tasas se modelan en cambios en puntos base y los precios en "
                                                "retornos logarítmicos en %. Los VAR y VECM suelen usar niveles.",
                              "Datos"),
    "dcc": Termino("DCC", "Correlación que cambia cada día según los shocks conjuntos recientes. a: reacción, b: "
                          "memoria.", "Correlación"),
    "ccc": Termino("CCC", "Volatilidades GARCH con una correlación constante: el punto de comparación del DCC.",
                   "Correlación"),
    "var_riesgo": Termino("VaR", "Pérdida que solo se supera con la probabilidad elegida, por ejemplo uno de cada cien "
                                 "días al 99%.", "Riesgo"),
    "es": Termino("Expected Shortfall", "Pérdida promedio en los días que superan el VaR: mide el tamaño de la cola.",
                  "Riesgo"),
    "excepcion": Termino("Excepción", "Un día en que la pérdida superó el VaR pronosticado el día anterior.", "Riesgo"),
    "semaforo": Termino("Semáforo de Basilea", "Excepciones al 99% en 250 días: verde hasta 4, amarillo de 5 a 9, rojo "
                                               "desde 10.", "Riesgo"),
    "kupiec": Termino("Prueba de Kupiec", "¿La tasa de excepciones es la esperada? p bajo: el VaR está mal calibrado.",
                      "Riesgo"),
    "christoffersen": Termino("Prueba de Christoffersen", "¿Las excepciones llegan independientes? p bajo: llegan en "
                                                          "rachas, el VaR reacciona tarde.", "Riesgo"),
    "fhs": Termino("Simulación histórica filtrada", "Cuantiles empíricos de los residuos de un GARCH, escalados por la "
                                                    "volatilidad de hoy: combina colas reales y volatilidad actual.",
                   "Riesgo"),
    "exposicion": Termino("Exposición", "Resultado de la cartera, en millones de pesos, por unidad de cambio del factor: "
                                        "por punto base en tasas o por 1% en precios.", "Riesgo"),
    "rezagos": Termino("Rezagos", "Cuántos períodos pasados entran en cada ecuación del VAR. Los criterios de "
                                  "información ayudan a elegirlos.", "VAR"),
    "granger": Termino("Causalidad de Granger", "Una variable causa a otra en el sentido de Granger si sus rezagos "
                                                "ayudan a pronosticarla. No es causalidad estructural.", "VAR"),
    "cholesky": Termino("Identificación recursiva", "El orden de las variables es el supuesto: una variable no responde "
                                                    "en el mismo período a las que vienen después.", "VAR"),
    "signos": Termino("Restricciones de signo", "El shock se define por la dirección en que mueve ciertas variables, no "
                                                "por un orden.", "VAR"),
    "irf": Termino("Respuesta al impulso", "Cómo se mueve cada variable en los períodos que siguen a un shock "
                                           "estructural.", "VAR"),
    "fevd": Termino("Descomposición de varianza", "Qué parte de la incertidumbre de pronóstico de una variable viene de "
                                                  "cada shock.", "VAR"),
    "historica": Termino("Descomposición histórica", "Cuánto de la trayectoria observada de una variable explica cada "
                                                     "shock.", "VAR"),
    "estabilidad": Termino("Estabilidad", "Un VAR es estable si sus raíces tienen módulo menor que 1: los shocks se "
                                          "disipan.", "VAR"),
    "rango": Termino("Rango de cointegración", "Número de relaciones de largo plazo entre las series. Con k series y "
                                               "rango r quedan k − r tendencias comunes.", "Cointegración"),
    "alfa": Termino("Velocidad de ajuste (α)", "Cuánto corrige cada variable, por período, un desequilibrio de la "
                                               "relación de largo plazo.", "Cointegración"),
    "beta": Termino("Relación de largo plazo (β)", "La combinación de las series que es estacionaria: su equilibrio.",
                    "Cointegración"),
    "tendencia_comun": Termino("Tendencia común", "La parte no estacionaria que comparten las series. Una variable con "
                                                  "peso alto la empuja; una con peso cero solo corrige.",
                               "Cointegración"),
    "qlike": Termino("QLIKE", "Pérdida para comparar pronósticos de varianza: castiga más subestimar que sobreestimar.",
                     "Pronóstico"),
    "dm": Termino("Diebold-Mariano", "Contrasta si dos pronósticos tienen la misma pérdida esperada. Negativo: el "
                                     "primero es mejor.", "Pronóstico"),
    "mcs": Termino("Conjunto de confianza de modelos", "Los modelos que no se pueden distinguir del mejor con la "
                                                       "confianza elegida.", "Pronóstico"),
}


# --- Lecturas automáticas ---------------------------------------------------------------------


def _b(texto: str) -> str:
    return f"<b>{texto}</b>"


def _vida(periodos: float, frecuencia: str) -> str:
    unidad = {"D": "días", "S": "semanas", "M": "meses", "T": "trimestres"}.get(frecuencia, "períodos")
    if not np.isfinite(periodos):
        return "no se disipa"
    return f"{num(periodos, 0)} {unidad}"


def lectura_volatilidad(ajustes: dict, comparacion: pd.DataFrame, frecuencia: str, unidad: str, nombre: str) -> list:
    frases = []
    mejor = comparacion["BIC"].astype(float).idxmin()
    garchs = {k: a for k, a in ajustes.items() if k != "ewma"}
    frases.append(("Mejor ajuste", f"Por BIC, el mejor modelo para {nombre} es {_b(mejor)}. El BIC castiga los "
                                   "parámetros: un modelo más rico solo gana si mejora claramente la verosimilitud."))
    if garchs:
        a = garchs.get("garch") or next(iter(garchs.values()))
        frases.append(("Persistencia", f"En el {a.nombre}, la persistencia es {_b(num(a.persistencia, 3))}: un shock de "
                                       f"volatilidad pierde la mitad de su efecto en {_b(_vida(a.vida_media, frecuencia))}."))
        actual = comparacion.loc[a.nombre, "vol. actual anualizada"]
        largo = comparacion.loc[a.nombre, "vol. largo plazo anualizada"]
        if np.isfinite(largo):
            posicion = "sobre" if actual > largo else "bajo"
            frases.append(("Nivel actual", f"La volatilidad de hoy, {_b(num(actual, 1) + ' ' + unidad)} anualizada, está "
                                           f"{posicion} su nivel de largo plazo de {num(largo, 1)} {unidad}: el modelo "
                                           f"pronostica que {'bajará' if actual > largo else 'subirá'} hacia él."))
    if "gjr" in ajustes:
        g = ajustes["gjr"]
        gamma = g.parametros["coeficiente"].get("gamma[1]", np.nan)
        p = g.parametros["p-valor"].get("gamma[1]", np.nan)
        if np.isfinite(gamma):
            direccion = "las caídas suben la volatilidad más que las alzas" if gamma > 0 else \
                "las alzas suben la volatilidad más que las caídas"
            significancia = "significativo al 5%" if p < 0.05 else "no significativo"
            frases.append(("Asimetría", f"En el GJR, γ = {_b(num(gamma, 3))} ({significancia}): {direccion}."))
    if "ewma" in ajustes:
        e = ajustes["ewma"]
        frases.append(("EWMA", f"La EWMA con λ = {num(e.lam, 3)} no tiene nivel de largo plazo: pronostica la misma "
                               "volatilidad para cualquier horizonte."))
    return frases


def lectura_fuera_muestra(tabla: pd.DataFrame) -> list:
    mejor = tabla.index[0]
    en_mcs = [m for m in tabla.index if tabla.loc[m, "en el MCS"] == "sí"]
    frases = [("Mejor pronóstico", f"Fuera de muestra, {_b(mejor)} tiene la menor pérdida QLIKE promedio.")]
    distintos = [m for m in tabla.index[1:] if tabla.loc[m, "p-valor DM"] < 0.05]
    if distintos:
        frases.append(("Diebold-Mariano", f"Le gana con significancia al 5% a: {', '.join(distintos)}."))
    else:
        frases.append(("Diebold-Mariano", "Ninguna diferencia con el mejor es significativa al 5%."))
    frases.append(("Conjunto de confianza", f"El MCS al 90% incluye {len(en_mcs)} de {len(tabla)} modelos: "
                                            f"{', '.join(en_mcs)}."))
    return frases


def lectura_correlacion(tabla: pd.DataFrame, dcc: dict | None) -> list:
    frases = []
    columna_ultimo = next((c for c in tabla.columns if c.startswith("DCC") and "último" in c), None) or \
        next((c for c in tabla.columns if "último" in c), None)
    columna_promedio = columna_ultimo.replace("último", "promedio") if columna_ultimo else None
    if columna_ultimo:
        cambio = (tabla[columna_ultimo] - tabla[columna_promedio]).astype(float)
        par = cambio.abs().idxmax()
        frases.append(("Mayor cambio", f"El par que más se aleja de su promedio es {_b(par)}: "
                                       f"{num(tabla.loc[par, columna_ultimo], 2)} hoy frente a "
                                       f"{num(tabla.loc[par, columna_promedio], 2)} en la muestra."))
    if dcc:
        frases.append(("DCC", f"a = {_b(num(dcc['a'], 4))} y b = {_b(num(dcc['b'], 4))}: la correlación reacciona poco "
                              f"a cada día y recuerda mucho; un desvío pierde la mitad en "
                              f"{_b(num(np.log(0.5) / np.log(dcc['a'] + dcc['b']), 0))} períodos."
                       if 0 < dcc["a"] + dcc["b"] < 1 else "La persistencia del DCC es 1: la correlación no revierte."))
    return frases


def lectura_var(tabla: pd.DataFrame, nivel: float) -> list:
    frases = []
    pasan = [m for m in tabla.index if tabla.loc[m, "p-valor Kupiec"] >= 0.05 and tabla.loc[m, "p-valor Christoffersen"] >= 0.05]
    frases.append(("Calibración", f"Al {num(100 * nivel, 1)}%, pasan Kupiec y Christoffersen al 5%: "
                                  f"{_b(', '.join(pasan)) if pasan else _b('ningún método')}."))
    peor = tabla["excepciones"].astype(float).idxmax()
    frases.append(("Más excepciones", f"{peor}: {int(tabla.loc[peor, 'excepciones'])} excepciones frente a "
                                      f"{num(tabla.loc[peor, 'esperadas'], 1)} esperadas."))
    rojos = [m for m in tabla.index if tabla.loc[m, "semáforo último año"] == "roja"]
    amarillos = [m for m in tabla.index if tabla.loc[m, "semáforo último año"] == "amarilla"]
    if rojos or amarillos:
        frases.append(("Semáforo", "En el último año, " + "; ".join(
            filter(None, [f"zona roja: {', '.join(rojos)}" if rojos else "",
                          f"zona amarilla: {', '.join(amarillos)}" if amarillos else ""])) + "."))
    severidad = tabla["pérdida media / VaR en excepciones"].astype(float).mean()
    if np.isfinite(severidad):
        frases.append(("Tamaño de la cola", f"Cuando el VaR se supera, la pérdida promedio es {_b(num(severidad, 2))} "
                                            "veces el VaR: por eso el ES importa más que el VaR para el capital."))
    return frases


def lectura_svar(nombres: list[str], respuestas: dict, choque: str, variable_norm: str | None, tamano: float | None,
                 unidades: list[str], factores: list[float], horizontes=(0, 3, 12), unidad_tamano: str = "") -> list:
    central = respuestas["central"]
    frases = []
    if tamano is not None and variable_norm:
        frases.append(("Shock", f"Un shock de {_b(choque)} que mueve {variable_norm} en {num(tamano, 1)} {unidad_tamano} "
                                "en el impacto."))
    else:
        frases.append(("Shock", f"Un shock de {_b(choque)} de una desviación estándar."))
    for i, nombre in enumerate(nombres):
        valores = [central[h, i] * factores[i] for h in horizontes if h < len(central)]
        texto = ", ".join(f"{con_signo(v, 1)} {unidades[i]} a {h} períodos" for h, v in zip(horizontes, valores))
        significativo = ""
        if respuestas.get("inferior") is not None:
            h = min(3, len(central) - 1)
            lo, hi = respuestas["inferior"][h, i], respuestas["superior"][h, i]
            significativo = " La banda a 3 períodos no incluye el cero." if lo > 0 or hi < 0 else \
                " La banda a 3 períodos incluye el cero."
        frases.append((nombre, texto + "." + significativo))
    return frases


def lectura_vecm(tabla_rango: pd.DataFrame, rango: int, alfa: pd.DataFrame, vidas: np.ndarray, spreads: dict | None,
                 nombres: dict[str, str]) -> list:
    frases = [("Rango", f"La prueba de la traza sugiere {_b(str(rango))} relación{'es' if rango != 1 else ''} de "
                        f"largo plazo ({len(tabla_rango) - rango} tendencia{'s' if len(tabla_rango) - rango != 1 else ''} "
                        "común).")]
    if rango > 0:
        coeficientes = alfa["alfa"]
        t = alfa["estadístico t"]
        for relacion in coeficientes.columns:
            mas = t[relacion].abs().idxmax()
            frases.append((f"Ajuste, {relacion}", f"La variable que más corrige es {_b(nombres.get(mas, mas))}: "
                                                  f"α = {num(coeficientes.loc[mas, relacion], 3)} por período "
                                                  f"(t = {num(t.loc[mas, relacion], 1)})."))
        if len(vidas):
            frases.append(("Vida media", "Los desequilibrios pierden la mitad en " +
                           ", ".join(f"{num(v, 1)}" for v in vidas) + " períodos, ignorando la dinámica de corto plazo."))
    if spreads is not None:
        frases.append(("Hipótesis de spreads", f"LR = {num(spreads['estadístico'], 2)} con {spreads['grados de libertad']} "
                                               f"grados de libertad, p = {_b(num(spreads['p-valor'], 3))}: "
                                               + ("se rechaza al 5%: las tasas no se mueven uno a uno en el largo plazo."
                                                  if spreads["p-valor"] < 0.05 else
                                                  "no se rechaza: las relaciones son compatibles con spreads estables.")))
    return frases
