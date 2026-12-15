"""Estimaciones completas de cada sección: de los parámetros de la interfaz a un resultado listo para mostrar.

Cada función recibe un diccionario de parámetros (el mismo que arma la aplicación con sus controles)
y las series de la sesión, prepara los datos, estima y devuelve tablas, series, alertas y la
lectura automática. Corren en un hilo aparte, así que no leen controles de Shiny: así también se
pueden probar sin levantar la aplicación.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from lab import cointegracion as ci
from lab import correlacion as co
from lab import datos
from lab import diagnosticos as dg
from lab import riesgo, svar, textos
from lab import volatilidad as vo
from lab.formato import num


def nombres_cortos(ids: list[str], extras) -> dict[str, str]:
    return {i: datos.meta(i, extras).nombre for i in ids}



def volatilidad(p: dict, e: dict) -> dict:
    if not p["modelos"]:
        raise ValueError("Elige al menos un modelo.")
    x = datos.preparar([p["serie"]], p["frecuencia"], {p["serie"]: p["transformacion"]}, p["desde"], p["hasta"],
                       p["alinear"], p["agregacion"], e)[p["serie"]]
    s = datos.meta(p["serie"], e)
    ajustes = vo.ajustar_varios(x, p["modelos"], p["p"], p["q"], p["dist"], p["media"], p["lam"], p["estimar_lambda"])
    comparacion = vo.comparar(ajustes, p["frecuencia"])
    alertas = dg.alertas(x, "volatilidad", p["frecuencia"], s.nombre)
    for a in ajustes.values():
        if not a.convergio:
            alertas.append(("alto", f"{a.nombre} no convergió: sus parámetros no son confiables."))
        if a.clave != "ewma" and a.persistencia >= 0.999:
            alertas.append(("medio", f"{a.nombre}: persistencia {num(a.persistencia, 4)}, casi integrada. La "
                                     "volatilidad de largo plazo queda mal definida."))
    if s.nota:
        alertas.append(("medio", f"{s.nombre}: {s.nota}"))
    unidad = datos.unidad_transformada(s, p["transformacion"])
    return {"x": x, "ajustes": ajustes, "comparacion": comparacion, "alertas": alertas, "unidad": unidad,
            "nombre": s.nombre, "parametros": p,
            "pronosticos": {a.nombre: vo.pronostico(a, p["horizonte"]) for a in ajustes.values()},
            "impacto": {a.nombre: vo.curva_impacto(a, x) for a in ajustes.values()},
            "lectura": textos.lectura_volatilidad(ajustes, comparacion, p["frecuencia"], unidad, s.nombre)}


def fuera_de_muestra(p: dict, e: dict) -> dict:
    x = datos.preparar([p["serie"]], p["frecuencia"], {p["serie"]: p["transformacion"]}, p["desde"], p["hasta"],
                       p["alinear"], p["agregacion"], e)[p["serie"]]
    res = vo.fuera_de_muestra(x, p["modelos"], p["inicio"], p["cada"], p["p"], p["q"], p["dist"], p["media"],
                              p["lam"], p["estimar_lambda"])
    tabla = vo.resumen_fuera_de_muestra(res)
    return {"res": res, "tabla": tabla, "lectura": textos.lectura_fuera_muestra(tabla), "x": x, "parametros": p,
            "alertas": [] if len(res["sigmas"]) > 250 else [("medio", "Menos de 250 períodos de prueba: las "
                                                                      "pruebas tienen poca potencia.")]}


def simulacion(modelo: str, dist: str, parametros: dict, n: int, semilla: int) -> dict:
    simulado = vo.simular(n, modelo, parametros, dist, semilla)
    usados = {k: v for k, v in parametros.items() if not (k == "gamma[1]" and modelo == "garch")
              and not (k == "nu" and dist == "normal")}
    return {"simulado": simulado, "tabla": vo.recuperar(simulado, modelo, usados, dist)}


def correlacion(p: dict, e: dict) -> dict:
    if len(p["series"]) < 2:
        raise ValueError("Elige al menos dos series.")
    if not p["metodos"]:
        raise ValueError("Elige al menos un método.")
    x = datos.preparar(p["series"], p["frecuencia"], p["transformaciones"], p["desde"], p["hasta"], p["alinear"],
                       p["agregacion"], e)
    resultado_cor = co.estimar(x, p["metodos"], p["ventana"], p["lam"], p["marginal"], p["dist"])
    nombres = nombres_cortos(p["series"], e)
    tabla = co.tabla_ultima(resultado_cor, nombres)
    salida = {"x": x, "resultado": resultado_cor, "tabla": tabla, "nombres": nombres, "parametros": p,
              "lectura": textos.lectura_correlacion(tabla, resultado_cor.get("dcc")), "alertas": []}
    if any(datos.meta(i, e).desfase for i in p["series"]) and p["frecuencia"] == "D":
        publicadas = datos.preparar(p["series"], p["frecuencia"], p["transformaciones"], p["desde"], p["hasta"],
                                    False, p["agregacion"], e)
        salida["alineacion"] = co.efecto_alineacion(publicadas, x if p["alinear"] else datos.preparar(
            p["series"], p["frecuencia"], p["transformaciones"], p["desde"], p["hasta"], True, p["agregacion"], e),
            nombres)
    if len(x) < 250:
        salida["alertas"].append(("medio", f"Solo {len(x)} períodos en común: las correlaciones dinámicas serán "
                                           "ruidosas."))
    return salida


def var(p: dict, e: dict) -> dict:
    if not p["series"]:
        raise ValueError("Elige al menos un factor de riesgo.")
    if not p["metodos"]:
        raise ValueError("Elige al menos un método.")
    ids = p["series"]
    ids_datos = ids + (["dolar"] if p["dolar"] and "dolar" not in ids else [])
    transformaciones = datos.transformaciones_modo(ids_datos, "cambios", e)
    cambios = datos.preparar(ids_datos, "D", transformaciones, p["desde"], p["hasta"], p["alinear"], "promedio", e)
    dolar = None
    if p["dolar"]:
        dolar = datos.preparar(["dolar"], "D", {"dolar": "nivel"}, None, p["hasta"], p["alinear"], "promedio", e)["dolar"]
    res = riesgo.pronosticar(cambios[ids], p["exposiciones"], p["metodos"], p["nivel"], p["inicio"], p["ventana"],
                             p["lam"], p["cada"], p["en_dolares"], dolar)
    tabla = riesgo.resumen(res)
    w = riesgo.exposiciones_diarias(cambios[ids], p["exposiciones"], p["en_dolares"], dolar)
    contribuciones = riesgo.contribuciones(cambios[ids], w.ffill().bfill(), p["nivel"])
    nombres = nombres_cortos(ids, e)
    contribuciones.index = [nombres.get(i, i) for i in contribuciones.index]
    alertas = []
    if all(abs(v) < 1e-12 for v in p["exposiciones"].values()):
        alertas.append(("alto", "Todas las exposiciones son cero: la cartera no tiene riesgo."))
    for id_ in ids:
        s = datos.meta(id_, e)
        if s.frecuencia != "D":
            alertas.append(("alto", f"{s.nombre} no es diaria: el VaR diario necesita factores diarios."))
    return {"res": res, "tabla": tabla, "contribuciones": contribuciones, "parametros": p, "alertas": alertas,
            "lectura": textos.lectura_var(tabla, p["nivel"]) if len(tabla) else []}


def var_estructural(p: dict, e: dict) -> dict:
    ids = p["series"]
    if len(ids) < 2:
        raise ValueError("Elige al menos dos variables.")
    if p["choque"] >= len(ids):
        raise ValueError("Elige el shock entre las variables del VAR.")
    d = datos.preparar(ids, p["frecuencia"], p["transformaciones"], p["desde"], p["hasta"], p["alinear"],
                       p["agregacion"], e)
    k = len(ids)
    parametros_ecuacion = k * p["rezagos"] + {"n": 0, "c": 1, "ct": 2}[p["tendencia"]]
    if len(d) - p["rezagos"] <= parametros_ecuacion + 5:
        raise ValueError(f"Con {len(d)} períodos y {k} variables, {p['rezagos']} rezagos dejan muy pocos grados de "
                         "libertad. Reduce variables o rezagos, o alarga la muestra.")
    tabla_rezagos, elegidos = svar.seleccion_rezagos(d, min(12, max(2, p["rezagos"] + 4)), p["tendencia"])
    res = svar.estimar(d, p["rezagos"], p["tendencia"])
    if p["esquema"] == "cholesky":
        ident = svar.identificar_cholesky(res, p["horizonte"], p["choque"], p["repeticiones"], semilla=1)
    else:
        if not p["signos"]:
            raise ValueError("Exige al menos un signo para identificar el shock.")
        bloque = p["bloque"]
        if bloque is not None and p["choque"] not in bloque:
            raise ValueError("La variable del shock debe estar en el bloque que se rota.")
        ident = svar.identificar_signos(res, p["horizonte"], p["choque"], p["signos"], p["horizonte_signos"], bloque,
                                        p["aceptadas"], semilla=7)
    nombres = [datos.meta(i, e).nombre for i in ids]
    unidades = [datos.unidad_respuesta(datos.meta(i, e), p["transformaciones"][i]) for i in ids]
    alertas = []
    if len(d) / parametros_ecuacion < 6:
        alertas.append(("medio", f"Cada ecuación estima {parametros_ecuacion} coeficientes con {len(d)} períodos: "
                                 "las bandas serán anchas."))
    modulo = svar.raices(res)[0]
    if modulo >= 1:
        alertas.append(("alto", f"El VAR no es estable (raíz de módulo {num(modulo, 3)}): las respuestas no se "
                                "disipan. Revisa transformaciones o rezagos."))
    if not ident.muestras is None and p["esquema"] == "signos" and ident.extra.get("aceptadas", 0) < 100:
        alertas.append(("medio", "Pocas rotaciones cumplen los signos: el conjunto de modelos es estrecho."))
    diferenciadas = [p["transformaciones"][i] in ("dif", "logret") for i in ids]
    return {"datos": d, "res": res, "ident": ident, "tabla_rezagos": tabla_rezagos, "elegidos": elegidos,
            "diagnostico": svar.diagnostico(res), "granger": svar.granger(res), "nombres": nombres,
            "unidades": unidades, "parametros": p, "alertas": alertas, "diferenciadas": diferenciadas,
            "fevd": svar.descomposicion_varianza(ident)}


def cointegracion(p: dict, e: dict) -> dict:
    ids = p["series"]
    if len(ids) < 2:
        raise ValueError("Elige al menos dos variables.")
    d = datos.preparar(ids, p["frecuencia"], p["transformaciones"], p["desde"], p["hasta"], p["alinear"],
                       p["agregacion"], e)
    jres, tabla = ci.prueba_rango(d, p["k_ar_diff"], p["muestra_propia"])
    sugerido = ci.rango_sugerido(tabla)
    rango_usado = sugerido if p["rango_elegido"] == "auto" else min(int(p["rango_elegido"]), len(ids) - 1)
    p = {**p, "rango": rango_usado}
    nombres = nombres_cortos(ids, e)
    salida = {"datos": d, "tabla": tabla, "sugerido": sugerido, "rango": rango_usado, "nombres": nombres,
              "parametros": p, "alertas": []}
    raiz = dg.raiz_unitaria(d)
    estacionarias = [nombres[c] for c in raiz.index if raiz.loc[c, "conclusión"] == "estacionaria"]
    if estacionarias:
        salida["alertas"].append(("medio", "Parecen estacionarias en nivel: " + ", ".join(estacionarias) +
                                  ". La cointegración supone series con raíz unitaria."))
    if rango_usado == 0:
        salida["alertas"].append(("medio", "Con rango 0 no hay relaciones de largo plazo: el modelo adecuado es un "
                                           "VAR en diferencias."))
        salida["lectura"] = textos.lectura_vecm(tabla, 0, pd.DataFrame(), np.array([]), None, nombres)
        return salida
    if rango_usado >= len(ids):
        raise ValueError("El rango debe ser menor que el número de variables.")
    beta = ci.relaciones(jres, rango_usado)
    vecm = ci.estimar_vecm(d, p["k_ar_diff"], rango_usado)
    alfa = ci.velocidades(vecm, ids)
    vidas = ci.vida_media(vecm.alpha, beta)
    spreads = ci.prueba_spreads(jres, rango_usado) if all(
        datos.meta(i, e).unidad == "tasa" for i in ids) else None
    salida.update({"beta": beta, "alfa": alfa, "vidas": vidas, "spreads": spreads,
                   "desequilibrios": ci.desequilibrios(d, beta),
                   "tendencias": ci.tendencias(vecm.alpha, ids) if rango_usado < len(ids) else None,
                   "lectura": textos.lectura_vecm(tabla, rango_usado, alfa, vidas, spreads, nombres)})
    try:
        salida["pronostico"] = ci.pronostico_fuera_muestra(d, p["k_ar_diff"], rango_usado, p["inicio"], p["horizonte"])
    except ValueError as error:
        salida["alertas"].append(("medio", f"Pronóstico fuera de muestra: {error}"))
    return salida
