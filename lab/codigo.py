"""Código Python que reproduce cada estimación del laboratorio con los mismos parámetros.

El código usa el paquete ``lab`` de este repositorio, que a su vez usa ``arch``, ``statsmodels`` y
``cuantbanca``. Sirve para llevar un resultado a un notebook, revisarlo o extenderlo.
"""

from __future__ import annotations


def _repr(valor) -> str:
    if isinstance(valor, str):
        return repr(valor)
    if isinstance(valor, float):
        return repr(round(valor, 6))
    return repr(valor)


def _preparar(ids: list[str], frecuencia: str, transformaciones: dict, desde, hasta, alinear: bool,
              agregacion: str) -> str:
    return (f"datos = preparar(\n"
            f"    {ids!r},\n"
            f"    frecuencia={frecuencia!r},\n"
            f"    transformaciones={transformaciones!r},\n"
            f"    desde={str(desde) if desde else None!r}, hasta={str(hasta) if hasta else None!r},\n"
            f"    alinear_dias={alinear!r}, agregacion={agregacion!r},\n"
            f")\n")


ENCABEZADO = ("# Reproduce el resultado del Laboratorio econométrico Chile.\n"
              "# Requiere este repositorio instalado: pip install -r requirements.txt\n")


def volatilidad(p: dict) -> str:
    return (ENCABEZADO +
            "from lab.datos import preparar\n"
            "from lab import volatilidad as vo\n\n" +
            _preparar([p["serie"]], p["frecuencia"], {p["serie"]: p["transformacion"]}, p["desde"], p["hasta"],
                      p["alinear"], p["agregacion"]) +
            f"x = datos[{p['serie']!r}]\n\n"
            f"ajustes = vo.ajustar_varios(x, {p['modelos']!r}, p={p['p']}, q={p['q']}, dist={p['dist']!r},\n"
            f"                            media={p['media']!r}, lam={_repr(p['lam'])}, estimar_lambda={p['estimar_lambda']!r})\n"
            f"print(vo.comparar(ajustes, {p['frecuencia']!r}))\n"
            "for a in ajustes.values():\n"
            "    print(a.nombre); print(a.parametros)\n\n"
            "# Con arch directamente, por ejemplo el GJR-GARCH:\n"
            "# from arch import arch_model\n"
            f"# arch_model(x, mean={p['media']!r}, vol='GARCH', p={p['p']}, o=1, q={p['q']}, dist={p['dist']!r}).fit()\n")


def fuera_de_muestra(p: dict) -> str:
    return (ENCABEZADO +
            "from lab.datos import preparar\n"
            "from lab import volatilidad as vo\n\n" +
            _preparar([p["serie"]], p["frecuencia"], {p["serie"]: p["transformacion"]}, p["desde"], p["hasta"],
                      p["alinear"], p["agregacion"]) +
            f"x = datos[{p['serie']!r}]\n"
            f"resultado = vo.fuera_de_muestra(x, {p['modelos']!r}, inicio={str(p['inicio'])!r}, cada={p['cada']!r},\n"
            f"                                p={p['p']}, q={p['q']}, dist={p['dist']!r}, media={p['media']!r},\n"
            f"                                lam={_repr(p['lam'])})\n"
            "print(vo.resumen_fuera_de_muestra(resultado))\n")


def correlacion(p: dict) -> str:
    return (ENCABEZADO +
            "from lab.datos import preparar\n"
            "from lab import correlacion as co\n\n" +
            _preparar(p["series"], p["frecuencia"], p["transformaciones"], p["desde"], p["hasta"], p["alinear"],
                      p["agregacion"]) +
            f"resultado = co.estimar(datos, {p['metodos']!r}, ventana={p['ventana']}, lam={_repr(p['lam'])},\n"
            f"                       modelo_marginal={p['marginal']!r}, dist={p['dist']!r})\n"
            "print(co.tabla_ultima(resultado, {}))\n"
            "if 'dcc' in resultado:\n"
            "    print('a =', resultado['dcc']['a'], 'b =', resultado['dcc']['b'])\n")


def riesgo(p: dict) -> str:
    """Sigue los pasos de ``tareas.var``: si alguna exposición está en US$, el dólar entra a la muestra
    común aunque no sea un factor, y su nivel convierte las exposiciones a pesos."""
    factores = list(p["series"])
    con_dolar = bool(p.get("dolar"))
    ids = factores + (["dolar"] if con_dolar and "dolar" not in factores else [])
    transformaciones = {**p["transformaciones"]}
    if "dolar" not in transformaciones and con_dolar:
        from lab.datos import transformaciones_modo

        transformaciones["dolar"] = transformaciones_modo(["dolar"], "cambios")["dolar"]
    hasta = str(p["hasta"]) if p["hasta"] else None
    nivel_dolar = (f"dolar = preparar(['dolar'], 'D', {{'dolar': 'nivel'}}, hasta={hasta!r},\n"
                   f"                 alinear_dias={p['alinear']!r})['dolar']\n") if con_dolar else "dolar = None\n"
    return (ENCABEZADO +
            "from lab.datos import preparar\n"
            "from lab import riesgo\n\n" +
            _preparar(ids, "D", transformaciones, p["desde"], p["hasta"], p["alinear"], "promedio") +
            nivel_dolar +
            f"factores = {factores!r}\n"
            f"resultado = riesgo.pronosticar(\n"
            f"    datos[factores], exposiciones={p['exposiciones']!r}, metodos={p['metodos']!r},\n"
            f"    nivel={_repr(p['nivel'])}, inicio={str(p['inicio'])!r}, ventana={p['ventana']}, lam={_repr(p['lam'])},\n"
            f"    cada={p['cada']!r}, en_dolares={p['en_dolares']!r}, dolar=dolar,\n"
            f")\n"
            "print(riesgo.resumen(resultado))\n")


def svar(p: dict) -> str:
    if p["esquema"] == "cholesky":
        identificacion = (f"ident = svar.identificar_cholesky(res, horizonte={p['horizonte']}, choque={p['choque']},\n"
                          f"                                  repeticiones={p['repeticiones']}, semilla=1)\n")
    else:
        identificacion = (f"ident = svar.identificar_signos(res, horizonte={p['horizonte']}, choque={p['choque']},\n"
                          f"                                signos={p['signos']!r}, horizonte_signos={p['horizonte_signos']},\n"
                          f"                                bloque={p['bloque']!r}, aceptadas={p['aceptadas']}, semilla=7)\n")
    return (ENCABEZADO +
            "from lab.datos import preparar\n"
            "from lab import svar\n\n" +
            _preparar(p["series"], p["frecuencia"], p["transformaciones"], p["desde"], p["hasta"], p["alinear"],
                      p["agregacion"]) +
            f"print(svar.seleccion_rezagos(datos, 12, {p['tendencia']!r})[1])\n"
            f"res = svar.estimar(datos, rezagos={p['rezagos']}, tendencia={p['tendencia']!r})\n"
            "print(svar.diagnostico(res))\n" +
            identificacion +
            f"respuestas = svar.respuestas_choque(ident, variable={p['variable_norm']!r}, tamano={p['tamano']!r},\n"
            f"                                    confianza={_repr(p['confianza'])})\n"
            "print(respuestas['central'][[0, 3, 6, 12]])\n"
            "print(svar.descomposicion_varianza(ident)[12])\n")


def cointegracion(p: dict) -> str:
    return (ENCABEZADO +
            "from lab.datos import preparar\n"
            "from lab import cointegracion as ci\n\n" +
            _preparar(p["series"], p["frecuencia"], p["transformaciones"], p["desde"], p["hasta"], p["alinear"],
                      p["agregacion"]) +
            f"johansen, rango = ci.prueba_rango(datos, k_ar_diff={p['k_ar_diff']}, muestra_propia={p['muestra_propia']!r})\n"
            "print(rango)\n"
            f"print(ci.relaciones(johansen, {p['rango']}))\n"
            f"vecm = ci.estimar_vecm(datos, {p['k_ar_diff']}, {p['rango']})\n"
            "print(ci.velocidades(vecm, list(datos.columns)))\n"
            f"print(ci.prueba_spreads(johansen, {p['rango']}))\n")
