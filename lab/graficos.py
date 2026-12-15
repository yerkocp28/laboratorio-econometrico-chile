"""Gráficos de Highcharts armados en Python.

Cada gráfico es un diccionario de opciones de Highcharts que viaja como JSON a
``www/lab.js``. Los colores se escriben por rol, como ``"@s1"`` (primer color
de la paleta categórica), ``"@sube"`` o ``"@grilla"``, y opcionalmente con
opacidad, como ``"@s1/0.1"``. El navegador los cambia por el color del tema
activo, así los gráficos siguen el modo claro u oscuro sin volver al servidor.
Los formateadores se piden por nombre, como ``"fn:pb1"``, porque el JSON no
lleva funciones.
"""

from __future__ import annotations

import json
import math
import uuid
from datetime import date, datetime

import numpy as np
import pandas as pd
from htmltools import HTML

PALETA = [f"@s{k}" for k in range(1, 9)]

BOTONES_RANGO = [
    {"type": "month", "count": 1, "text": "1M"},
    {"type": "month", "count": 3, "text": "3M"},
    {"type": "month", "count": 6, "text": "6M"},
    {"type": "ytd", "text": "Año"},
    {"type": "year", "count": 1, "text": "1A"},
    {"type": "year", "count": 5, "text": "5A"},
    {"type": "all", "text": "Todo"},
]
RANGO = {boton["text"]: k for k, boton in enumerate(BOTONES_RANGO)}

FILA_TOOLTIP = ('<div class="lb-tt-fila"><span class="lb-tt-clave" style="background:{series.color}"></span>'
                '<b>%s</b><span class="lb-tt-nombre">%s</span></div>')


def fila_tooltip(valor: str = "{point.y}", nombre: str = "{series.name}") -> str:
    """Fila de tooltip: clave de color, valor en negrita y nombre de la serie."""
    return FILA_TOOLTIP % (valor, nombre)


def ms(fechas) -> list[int]:
    """Fechas como milisegundos desde 1970, el formato de tiempo de Highcharts."""
    indice = pd.DatetimeIndex(fechas)
    return ((indice - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)).tolist()


def puntos(serie: pd.Series, decimales: int = 4) -> list[list]:
    """Serie de tiempo como pares [milisegundos, valor], sin datos faltantes."""
    serie = serie.dropna()
    return [[t, round(float(v), decimales)] for t, v in zip(ms(serie.index), serie.to_numpy())]


def _limpiar(x):
    """Lleva tipos de numpy y pandas a JSON; NaN e infinitos quedan como null."""
    if isinstance(x, dict):
        return {k: _limpiar(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_limpiar(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, (pd.Timestamp, datetime, date)):
        return ms([x])[0]
    return x


def grafico(opciones: dict, alto: int = 320, tipo: str = "chart") -> HTML:
    """Contenedor del gráfico y la llamada que lo dibuja. ``tipo`` es "chart" o "stock"."""
    id_ = "g" + uuid.uuid4().hex[:12]
    texto = json.dumps(_limpiar(opciones), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return HTML(f'<div id="{id_}" class="lb-grafico" style="height:{alto}px" role="figure"></div>'
                f'<script>LB.grafico("{id_}",{texto},"{tipo}");</script>')


# --- Plantillas -----------------------------------------------------------------------


def historia(series: list[dict], sufijo: str = "%", decimales: int = 2, rango: str = "1A", navegador: bool = True,
             comparar: bool = False, eje: dict | None = None) -> dict:
    """Serie de tiempo con selector de rango y navegador, al estilo de Highcharts Stock.

    Con ``comparar=True`` cada serie se muestra como cambio porcentual desde el
    inicio del rango visible: así se comparan precios de distinta escala en un
    solo eje.
    """
    for k, serie in enumerate(series):
        serie.setdefault("color", PALETA[k])
    if comparar:
        eje_y = {"labels": {"format": "{value:.0f}%"}, "plotLines": [{"value": 0, "color": "@eje", "width": 1}]}
        formato = fila_tooltip("{point.y:,.%df}" % decimales, "{series.name} · {point.change:.2f}%")
        tooltip = {"pointFormat": formato}
    else:
        eje_y = {"labels": {"format": "{value:,.%df}%s" % (1 if sufijo == "%" else 0, sufijo)}}
        tooltip = {"valueDecimals": decimales, "valueSuffix": sufijo}
    return {
        "chart": {"zooming": {"type": "x"}},
        "rangeSelector": {"selected": RANGO[rango], "buttons": BOTONES_RANGO},
        "navigator": {"enabled": navegador},
        "legend": {"enabled": len(series) > 1},
        "xAxis": {"ordinal": False},
        "yAxis": {"opposite": True, **eje_y, **(eje or {})},
        "tooltip": tooltip,
        "plotOptions": {"series": {"showInNavigator": True, **({"compare": "percent"} if comparar else {})}},
        "series": series,
    }


def sparkline(serie: pd.Series, nombre: str, sufijo: str = "", decimales: int = 2) -> dict:
    """Mini gráfico de tendencia: línea en el tono de fondo y el último dato en el color de acento."""
    datos = puntos(serie, decimales + 2)
    if datos:
        ultimo = datos.pop()
        datos.append({"x": ultimo[0], "y": ultimo[1], "marker": {"enabled": True, "radius": 3.5, "fillColor": "@s1",
                                                              "lineColor": "@superficie", "lineWidth": 1.5}})
    return {
        "chart": {"type": "area", "margin": [4, 6, 4, 6], "spacing": [0, 0, 0, 0]},
        "xAxis": {"visible": False, "type": "datetime", "crosshair": False},
        "yAxis": {"visible": False, "startOnTick": False, "endOnTick": False},
        "legend": {"enabled": False},
        "exporting": {"enabled": False},
        "accessibility": {"description": f"Tendencia de {nombre} en los últimos tres meses."},
        "tooltip": {"shared": False, "outside": True, "valueDecimals": decimales, "valueSuffix": sufijo,
                    "pointFormat": "<b>{point.y}</b>"},
        "plotOptions": {"series": {"lineWidth": 1.5, "color": "@tinta-3", "fillColor": "@tinta-3/0.08",
                                   "threshold": None, "states": {"hover": {"lineWidth": 1.5}},
                                   "marker": {"enabled": False, "states": {"hover": {"radius": 3}}}}},
        "series": [{"name": nombre, "data": datos}],
    }


def barras_cambio(categorias: list[str], valores: list[float], horizontal: bool = True, formato: str = "fn:pb1",
                  unidad: str = "pb", decimales: int = 1, nombre: str = "Cambio") -> dict:
    """Barras de cambios con signo: azul si sube, rojo si baja, valor en la punta."""
    sufijo = f" {unidad}" if unidad == "pb" else unidad
    return {
        "chart": {"type": "bar" if horizontal else "column"},
        "xAxis": {"categories": categorias, "lineWidth": 0 if horizontal else 1, "tickLength": 0,
                  "labels": {"style": {"fontSize": "12px", "color": "@tinta-2"}}, "crosshair": False},
        "yAxis": {"title": {"text": None}, "labels": {"format": "{value}" + sufijo},
                  "plotLines": [{"value": 0, "color": "@eje", "width": 1, "zIndex": 3}]},
        "legend": {"enabled": False},
        "tooltip": {"shared": False, "valueDecimals": decimales, "valueSuffix": sufijo},
        "plotOptions": {"series": {"color": "@sube", "negativeColor": "@baja",
                                   "dataLabels": {"enabled": True, "formatter": formato, "crop": False,
                                                  "overflow": "allow"}}},
        "series": [{"name": nombre, "data": [None if v is None or not np.isfinite(v) else round(float(v), 4)
                                             for v in valores]}],
    }


# --- Plantillas del laboratorio ---------------------------------------------------------------


def lineas_xy(series: list[dict], titulo_x: str = "", sufijo: str = "", decimales: int = 2, cero: bool = True,
              formato_x: str = "{value}", encabezado: str = "{point.key}") -> dict:
    """Líneas sobre un eje numérico, como una curva de impacto o una estructura de volatilidad."""
    for k, serie in enumerate(series):
        serie.setdefault("color", PALETA[k % len(PALETA)])
    return {
        "chart": {"zooming": {"type": "x"}},
        "xAxis": {"title": {"text": titulo_x}, "labels": {"format": formato_x}, "crosshair": True},
        "yAxis": {"labels": {"format": "{value:,.%df}%s" % (min(decimales, 2), sufijo)},
                  "plotLines": [{"value": 0, "color": "@eje", "width": 1, "zIndex": 3}] if cero else []},
        "tooltip": {"valueDecimals": decimales, "valueSuffix": sufijo,
                    "headerFormat": f'<div class="lb-tt-titulo">{encabezado}</div>'},
        "legend": {"enabled": len(series) > 1},
        "series": series,
    }


def respuesta_impulso(h: np.ndarray, central: np.ndarray, inferior: np.ndarray | None, superior: np.ndarray | None,
                      nombre: str, sufijo: str = "", decimales: int = 2, color: str = "@s1",
                      mediana: np.ndarray | None = None, etiqueta_banda: str = "Banda") -> dict:
    """Respuesta al impulso con su banda sombreada."""
    series = []
    if inferior is not None:
        series.append({"type": "arearange", "name": etiqueta_banda, "color": color, "fillOpacity": 0.16, "lineWidth": 0,
                       "marker": {"enabled": False}, "enableMouseTracking": True, "zIndex": 0,
                       "data": [[int(x), round(float(a), 6), round(float(b), 6)] for x, a, b in zip(h, inferior, superior)]})
    if mediana is not None:
        series.append({"name": "Mediana de las muestras", "color": color, "dashStyle": "ShortDash", "lineWidth": 1.4,
                       "data": [[int(x), round(float(y), 6)] for x, y in zip(h, mediana)], "zIndex": 1})
    series.append({"name": nombre, "color": color, "lineWidth": 2.2, "zIndex": 2,
                   "data": [[int(x), round(float(y), 6)] for x, y in zip(h, central)]})
    return {
        "chart": {"spacing": [6, 4, 4, 2]},
        "xAxis": {"title": {"text": None}, "crosshair": True, "tickInterval": max(1, int(len(h) // 6))},
        "yAxis": {"labels": {"format": "{value:,.%df}%s" % (min(decimales, 2), sufijo)},
                  "plotLines": [{"value": 0, "color": "@eje", "width": 1, "zIndex": 3}]},
        "tooltip": {"valueDecimals": decimales, "valueSuffix": sufijo,
                    "headerFormat": '<div class="lb-tt-titulo">Período {point.key}</div>'},
        "legend": {"enabled": False},
        "exporting": {"enabled": True},
        "series": series,
    }


def correlograma(rezagos: list[int], valores: list[float], banda: float, nombre: str) -> dict:
    """Barras de autocorrelación con la banda de significancia de 95%."""
    return {
        "chart": {"type": "column"},
        "xAxis": {"categories": [str(r) for r in rezagos], "title": {"text": "rezago"}, "crosshair": False},
        "yAxis": {"title": {"text": None}, "max": 1, "min": -1 if min(valores) < -banda else None,
                  "plotLines": [{"value": 0, "color": "@eje", "width": 1, "zIndex": 3},
                                {"value": banda, "color": "@tinta-3", "width": 1, "dashStyle": "Dash", "zIndex": 3},
                                {"value": -banda, "color": "@tinta-3", "width": 1, "dashStyle": "Dash", "zIndex": 3}]},
        "legend": {"enabled": False},
        "tooltip": {"shared": False, "valueDecimals": 3, "headerFormat": '<div class="lb-tt-titulo">Rezago {point.key}</div>'},
        "plotOptions": {"column": {"maxPointWidth": 12}},
        "series": [{"name": nombre, "data": [round(float(v), 4) for v in valores],
                    "color": "@s1", "zones": [{"value": -banda, "color": "@s2"}, {"value": banda, "color": "@tinta-3/0.5"},
                                              {"color": "@s2"}]}],
    }


def qq(teorico: list[float], empirico: list[float]) -> dict:
    """Gráfico de cuantiles: si los puntos siguen la diagonal, la distribución supuesta es adecuada."""
    extremo = float(np.nanmax(np.abs(np.concatenate([teorico, empirico])))) * 1.05
    return {
        "chart": {"type": "scatter", "zooming": {"type": "xy"}},
        "xAxis": {"title": {"text": "cuantil teórico"}, "min": -extremo, "max": extremo, "gridLineWidth": 1,
                  "crosshair": False},
        "yAxis": {"title": {"text": "cuantil empírico"}, "min": -extremo, "max": extremo},
        "legend": {"enabled": False},
        "tooltip": {"shared": False, "pointFormat": "teórico {point.x:.2f} · empírico <b>{point.y:.2f}</b>"},
        "series": [
            {"type": "line", "name": "Diagonal", "data": [[-extremo, -extremo], [extremo, extremo]], "color": "@eje",
             "lineWidth": 1, "dashStyle": "Dash", "enableMouseTracking": False, "marker": {"enabled": False}},
            {"name": "Residuos estandarizados", "color": "@s1", "marker": {"enabled": True, "radius": 3,
                                                                          "enabledThreshold": 0},
             "data": [[round(float(a), 4), round(float(b), 4)] for a, b in zip(teorico, empirico)]},
        ],
    }


def mapa_correlacion(nombres: list[str], matriz: np.ndarray, titulo: str = "Correlación") -> dict:
    """Mapa de calor de una matriz de correlación, con la escala divergente de -1 a 1."""
    k = len(nombres)
    nombres = [n if len(n) <= 22 else n[:21] + "…" for n in nombres]
    datos = [[j, i, None if not np.isfinite(matriz[i, j]) else round(float(matriz[i, j]), 3)]
             for i in range(k) for j in range(k)]
    return {
        "chart": {"type": "heatmap", "plotBorderWidth": 0, "spacing": [8, 4, 8, 4]},
        "xAxis": {"categories": nombres, "opposite": True, "lineWidth": 0, "crosshair": False,
                  "labels": {"autoRotation": [-25], "style": {"fontSize": "11px", "textOverflow": "ellipsis"}}},
        "yAxis": {"categories": nombres, "reversed": True, "title": {"text": None}, "gridLineWidth": 0},
        "colorAxis": {"min": -1, "max": 1, "stops": [[0, "@baja"], [0.5, "@neutro"], [1, "@sube"]]},
        "legend": {"enabled": False},
        "tooltip": {"shared": False, "headerFormat": "",
                    "pointFormat": "<b>{point.value:.2f}</b>"},
        # El tema apaga los marcadores y dibuja líneas en todas las series: el mapa de calor dibuja sus celdas
        # como marcadores, así que se vuelven a encender y se quita la línea.
        "plotOptions": {"heatmap": {"lineWidth": 0, "marker": {"enabled": True, "symbol": "rect"}}},
        "series": [{"name": titulo, "borderWidth": 2, "borderColor": "@superficie", "data": datos, "lineWidth": 0,
                    "dataLabels": {"enabled": True, "format": "{point.value:.2f}",
                                   "style": {"textOutline": "none", "fontWeight": "600", "fontSize": "12px"}}}],
    }


def apiladas(categorias, series: list[dict], tipo: str = "column", sufijo: str = "", decimales: int = 2,
             porcentaje: bool = False, linea: dict | None = None, eje_tiempo: bool = False) -> dict:
    """Columnas o áreas apiladas, como una descomposición de varianza o histórica, con una línea opcional."""
    for k, serie in enumerate(series):
        serie.setdefault("color", PALETA[k % len(PALETA)])
        serie.setdefault("type", tipo)
    if linea:
        series = [*series, {"type": "line", "color": "@tinta", "lineWidth": 1.6, "zIndex": 5, **linea}]
    eje_x = {"type": "datetime"} if eje_tiempo else {"categories": categorias, "crosshair": True}
    return {
        "chart": {"zooming": {"type": "x"}},
        "xAxis": eje_x,
        "yAxis": {"labels": {"format": "{value:,.0f}%" if porcentaje else "{value:,.%df}%s" % (min(decimales, 2), sufijo)},
                  "max": 100 if porcentaje else None, "reversedStacks": False,
                  "plotLines": [{"value": 0, "color": "@eje", "width": 1, "zIndex": 3}]},
        "tooltip": {"valueDecimals": decimales, "valueSuffix": "%" if porcentaje else sufijo},
        "plotOptions": {"column": {"stacking": "normal", "borderRadius": 0, "groupPadding": 0.05, "pointPadding": 0.02},
                        "area": {"stacking": "normal", "fillOpacity": 0.75, "lineWidth": 0.5,
                                 "marker": {"enabled": False}}},
        "legend": {"enabled": True},
        "series": series,
    }


def backtest(resultado: pd.Series, lineas: dict[str, pd.Series], excepciones: dict[str, pd.Series],
             sufijo: str = "") -> dict:
    """Resultado diario en columnas, el VaR de cada método como línea negativa y las excepciones marcadas."""
    series = [{"type": "column", "name": "Resultado diario", "color": "@tinta-3/0.45", "data": puntos(resultado, 3),
               "showInNavigator": True, "zIndex": 0}]
    for k, (nombre, var) in enumerate(lineas.items()):
        color = PALETA[k % len(PALETA)]
        series.append({"type": "line", "name": f"−VaR {nombre}", "color": color, "lineWidth": 1.4,
                       "data": puntos(-var, 3), "zIndex": 2})
        dias = excepciones.get(nombre)
        if dias is not None and len(dias):
            series.append({"type": "scatter", "name": f"Excepciones {nombre}", "color": color, "zIndex": 4,
                           "marker": {"symbol": "circle", "radius": 4, "lineColor": "@superficie", "lineWidth": 1},
                           "data": puntos(dias, 3), "tooltip": {"pointFormat": fila_tooltip("{point.y:,.1f}" + sufijo)}})
    opciones = historia(series, sufijo=sufijo, decimales=1, rango="1A")
    opciones["plotOptions"]["series"]["dataGrouping"] = {"enabled": False}
    opciones["plotOptions"]["column"] = {"pointPadding": 0, "groupPadding": 0, "borderWidth": 0, "borderRadius": 0}
    return opciones
