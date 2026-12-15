"""Piezas de HTML del laboratorio: tablas, alertas, lecturas, indicadores, fichas y exportación.

Las tablas se arman a mano, sin el Styler de pandas, para controlar el formato chileno de los
números y marcar las celdas que importan, como un p-valor bajo o un semáforo en rojo.
"""

from __future__ import annotations

from html import escape
from io import BytesIO

import numpy as np
import pandas as pd

from lab.formato import fecha_corta, num, vacio
from lab.textos import FICHAS, GLOSARIO


def _celda(valor, decimales: int, pvalor: bool) -> tuple[str, str]:
    """Texto y clase de una celda."""
    if isinstance(valor, (pd.Timestamp, np.datetime64)):
        return fecha_corta(valor), ""
    if isinstance(valor, (bool, np.bool_)):
        return "sí" if valor else "no", ""
    if isinstance(valor, (int, np.integer)) and not isinstance(valor, bool):
        return num(valor, 0), "num"
    if isinstance(valor, (float, np.floating)):
        if vacio(valor):
            return "–", "num"
        if not np.isfinite(valor):
            return "∞", "num"
        clase = "num"
        if pvalor:
            clase += " lb-p-bajo" if valor < 0.05 else (" lb-p-medio" if valor < 0.10 else "")
            return num(valor, 3), clase
        return num(valor, decimales), clase
    texto = str(valor)
    if texto in ("verde", "amarilla", "roja"):
        return f'<span class="lb-pill {texto}">{texto}</span>', ""
    return escape(texto), ""


def tabla(df: pd.DataFrame, decimales: int | dict = 3, indice: bool = True, titulo_indice: str = "",
          resaltar_filas: set | None = None) -> str:
    """Tabla HTML con números en formato chileno. Las columnas con «p-valor» marcan los valores bajos."""
    if df is None or df.empty:
        return '<div class="lb-vacio">Sin datos.</div>'
    resaltar_filas = resaltar_filas or set()
    cabecera = "".join(
        f'<th class="{"num" if pd.api.types.is_numeric_dtype(df[c]) else ""}">{escape(str(c))}</th>' for c in df.columns)
    if indice:
        cabecera = f"<th>{escape(titulo_indice)}</th>" + cabecera
    filas = []
    for etiqueta, fila in df.iterrows():
        celdas = []
        if indice:
            texto = fecha_corta(etiqueta) if isinstance(etiqueta, pd.Timestamp) else escape(
                " · ".join(map(str, etiqueta)) if isinstance(etiqueta, tuple) else str(etiqueta))
            celdas.append(f'<td class="lb-nombre">{texto}</td>')
        for columna, valor in fila.items():
            d = decimales.get(columna, 3) if isinstance(decimales, dict) else decimales
            texto, clase = _celda(valor, d, "p-valor" in str(columna))
            celdas.append(f'<td class="{clase}">{texto}</td>')
        clase_fila = ' class="lb-resaltada"' if etiqueta in resaltar_filas else ""
        filas.append(f"<tr{clase_fila}>{''.join(celdas)}</tr>")
    return (f'<div class="lb-tabla-marco"><table class="lb-tabla"><thead><tr>{cabecera}</tr></thead>'
            f'<tbody>{"".join(filas)}</tbody></table></div>')


def alertas(avisos: list[tuple[str, str]]) -> str:
    if not avisos:
        return ""
    elementos = "".join(f'<div class="lb-alerta {nivel}"><span class="lb-alerta-icono" aria-hidden="true">'
                        f'{"!" if nivel == "alto" else "i"}</span><div>{texto}</div></div>' for nivel, texto in avisos)
    return f'<div class="lb-alertas" role="status">{elementos}</div>'


def lectura(frases: list[tuple[str, str]]) -> str:
    elementos = "".join(f"<li><div><span class='lb-tema'>{escape(tema)}</span>{texto}</div></li>" for tema, texto in frases)
    return f"<ul class='lb-lectura'>{elementos}</ul>"


def kpis(elementos: list[tuple[str, str, str]]) -> str:
    """Indicadores: (etiqueta, valor, subtítulo)."""
    bloques = "".join(
        f'<div class="lb-kpi"><div class="lb-kpi-etiqueta"><span>{escape(e)}</span></div>'
        f'<div class="lb-kpi-valor">{v}</div><div class="lb-kpi-pie"><span class="lb-kpi-sub">{escape(s)}</span></div></div>'
        for e, v, s in elementos)
    return f'<div class="lb-kpis lb-compactas">{bloques}</div>'


def ficha(clave: str) -> str:
    f = FICHAS[clave]
    supuestos = "".join(f"<li>{escape(s)}</li>" for s in f.supuestos)
    limitaciones = "".join(f"<li>{escape(s)}</li>" for s in f.limitaciones)
    return (f'<article class="lb-ficha"><h3>{escape(f.nombre)}</h3><p>{escape(f.idea)}</p>'
            f'<div class="lb-ecuacion">$${f.ecuacion}$$</div>'
            f'<div class="lb-ficha-columnas"><div><h4>Supuestos</h4><ul>{supuestos}</ul></div>'
            f'<div><h4>Limitaciones</h4><ul>{limitaciones}</ul></div></div>'
            f'<p class="lb-referencia">{escape(f.referencia)}</p></article>')


def glosario() -> str:
    grupos: dict[str, list] = {}
    for t in GLOSARIO.values():
        grupos.setdefault(t.grupo, []).append(t)
    partes = []
    for grupo, terminos in grupos.items():
        tarjetas = "".join(f'<div class="lb-termino"><h4>{escape(t.nombre)}</h4><p class="lb-corto">{escape(t.corto)}</p>'
                           f"</div>" for t in terminos)
        partes.append(f'<section class="lb-glosario-grupo"><h3>{escape(grupo)}</h3><div class="lb-glosario">{tarjetas}'
                      f"</div></section>")
    return "".join(partes) + '<p id="glosario-vacio" class="lb-vacio" hidden>No hay términos con esa búsqueda.</p>'


def excel(hojas: dict[str, pd.DataFrame]) -> bytes:
    """Libro de Excel con una hoja por tabla. Los nombres de hoja se recortan a 31 caracteres."""
    salida = BytesIO()
    with pd.ExcelWriter(salida, engine="openpyxl") as libro:
        for nombre, df in hojas.items():
            if df is None or len(df) == 0:
                continue
            tabla_hoja = df.copy()
            if isinstance(tabla_hoja.columns, pd.MultiIndex):
                tabla_hoja.columns = [" · ".join(map(str, c)) for c in tabla_hoja.columns]
            tabla_hoja.to_excel(libro, sheet_name=nombre[:31])
    return salida.getvalue()
