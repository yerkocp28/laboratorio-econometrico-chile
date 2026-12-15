"""Formato de números y fechas en español de Chile."""

from __future__ import annotations

import numpy as np
import pandas as pd

DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
         "noviembre", "diciembre"]
MENOS = "−"


def vacio(x) -> bool:
    return x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x))


def num(x, decimales: int = 2) -> str:
    """Número con punto de miles y coma decimal; el signo menos es tipográfico."""
    if vacio(x):
        return "–"
    texto = f"{x:,.{decimales}f}".replace(",", "§").replace(".", ",").replace("§", ".")
    if texto.startswith("-"):
        cuerpo = texto[1:]
        return cuerpo if set(cuerpo) <= set("0,.") else MENOS + cuerpo  # −0,00 se muestra como 0,00
    return texto


def con_signo(x, decimales: int = 1, sufijo: str = "") -> str:
    """Número con signo explícito: +2,0 pb, −0,35%. El cero redondeado va sin signo."""
    if vacio(x):
        return "–"
    redondeado = round(float(x), decimales)
    texto = num(abs(redondeado), decimales)
    signo = "+" if redondeado > 0 else MENOS if redondeado < 0 else ""
    return f"{signo}{texto}{sufijo}"


def valor(x, unidad: str, decimales: int = 2) -> str:
    """Último dato: las tasas con %, los precios en su unidad."""
    return f"{num(x, decimales)}%" if unidad == "tasa" else num(x, decimales)


def cambio(x, unidad: str) -> str:
    """Cambio: las tasas en puntos base, los precios en porcentaje."""
    return con_signo(x, 1, " pb") if unidad == "tasa" else con_signo(x, 2, "%")


def fecha_corta(fecha) -> str:
    return f"{pd.Timestamp(fecha):%d-%m-%Y}"


def fecha_larga(fecha, con_dia: bool = True) -> str:
    """Fecha como «jueves 11 de diciembre de 2026»."""
    f = pd.Timestamp(fecha)
    texto = f"{f.day} de {MESES[f.month - 1]} de {f.year}"
    return f"{DIAS[f.weekday()]} {texto}" if con_dia else texto
