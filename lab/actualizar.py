"""Descarga los datos del laboratorio y arma los paneles que lee la aplicación.

Uso:

    python -m lab.actualizar                 # mercado diario y macro mensual (últimos 60 días)
    python -m lab.actualizar --completo      # toda la historia desde 2008 (diaria) y 2000 (mensual)
    python -m lab.actualizar --bancos        # estados financieros por banco del Banco Central
    python -m lab.actualizar --cmf           # cuadros de la CMF: solvencia, morosidad, provisiones, liquidez
    python -m lab.actualizar --catalogos     # catálogos completos del Banco Central y de la CMF
    python -m lab.actualizar --todo          # todo lo anterior

Las claves se leen desde variables de entorno o desde un archivo .env en la raíz: ``BCCH_TOKEN``
para el Banco Central, ``CMF_API_KEY`` para la CMF y ``FRED_API_KEY`` para FRED. La aplicación nunca descarga los datos del
catálogo: solo lee ``datos/``, así que no necesita claves para funcionar.

La API de la CMF permite 100 consultas al día y cada una cubre hasta doce meses: la actualización
normal pide solo el año en curso de cada cuadro, y un año completo ya guardado no se vuelve a pedir.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import warnings
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from lab import bancos
from lab.catalogo import DIARIAS, MENSUALES, MENSUALES_DESDE_DIARIO, Serie
from lab.datos import CARPETA, RAIZ

FUENTES = CARPETA / "fuentes"
DIARIO = CARPETA / "diario.csv.gz"
MENSUAL = CARPETA / "mensual.csv.gz"
BANCOS = CARPETA / "bancos.csv.gz"
METADATOS = CARPETA / "actualizacion.json"
INICIO_DIARIO = date(2008, 1, 1)
INICIO_MENSUAL = date(2000, 1, 1)
DIAS_SUPERPUESTOS = 60


def _guardar(tabla: pd.DataFrame, ruta: Path, **opciones) -> None:
    """Escribe primero en un archivo temporal y lo reemplaza solo si la escritura termina bien."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta.with_name(ruta.name + ".tmp")
    tabla.to_csv(temporal, compression="gzip" if ruta.suffix == ".gz" else None, **opciones)
    temporal.replace(ruta)


def _leer(ruta: Path) -> pd.DataFrame | None:
    return pd.read_csv(ruta, index_col="fecha", parse_dates=True) if ruta.exists() else None


def _cliente_bcch(pausa: float = 0.4):
    from dsaplicado import bcch

    return bcch.ClienteBCCh(bcch.leer_token(RAIZ), pausa=pausa)


def descargar_bcch(series: list[Serie], inicio: date, fin: date, cliente) -> pd.DataFrame:
    from dsaplicado import bcch

    columnas = {}
    for serie in series:
        try:
            columnas[serie.id] = cliente.serie(serie.codigo, inicio, fin)
        except bcch.ErrorBCCh as error:
            warnings.warn(f"Se omite {serie.id} ({serie.codigo}): {error}", stacklevel=2)
    return pd.DataFrame(columnas)


def descargar_fred(series: list[Serie], inicio: date) -> pd.DataFrame:
    from dsaplicado.datos import cargar_fred

    columnas = {}
    with tempfile.TemporaryDirectory() as carpeta:
        for serie in series:
            try:
                columnas[serie.id] = cargar_fred(serie.codigo, carpeta, actualizar=True)
            except Exception as error:  # noqa: BLE001 - una serie que falla no debe detener las demás
                _aviso(f"Se omite {serie.id} ({serie.codigo}) y se conservan sus datos anteriores: {error}")
    tabla = pd.DataFrame(columnas)
    tabla.index = pd.DatetimeIndex(tabla.index, name="fecha")
    return tabla.loc[str(inicio):]


# --- Mercado y macro -------------------------------------------------------------------------


def actualizar_mercado(completo: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    hoy = date.today()
    cliente = _cliente_bcch()
    anterior = None if completo else _leer(DIARIO)
    inicio = INICIO_DIARIO if anterior is None else (anterior.index[-1] - timedelta(days=DIAS_SUPERPUESTOS)).date()
    nuevo = pd.concat([
        descargar_bcch([s for s in DIARIAS if s.fuente == "BCCh"], inicio, hoy, cliente),
        descargar_fred([s for s in DIARIAS if s.fuente == "FRED"], inicio),
    ], axis=1, sort=True)
    nuevo.index.name = "fecha"
    diario = nuevo if anterior is None else nuevo.combine_first(anterior)
    diario = diario[[s.id for s in DIARIAS if s.id in diario]].dropna(how="all").sort_index()
    _guardar(diario, DIARIO, float_format="%.10g")

    # Las series mensuales se descargan completas: el Imacec y el IPC se revisan hacia atrás.
    normales = [s for s in MENSUALES if s.id not in MENSUALES_DESDE_DIARIO]
    mensual = descargar_bcch(normales, INICIO_MENSUAL, hoy, cliente)
    desde_diario = descargar_bcch([s for s in MENSUALES if s.id in MENSUALES_DESDE_DIARIO], INICIO_MENSUAL, hoy, cliente)
    if len(desde_diario):
        mensual = mensual.join(desde_diario.resample("MS").last(), how="outer")
    mensual.index = pd.DatetimeIndex(mensual.index).to_period("M").to_timestamp()
    mensual = mensual.groupby(level=0).last()
    mensual.index.name = "fecha"
    mensual = mensual[[s.id for s in MENSUALES if s.id in mensual]].dropna(how="all")
    _guardar(mensual, MENSUAL, float_format="%.10g")
    return diario, mensual


# --- Bancos -----------------------------------------------------------------------------------


def actualizar_bancos(completo: bool = False) -> None:
    """Partidas por banco del Banco Central, guardadas en ``datos/fuentes/bde/<partida>.csv``."""
    from dsaplicado import bcch

    carpeta = FUENTES / "bde"
    cliente = _cliente_bcch(pausa=0.3)
    hoy = date.today()
    for partida in bancos.PARTIDAS:
        ruta = carpeta / f"{partida.codigo}.csv"
        anterior = None if completo else _leer(ruta)
        inicio = INICIO_DIARIO if anterior is None else hoy - timedelta(days=430)
        entidades = [b.codigo for b in bancos.BANCOS] + [bancos.SISTEMA]
        if anterior is not None:
            entidades = [e for e in entidades if e in anterior.columns]
        columnas = {}
        for entidad in entidades:
            try:
                serie = cliente.serie(f"F022.{partida.codigo}.STO.Z.{entidad}.CLP.M", inicio, hoy)
            except bcch.ErrorBCCh:
                continue
            if len(serie):
                columnas[entidad] = serie
        nuevo = pd.DataFrame(columnas)
        nuevo.index.name = "fecha"
        tabla = nuevo if anterior is None else nuevo.combine_first(anterior)
        _guardar(tabla.sort_index(), ruta)


class SinAccesoCMF(RuntimeError):
    """La CMF no se puede consultar: falta la clave, no es válida, se agotó la cuota o la API no responde."""


def _tipo_error_cmf(error: Exception) -> str:
    """Clasifica un error de la API de la CMF según el mensaje del cliente de ``dsaplicado``.

    ``clave`` y ``cuota`` detienen la actualización completa: reintentar no sirve y solo gasta
    tiempo. ``sin_permiso`` y ``sin_datos`` afectan a un cuadro. ``transitorio`` se reintenta.
    """
    from dsaplicado import cmf

    texto = str(error)
    mensajes = cmf.MENSAJES_HTTP
    if mensajes[401] in texto:
        return "clave"
    if mensajes[429] in texto:
        return "cuota"
    if mensajes[403] in texto:
        return "sin_permiso"
    if mensajes[404] in texto:
        return "sin_datos"
    return "transitorio"


def actualizar_cmf(completo: bool = False, reintentos: int = 3, espera: float = 60.0,
                   fallas_maximas: int = 3) -> list[str]:
    """Cuadros de la CMF por año calendario, guardados apenas llega cada tramo.

    Un año ya completo en la caché no se vuelve a pedir, salvo el último. Ante un error de red o
    del servidor espera y reintenta; si sigue fallando, pasa al tramo siguiente sin perder lo ya
    guardado. Sin clave, con una clave rechazada, con la cuota agotada o con ``fallas_maximas``
    tramos seguidos sin respuesta, se detiene de inmediato con ``SinAccesoCMF``.
    """
    from dsaplicado import cmf

    try:
        cliente = cmf.ClienteCMF(cmf.leer_clave(RAIZ))
    except cmf.ErrorCMF as error:
        raise SinAccesoCMF(str(error)) from None
    carpeta = FUENTES / "cmf"
    carpeta.mkdir(parents=True, exist_ok=True)
    hoy = date.today()
    inicio = date.fromisoformat(bancos.INICIO_CMF)
    pendientes, fallas_seguidas = [], 0
    for nombre, tag in {**bancos.CUADROS_CMF, **bancos.CUADROS_LIQUIDEZ, **bancos.CUADROS_SISTEMA}.items():
        ruta = carpeta / f"{nombre}.csv"
        for anio in range(inicio.year, hoy.year + 1):
            desde, hasta = max(inicio, date(anio, 1, 1)), min(hoy, date(anio, 12, 31))
            guardado = pd.read_csv(ruta, parse_dates=["fecha"]) if ruta.exists() else pd.DataFrame(columns=["fecha"])
            meses = guardado.loc[guardado["fecha"].dt.year == anio, "fecha"].dt.month.nunique() if len(guardado) else 0
            if not completo and anio < hoy.year and (meses == 12 or (anio == inicio.year and meses > 0)):
                continue
            nuevo = None
            for intento in range(reintentos):
                try:
                    nuevo = cliente.cuadro(tag, desde, hasta)
                    break
                except (cmf.ErrorCMF, OSError) as error:
                    tipo = _tipo_error_cmf(error)
                    if tipo in ("clave", "cuota"):
                        detalle = cmf.MENSAJES_HTTP[401 if tipo == "clave" else 429]
                        raise SinAccesoCMF(f"{detalle} Se detiene en {nombre} {anio}.") from None
                    if tipo == "sin_datos":
                        nuevo = pd.DataFrame()
                        break
                    if tipo == "sin_permiso" or intento == reintentos - 1:
                        pendientes.append(f"{nombre} {anio}")
                        break
                    time.sleep(espera * (intento + 1))
            if nuevo is None:
                fallas_seguidas += 1
                if fallas_seguidas >= fallas_maximas:
                    raise SinAccesoCMF(f"La API no respondió en {fallas_seguidas} tramos seguidos. "
                                       "Pendientes: " + ", ".join(pendientes))
                continue
            fallas_seguidas = 0
            if nuevo.empty:
                continue
            combinado = pd.concat([guardado, nuevo]) if len(guardado) else nuevo
            combinado = combinado.drop_duplicates(["fecha", "codigo_serie"], keep="last")
            _guardar(combinado.sort_values(["codigo_serie", "fecha"]), ruta, index=False)
    if pendientes:
        warnings.warn("Tramos sin descargar de la CMF: " + ", ".join(pendientes), stacklevel=2)
    return pendientes


def armar_bancos() -> pd.DataFrame:
    """Une las partidas del Banco Central y los cuadros de la CMF en el panel largo de bancos."""
    diario = _leer(DIARIO)
    dolar = diario["dolar"].dropna().resample("MS").last() if diario is not None else pd.Series(dtype=float)
    uf = diario["uf"].dropna().resample("MS").last() if diario is not None else pd.Series(dtype=float)
    partidas = {}
    for partida in bancos.PARTIDAS:
        ruta = FUENTES / "bde" / f"{partida.codigo}.csv"
        if ruta.exists():
            partidas[partida.codigo] = pd.read_csv(ruta, index_col="fecha", parse_dates=True)
    leer = lambda nombre: pd.read_csv(FUENTES / "cmf" / f"{nombre}.csv")  # noqa: E731
    cuadros = {n: leer(n) for n in bancos.CUADROS_CMF if (FUENTES / "cmf" / f"{n}.csv").exists()}
    liquidez = {n: leer(n) for n in bancos.CUADROS_LIQUIDEZ if (FUENTES / "cmf" / f"{n}.csv").exists()}
    sistema = {n: leer(n) for n in bancos.CUADROS_SISTEMA if (FUENTES / "cmf" / f"{n}.csv").exists()}
    panel = bancos.armar_panel(partidas, cuadros, liquidez, dolar, uf, sistema)
    _guardar(panel, BANCOS, index=False, float_format="%.10g")
    return panel


# --- Catálogos -----------------------------------------------------------------------------------


def actualizar_catalogos() -> None:
    from dsaplicado import bcch

    from lab import explorador

    _guardar(explorador.descargar_catalogo_bcch(bcch.leer_token(RAIZ)), explorador.CATALOGO_BCCH, index=False)
    _guardar(explorador.descargar_catalogo_cmf(), explorador.CATALOGO_CMF, index=False)


def escribir_metadatos() -> dict:
    diario, mensual = _leer(DIARIO), _leer(MENSUAL)
    panel = pd.read_csv(BANCOS, parse_dates=["fecha"]) if BANCOS.exists() else None
    cmf = panel[panel["variable"].isin(list(bancos.CUADROS_CMF))] if panel is not None else None
    metadatos = {
        "actualizado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ultimo_dia": f"{diario.index[-1]:%Y-%m-%d}" if diario is not None else None,
        "ultimo_mes": f"{mensual.index[-1]:%Y-%m}" if mensual is not None else None,
        "ultimo_mes_bancos": f"{panel['fecha'].max():%Y-%m}" if panel is not None else None,
        "ultimo_mes_cmf": f"{cmf['fecha'].max():%Y-%m}" if cmf is not None and len(cmf) else None,
        "series_diarias": int(diario.shape[1]) if diario is not None else 0,
        "series_mensuales": int(mensual.shape[1]) if mensual is not None else 0,
        "ultimo_dato": {c: f"{diario[c].last_valid_index():%Y-%m-%d}" for c in diario} if diario is not None else {},
    }
    METADATOS.write_text(json.dumps(metadatos, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadatos


def _aviso(texto: str) -> None:
    """Imprime un aviso; en GitHub Actions aparece además en el resumen de la ejecución."""
    print(("::warning::" if os.environ.get("GITHUB_ACTIONS") == "true" else "Aviso: ") + texto, file=sys.stderr)


def main() -> None:
    argumentos = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argumentos.add_argument("--completo", action="store_true", help="descarga toda la historia")
    argumentos.add_argument("--bancos", action="store_true", help="estados financieros por banco")
    argumentos.add_argument("--cmf", action="store_true", help="cuadros de la CMF")
    argumentos.add_argument("--catalogos", action="store_true", help="catálogos completos del Banco Central y la CMF")
    argumentos.add_argument("--sin-mercado", action="store_true", help="no actualiza el mercado diario ni la macro")
    argumentos.add_argument("--todo", action="store_true", help="mercado, bancos, CMF y catálogos")
    a = argumentos.parse_args()
    if not a.sin_mercado:
        diario, mensual = actualizar_mercado(a.completo)
        print(f"Mercado: {len(diario):,} días hasta {diario.index[-1]:%d-%m-%Y}, {diario.shape[1]} series diarias "
              f"y {mensual.shape[1]} mensuales hasta {mensual.index[-1]:%m-%Y}.")
    if a.bancos or a.todo:
        actualizar_bancos(a.completo)
    if a.cmf or a.todo:
        try:
            pendientes = actualizar_cmf(a.completo)
            print("CMF: " + ("al día." if not pendientes else f"{len(pendientes)} tramos pendientes."))
        except SinAccesoCMF as error:
            # Los bancos del Banco Central ya se descargaron: se arma el panel con los cuadros guardados.
            _aviso(f"CMF sin actualizar: {error} El panel de bancos usa los cuadros ya guardados.")
    panel = armar_bancos()
    print(f"Bancos: {len(panel):,} datos, {panel['variable'].nunique()} variables y {panel['entidad'].nunique()} entidades.")
    if a.catalogos or a.todo:
        actualizar_catalogos()
        print("Catálogos del Banco Central y de la CMF actualizados.")
    escribir_metadatos()


if __name__ == "__main__":
    main()
