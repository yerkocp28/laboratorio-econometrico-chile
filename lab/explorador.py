"""Explorador de los catálogos completos del Banco Central y de la CMF, con descarga a pedido.

El catálogo curado del laboratorio cubre las series más usadas. El explorador abre el resto: las
cerca de 26 mil series de la Base de Datos Estadísticos del Banco Central y las cerca de 38 mil
de la base BEST de la CMF. Cada serie se descarga una vez y queda en ``datos/demanda/``.

Las descargas necesitan las claves en el servidor: ``BCCH_TOKEN`` y ``CMF_API_KEY``, en el entorno
o en un archivo ``.env`` en la raíz. La CMF permite 100 consultas al día y cada una cubre hasta
doce meses, así que el explorador lleva la cuenta del día y avisa antes de agotarla.
"""

from __future__ import annotations

import json
import re
import tempfile
import unicodedata
from datetime import date, datetime, timedelta
from functools import cache
from pathlib import Path

import pandas as pd
import requests

from lab.catalogo import Serie
from lab.datos import CARPETA, RAIZ

CATALOGO_BCCH = CARPETA / "catalogo_bcch.csv.gz"
CATALOGO_CMF = CARPETA / "catalogo_cmf.csv.gz"
DEMANDA = CARPETA / "demanda"
CUOTA_CMF = 100
FRECUENCIA_BCCH = {"DAILY": "D", "MONTHLY": "M", "QUARTERLY": "T", "ANNUAL": "A"}


def normalizar(texto: str) -> str:
    """Minúsculas y sin tildes, para buscar sin importar cómo se escriba."""
    return unicodedata.normalize("NFD", str(texto)).encode("ascii", "ignore").decode().lower()


def raiz(palabra: str) -> str:
    """Quita el plural en español, para que «tasas» encuentre «tasa» y «colocaciones», «colocación»."""
    if len(palabra) > 5 and palabra.endswith("es"):
        return palabra[:-2]
    if len(palabra) > 3 and palabra.endswith("s"):
        return palabra[:-1]
    return palabra


# --- Catálogos ------------------------------------------------------------------------------


def descargar_catalogo_bcch(token: str) -> pd.DataFrame:
    """Todas las series de la Base de Datos Estadísticos, por frecuencia, con la función SearchSeries."""
    from dsaplicado import bcch

    filas = []
    for frecuencia in FRECUENCIA_BCCH:
        resp = requests.get(bcch.URL_API, params={"token": token, "function": "SearchSeries",
                                                  "frequency": frecuencia}, timeout=180)
        resp.raise_for_status()
        try:
            texto = resp.content.decode("utf-8")
        except UnicodeDecodeError:
            texto = resp.content.decode("cp1252")  # la API responde en Windows-1252
        filas += json.loads(texto).get("SeriesInfos") or []
    tabla = pd.DataFrame(filas).rename(columns={
        "seriesId": "codigo", "frequencyCode": "frecuencia", "spanishTitle": "nombre",
        "firstObservation": "desde", "lastObservation": "hasta"})
    tabla["frecuencia"] = tabla["frecuencia"].map(FRECUENCIA_BCCH)
    for columna in ("desde", "hasta"):
        tabla[columna] = pd.to_datetime(tabla[columna], format="%d-%m-%Y", errors="coerce").dt.date
    return tabla[["codigo", "frecuencia", "nombre", "desde", "hasta"]].dropna(subset=["codigo"])


def descargar_catalogo_cmf() -> pd.DataFrame:
    """Catálogo público de cuadros y series de la base BEST de la CMF."""
    from dsaplicado.cmf import URL_CATALOGO

    resp = requests.get(URL_CATALOGO, timeout=180)
    resp.raise_for_status()
    from io import BytesIO

    tabla = pd.read_csv(BytesIO(resp.content), sep=";", encoding="utf-8-sig", low_memory=False)
    tabla = tabla.rename(columns={"entidad_supervisada": "entidad", "nombre_cuadro": "cuadro", "tag_cuadro": "tag",
                                  "codigo_serie": "codigo", "nombre_serie": "nombre"})
    return tabla[["entidad", "cuadro", "tag", "codigo", "nombre"]].dropna(subset=["codigo"]).drop_duplicates("codigo")


@cache
def catalogo_bcch() -> pd.DataFrame:
    if not CATALOGO_BCCH.exists():
        return pd.DataFrame(columns=["codigo", "frecuencia", "nombre", "desde", "hasta", "_texto"])
    tabla = pd.read_csv(CATALOGO_BCCH, dtype=str)
    tabla["_texto"] = (tabla["nombre"].fillna("") + " " + tabla["codigo"]).map(normalizar)
    return tabla


@cache
def catalogo_cmf() -> pd.DataFrame:
    if not CATALOGO_CMF.exists():
        return pd.DataFrame(columns=["entidad", "cuadro", "tag", "codigo", "nombre", "_texto"])
    tabla = pd.read_csv(CATALOGO_CMF, dtype=str)
    tabla["_texto"] = (tabla["nombre"].fillna("") + " " + tabla["cuadro"].fillna("") + " " + tabla["codigo"]).map(
        normalizar)
    return tabla


def buscar(texto: str, fuente: str, frecuencia: str | None = None, entidad: str | None = None,
           limite: int = 150) -> pd.DataFrame:
    """Series cuyo nombre o código contienen todas las palabras buscadas, sin importar tildes."""
    tabla = catalogo_bcch() if fuente == "BCCh" else catalogo_cmf()
    if fuente == "BCCh" and frecuencia:
        tabla = tabla[tabla["frecuencia"] == frecuencia]
    if fuente == "CMF" and entidad:
        tabla = tabla[tabla["entidad"] == entidad]
    for palabra in normalizar(texto).split():
        tabla = tabla[tabla["_texto"].str.contains(re.escape(raiz(palabra)), regex=True)]
        if tabla.empty:
            break
    if fuente == "BCCh" and "hasta" in tabla:
        # Primero las series vigentes, luego las más largas.
        tabla = tabla.assign(_h=pd.to_datetime(tabla["hasta"], errors="coerce"), _d=pd.to_datetime(tabla["desde"],
                                                                                                    errors="coerce"))
        tabla = tabla.sort_values(["_h", "_d"], ascending=[False, True]).drop(columns=["_h", "_d"])
    return tabla.drop(columns="_texto").head(limite)


def entidades_cmf() -> list[str]:
    return sorted(catalogo_cmf()["entidad"].dropna().unique().tolist())


# --- Claves y cuota ---------------------------------------------------------------------------


def hay_clave(fuente: str) -> bool:
    try:
        if fuente == "BCCh":
            from dsaplicado import bcch

            bcch.leer_token(RAIZ)
        else:
            from dsaplicado import cmf

            cmf.leer_clave(RAIZ)
        return True
    except Exception:  # noqa: BLE001 - cualquier falla significa que no hay clave utilizable
        return False


@cache
def carpeta_demanda() -> Path:
    """Carpeta de las descargas a pedido: ``datos/demanda`` si se puede escribir; si no, la temporal del sistema.

    En algunos servicios de hosting la carpeta de la aplicación es de solo lectura.
    """
    for carpeta in (DEMANDA, Path(tempfile.gettempdir()) / "laboratorio_econometrico"):
        try:
            carpeta.mkdir(parents=True, exist_ok=True)
            prueba = carpeta / ".prueba_escritura"
            prueba.write_text("ok", encoding="utf-8")
            prueba.unlink()
            return carpeta
        except OSError:
            continue
    raise OSError("No hay una carpeta donde guardar las descargas.")


def _ruta_cuota() -> Path:
    return carpeta_demanda() / "cuota_cmf.json"


def consultas_cmf_hoy() -> int:
    ruta = _ruta_cuota()
    if not ruta.exists():
        return 0
    registro = json.loads(ruta.read_text(encoding="utf-8"))
    return int(registro.get(date.today().isoformat(), 0))


def _sumar_consultas(n: int) -> None:
    hoy = date.today().isoformat()
    _ruta_cuota().write_text(json.dumps({hoy: consultas_cmf_hoy() + n}), encoding="utf-8")


def consultas_necesarias(inicio: date, fin: date) -> int:
    """Consultas a la CMF para un rango: una por cada tramo de doce meses."""
    from dsaplicado.cmf import rangos_anuales

    return len(rangos_anuales(inicio, fin))


# --- Descargas a pedido ------------------------------------------------------------------------


def _ruta(fuente: str, codigo: str) -> Path:
    seguro = re.sub(r"[^A-Za-z0-9_.-]", "_", codigo)
    return carpeta_demanda() / f"{fuente.lower()}_{seguro}.csv"


def _vigente(ruta: Path, horas: int = 20) -> bool:
    return ruta.exists() and datetime.now() - datetime.fromtimestamp(ruta.stat().st_mtime) < timedelta(hours=horas)


def descargar_bcch(codigo: str, inicio: date = date(1990, 1, 1)) -> pd.Series:
    """Una serie cualquiera de la Base de Datos Estadísticos, con caché de un día."""
    ruta = _ruta("BCCh", codigo)
    if _vigente(ruta):
        return pd.read_csv(ruta, index_col="fecha", parse_dates=True)["valor"]
    from dsaplicado import bcch

    serie = bcch.ClienteBCCh(bcch.leer_token(RAIZ)).serie(codigo, inicio, date.today())
    if serie.empty:
        raise ValueError(f"La serie {codigo} no tiene datos.")
    serie.rename("valor").rename_axis("fecha").to_frame().to_csv(ruta)
    return serie.rename("valor")


def descargar_cmf(codigo: str, inicio: date, fin: date | None = None) -> pd.Series:
    """Una serie cualquiera de la base BEST de la CMF, cuidando la cuota diaria."""
    fin = fin or date.today()
    ruta = _ruta("CMF", f"{codigo}_{inicio:%Y%m}")
    if _vigente(ruta, horas=24 * 7):
        return pd.read_csv(ruta, index_col="fecha", parse_dates=True)["valor"]
    necesarias = consultas_necesarias(inicio, fin)
    if consultas_cmf_hoy() + necesarias > CUOTA_CMF:
        raise ValueError(f"La descarga necesita {necesarias} consultas y hoy quedan "
                         f"{CUOTA_CMF - consultas_cmf_hoy()} de {CUOTA_CMF}. Acorta el rango o vuelve mañana.")
    from dsaplicado import cmf

    cliente = cmf.ClienteCMF(cmf.leer_clave(RAIZ))
    try:
        tabla = cliente.serie(codigo, inicio, fin)
    finally:
        _sumar_consultas(cliente.consultas)
    if tabla.empty:
        raise ValueError(f"La serie {codigo} no tiene datos en ese rango.")
    serie = tabla.set_index("fecha")["valor"].astype(float).sort_index()
    serie.index = pd.DatetimeIndex(serie.index, name="fecha")
    serie.rename("valor").to_frame().to_csv(ruta)
    return serie.rename("valor")


def inferir_unidad(nombre: str, serie: pd.Series) -> str:
    """Unidad probable a partir del nombre: el usuario puede corregirla al agregar la serie."""
    texto = normalizar(nombre)
    if re.search(r"\btasa", texto) and "desocup" not in texto:
        return "tasa"
    if "variacion" in texto or "contribucion" in texto:
        return "var"
    if re.search(r"porcentaje|razon|indicador|ratio|%|\bporc\b", texto):
        return "pct"
    if "indice" in texto:
        return "indice"
    return "precio" if (serie > 0).all() else "otro"


def inferir_frecuencia(serie: pd.Series) -> str:
    """Frecuencia según la distancia típica entre fechas."""
    if len(serie) < 3:
        return "M"
    dias = pd.Series(serie.index).diff().dt.days.median()
    if dias <= 4:
        return "D"
    if dias <= 10:
        return "S"
    if dias <= 40:
        return "M"
    if dias <= 120:
        return "T"
    return "A"


def serie_de_sesion(id_: str, nombre: str, fuente: str, codigo: str, unidad: str, frecuencia: str) -> Serie:
    # Las series semanales se tratan como diarias: el laboratorio las puede llevar a cualquier frecuencia más baja.
    return Serie(id_, nombre, f"Agregadas en esta sesión ({fuente})", fuente, codigo,
                 "D" if frecuencia == "S" else frecuencia, unidad, "sesion")


def leer_csv(contenido: bytes) -> pd.DataFrame:
    """CSV subido por el usuario: la primera columna es la fecha y las demás son series numéricas.

    Acepta coma o punto y coma como separador, y coma o punto como separador decimal.
    """
    from io import StringIO

    texto = contenido.decode("utf-8-sig", errors="replace")
    separador = ";" if texto.count(";") > texto.count(",") else ","
    decimal = "," if separador == ";" else "."
    tabla = pd.read_csv(StringIO(texto), sep=separador, decimal=decimal)
    fechas = pd.to_datetime(tabla.iloc[:, 0], dayfirst=True, errors="coerce")
    if fechas.isna().mean() > 0.5:
        raise ValueError("La primera columna debe tener fechas, por ejemplo 2024-01-31 o 31-01-2024.")
    tabla = tabla.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    tabla.index = pd.DatetimeIndex(fechas, name="fecha")
    tabla = tabla[tabla.index.notna()].sort_index().dropna(how="all", axis=1)
    if tabla.empty:
        raise ValueError("No se encontraron columnas numéricas.")
    return tabla


def claves_disponibles() -> dict[str, bool]:
    return {"BCCh": hay_clave("BCCh"), "CMF": hay_clave("CMF")}
