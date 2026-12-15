"""Explorador de los catálogos completos del Banco Central y de la CMF, con descarga a pedido.

El catálogo curado del laboratorio cubre las series más usadas. El explorador abre el resto: las
cerca de 26 mil series de la Base de Datos Estadísticos del Banco Central y las cerca de 38 mil
de la base BEST de la CMF. Cada serie se descarga una vez y queda en ``datos/demanda/``.

Las descargas necesitan las claves en el servidor: ``BCCH_TOKEN`` y ``CMF_API_KEY``, en el entorno
o en un archivo ``.env`` en la raíz. La CMF permite 100 consultas al día y cada una cubre hasta
doce meses, así que el explorador lleva la cuenta del día y avisa antes de agotarla.

En una app pública, cualquier visitante descarga con las claves del servidor. Por eso las
descargas del Banco Central también tienen un tope diario compartido por todos los visitantes:
``LAB_CUOTA_BCCH`` (50 por defecto; 0 las desactiva).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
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
CUOTA_BCCH = int(os.environ.get("LAB_CUOTA_BCCH", "50"))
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


_CANDADO_CUOTA = threading.Lock()


def _ruta_cuota() -> Path:
    return carpeta_demanda() / "cuota.json"


def _registro_hoy() -> dict:
    """Consultas del día por fuente, compartidas por todas las sesiones del servidor."""
    ruta = _ruta_cuota()
    try:
        registro = json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}
    except (OSError, ValueError):
        registro = {}
    return registro if registro.get("fecha") == date.today().isoformat() else {"fecha": date.today().isoformat()}


def consultas_hoy(fuente: str) -> int:
    return int(_registro_hoy().get(fuente, 0))


def consultas_cmf_hoy() -> int:
    return consultas_hoy("CMF")


def _sumar_consultas(n: int, fuente: str = "CMF") -> None:
    with _CANDADO_CUOTA:
        registro = _registro_hoy()
        registro[fuente] = int(registro.get(fuente, 0)) + n
        _ruta_cuota().write_text(json.dumps(registro), encoding="utf-8")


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
    if consultas_hoy("BCCh") >= CUOTA_BCCH:
        raise ValueError(f"Se alcanzó el tope de {CUOTA_BCCH} descargas diarias del Banco Central en este servidor. "
                         "Las series ya descargadas siguen disponibles; las nuevas, mañana.")
    from dsaplicado import bcch

    _sumar_consultas(1, "BCCh")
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


_SIN_HTML = str.maketrans({"<": "‹", ">": "›", '"': "”", "'": "’", "`": "’"})


def texto_seguro(texto: str) -> str:
    """Cambia los caracteres que abren etiquetas o cierran atributos HTML por equivalentes tipográficos.

    Los nombres de las series de la sesión vienen de archivos subidos o de catálogos externos y
    terminan dentro del HTML de lecturas, gráficos y tablas: se limpian una vez, al entrar.
    """
    return str(texto).translate(_SIN_HTML)


def id_seguro(*partes: str) -> str:
    """Id de una serie de la sesión: solo letras, números, punto, guion y guion bajo."""
    return re.sub(r"[^\w.-]", "_", "_".join(map(str, partes)))


def serie_de_sesion(id_: str, nombre: str, fuente: str, codigo: str, unidad: str, frecuencia: str) -> Serie:
    # Las series semanales se tratan como diarias: el laboratorio las puede llevar a cualquier frecuencia más baja.
    return Serie(id_, texto_seguro(nombre), f"Agregadas en esta sesión ({fuente})", fuente, texto_seguro(codigo),
                 "D" if frecuencia == "S" else frecuencia, unidad, "sesion")


def _a_numero(columna: pd.Series, separador: str) -> pd.Series:
    """Texto a número, con el separador decimal y el de miles que use la columna.

    «1.234,5» y «1,234.5» valen 1234,5: el decimal es el signo que va al final. Con un solo signo,
    varios puntos o comas en un valor son de miles; si no, una coma es decimal salvo en un archivo
    separado por comas (allí solo aparece entre comillas, como en «"1,234"»), y un punto es
    decimal siempre. «1.234» solo, sin más pistas en la columna, se lee como 1,234.
    """
    texto = columna.astype("string").str.replace(r"[\s $%]", "", regex=True)
    valores = texto.dropna()
    comas, puntos = valores.str.contains(",", regex=False), valores.str.contains(".", regex=False)
    ambos = comas & puntos
    if ambos.any():
        coma_al_final = valores[ambos].str.rfind(",") > valores[ambos].str.rfind(".")
        decimal = "," if coma_al_final.mean() >= 0.5 else "."
    elif comas.any() and puntos.any():
        decimal = "." if separador == "," else ","
    elif comas.any():
        decimal = "." if valores.str.count(",").gt(1).any() or separador == "," else ","
    else:
        decimal = "," if valores.str.count(r"\.").gt(1).any() else "."
    miles = "." if decimal == "," else ","
    normal = texto.str.replace(miles, "", regex=False).str.replace(decimal, ".", regex=False)
    return pd.to_numeric(normal, errors="coerce").astype(float)


def leer_csv(contenido: bytes) -> pd.DataFrame:
    """CSV subido por el usuario: la primera columna es la fecha y las demás son series numéricas.

    El separador de columnas sale de la primera línea (punto y coma, tabulación o coma). Los números
    aceptan coma o punto decimal y separador de miles, también los símbolos $ y %.
    """
    from io import StringIO

    texto = contenido.decode("utf-8-sig", errors="replace")
    cabecera = texto.split("\n", 1)[0]
    separador = ";" if ";" in cabecera else ("\t" if "\t" in cabecera else ",")
    tabla = pd.read_csv(StringIO(texto), sep=separador, dtype=str)
    primera = tabla.iloc[:, 0].astype("string").str.strip()
    iso = primera.str.match(r"\d{4}-\d{1,2}-\d{1,2}").mean() > 0.5  # 2024-01-31; si no, el día va primero
    fechas = pd.to_datetime(primera, format="ISO8601" if iso else None, dayfirst=not iso, errors="coerce")
    if fechas.isna().mean() > 0.5:
        raise ValueError("La primera columna debe tener fechas, por ejemplo 2024-01-31 o 31-01-2024.")
    tabla = tabla.iloc[:, 1:].apply(_a_numero, separador=separador)
    tabla.index = pd.DatetimeIndex(fechas, name="fecha")
    tabla = tabla[tabla.index.notna()].sort_index().dropna(how="all", axis=1)
    if tabla.empty:
        raise ValueError("No se encontraron columnas numéricas.")
    return tabla


def claves_disponibles() -> dict[str, bool]:
    return {"BCCh": hay_clave("BCCh"), "CMF": hay_clave("CMF")}
