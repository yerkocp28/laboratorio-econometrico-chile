"""Laboratorio econométrico Chile: volatilidad, correlación, VaR, VAR estructural y cointegración con datos reales.

Ejecutar con:  shiny run app.py
La aplicación lee los paneles de datos/, que arma lab/actualizar.py. Las series del explorador y los
CSV subidos viven en la sesión. Cada estimación corre en segundo plano (ExtendedTask), así la página
sigue respondiendo mientras se estima.
"""

from __future__ import annotations

import asyncio
import html
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from shiny import App, reactive, render, req, ui

from lab import bancos, catalogo, codigo
from lab import correlacion as co
from lab import datos
from lab import diagnosticos as dg
from lab import explorador, riesgo, svar, tareas, textos, vistas
from lab import graficos as hc
from lab import volatilidad as vo
from lab.formato import fecha_corta, num

RAIZ = Path(__file__).parent
RUTA_METADATOS = RAIZ / "datos" / "actualizacion.json"
METADATOS = json.loads(RUTA_METADATOS.read_text(encoding="utf-8")) if RUTA_METADATOS.exists() else {}
HIGHCHARTS = "https://cdn.jsdelivr.net/npm/highcharts@12.6.2"
MODULOS_HIGHCHARTS = ["highstock.js", "highcharts-more.js", "modules/heatmap.js", "modules/exporting.js",
                      "modules/export-data.js", "modules/offline-exporting.js", "modules/accessibility.js"]
KATEX = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"
HOY = date.today()

FRECUENCIAS = {"D": "Diaria", "S": "Semanal", "M": "Mensual", "T": "Trimestral"}
AGREGACION = {"promedio": "Promedio del período", "fin": "Último dato del período"}
REESTIMACION = {"A": "Cada año", "S": "Cada semestre", "T": "Cada trimestre"}
NIVELES_VAR = {"0.95": "95%", "0.975": "97,5%", "0.99": "99%"}
CONFIANZAS = {"0.68": "68%", "0.9": "90%", "0.95": "95%"}
SIGNOS = {"0": "libre", "1": "sube", "-1": "baja"}
SVAR_ORDEN = ["ust_10a", "cobre_mensual", "tpm", "spc_2a", "spc_10a", "dolar"]


# --- Piezas de interfaz ------------------------------------------------------------------------


def ayuda(clave: str):
    termino = textos.GLOSARIO[clave]
    icono = ui.span("i", class_="lb-info", tabindex="0", role="img", aria_label=f"Qué es: {termino.nombre}")
    return ui.tooltip(icono, termino.corto, placement="top")


def tarjeta(titulo, *contenido, sub=None, clave: str | None = None, acciones=None, clase: str = ""):
    cabecera = ui.card_header(
        ui.div(ui.div(titulo, ayuda(clave) if clave else None, class_="lb-card-titulo"),
               ui.div(sub, class_="lb-card-sub") if sub is not None else None),
        ui.div(*acciones, class_="lb-card-acciones") if acciones else None,
    )
    return ui.card(cabecera, *contenido, class_=clase or None)


def encabezado(titulo: str, subtitulo: str, clave_ficha: str | None = None):
    return ui.div(
        ui.div(ui.h1(titulo, class_="lb-h1"), ui.p(subtitulo, class_="lb-sub")),
        ui.input_action_button(f"ficha_{clave_ficha}", "Cómo funciona el modelo", class_="btn-lb") if clave_ficha else None,
        class_="lb-encabezado",
    )


def segmentado(id_: str, opciones, seleccion: str, etiqueta=None):
    return ui.div(ui.input_radio_buttons(id_, etiqueta, opciones, selected=seleccion, inline=True),
                  class_="lb-seg lb-seg-bloque")


def selector_series(id_: str, etiqueta: str, seleccion, multiple: bool = True, maximo: int = 6):
    return ui.input_selectize(id_, etiqueta, catalogo.opciones(), selected=seleccion, multiple=multiple, width="100%",
                              remove_button=multiple,
                              options={"maxItems": maximo if multiple else 1, "placeholder": "Busca una serie"})


def bloque_datos(prefijo: str, frecuencia: str, modo: str, desde: str, alinear: bool = True):
    """Controles comunes: frecuencia, transformación, agregación, rango y alineación."""
    return ui.TagList(
        ui.input_select(f"{prefijo}_frecuencia", "Frecuencia", FRECUENCIAS, selected=frecuencia),
        ui.input_select(f"{prefijo}_modo", ui.span("Transformación ", ayuda("transformacion")), datos.MODOS,
                        selected=modo),
        ui.input_date_range(f"{prefijo}_rango", "Rango", start=desde, end=HOY, min="1990-01-01", max=HOY,
                            format="dd-mm-yyyy", language="es", separator=" a "),
        ui.input_select(f"{prefijo}_agregacion", "Al bajar de frecuencia", AGREGACION, selected="promedio"),
        ui.input_checkbox(f"{prefijo}_alinear", ui.span("Alinear al día de mercado ", ayuda("alineacion")), alinear),
    )


def botones(prefijo: str, etiqueta: str = "Estimar"):
    return ui.div(
        ui.input_task_button(f"{prefijo}_estimar", etiqueta, label_busy="Estimando…", class_="btn-primary lb-boton"),
        ui.div(ui.input_action_button(f"{prefijo}_codigo", "Ver código", class_="btn-lb"),
               ui.download_button(f"{prefijo}_excel", "Excel", class_="btn-lb"), class_="lb-botones-sec"),
        class_="lb-botones",
    )


def barra(*contenido, ancho: int = 320):
    return ui.sidebar(*contenido, width=ancho, open={"desktop": "open", "mobile": "closed"}, class_="lb-barra")


LOGO = ui.HTML('<span class="lb-logo" aria-hidden="true"><svg viewBox="0 0 16 16"><path d="M1.5 12.5 C4 12.5 4.5 4 '
               '8 4 S12 9 14.5 9" fill="none" stroke-width="2" stroke-linecap="round"/></svg></span>')
MARCA = ui.span(LOGO, ui.span("Laboratorio econométrico"), ui.span("Chile", class_="lb-marca-pais"), class_="lb-marca")

CABEZA = ui.head_content(
    ui.tags.meta(name="description", content="Modelos econométricos de volatilidad, correlación, VaR, VAR estructural y "
                                             "cointegración con datos reales del Banco Central de Chile y la CMF."),
    ui.tags.link(rel="preconnect", href="https://fonts.googleapis.com"),
    ui.tags.link(rel="stylesheet", href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap"),
    ui.tags.link(rel="stylesheet", href=f"{KATEX}/katex.min.css"),
    # La tabla del explorador trae requirejs: mientras cargan Highcharts y KaTeX se oculta ``define`` para que
    # queden como variables globales y no como módulos AMD.
    ui.tags.script("window.__lbDefine = window.define; window.define = undefined;"),
    ui.tags.script(src=f"{KATEX}/katex.min.js"),
    ui.tags.script(src=f"{KATEX}/contrib/auto-render.min.js"),
    *[ui.tags.script(src=f"{HIGHCHARTS}/{modulo}") for modulo in MODULOS_HIGHCHARTS],
    ui.tags.script("window.define = window.__lbDefine;"),
    ui.tags.link(rel="icon", href="estatico/icono.svg", type="image/svg+xml"),
    ui.tags.link(rel="stylesheet", href="estatico/lab.css"),
    ui.tags.script(src="estatico/lab.js"),
)

# --- Datos ---------------------------------------------------------------------------------------

datos_series = ui.nav_panel(
    "Series y diagnóstico",
    ui.layout_sidebar(
        barra(
            selector_series("dat_series", "Series", ["dolar", "cobre", "spc_10a", "ust_10a"]),
            bloque_datos("dat", "D", "cambios", "2013-01-01"),
            ui.download_button("dat_csv", "Descargar los datos preparados", class_="btn-lb"),
        ),
        ui.output_ui("dat_alertas"),
        tarjeta("Series preparadas", ui.output_ui("dat_grafico"), sub=ui.output_text("dat_sub", inline=True)),
        ui.layout_columns(
            tarjeta("Estadísticos", ui.output_ui("dat_estadisticos"),
                    sub="Momentos, extremos y normalidad. Curtosis en exceso: 0 en la normal."),
            tarjeta("Raíz unitaria", ui.output_ui("dat_raiz"), clave="adf_kpss",
                    sub="ADF supone raíz unitaria; KPSS, estacionariedad. En verde, p-valores bajo 5%."),
            col_widths=(7, 5),
        ),
        ui.layout_columns(
            tarjeta("Autocorrelación", ui.input_select("dat_acf_serie", None, {}, width="100%"),
                    segmentado("dat_acf_tipo", {"acf": "ACF", "pacf": "PACF", "acf cuadrados": "ACF de los cuadrados"},
                               "acf cuadrados"),
                    ui.output_ui("dat_acf"), clave="arch_lm",
                    sub="Si los cuadrados se autocorrelacionan, la volatilidad se agrupa: hay espacio para un GARCH."),
            tarjeta("Ljung-Box y ARCH-LM", ui.output_ui("dat_pruebas"), clave="ljung_box",
                    sub="p-valores de autocorrelación en la serie y en sus cuadrados."),
            col_widths=(7, 5),
        ),
        ui.layout_columns(
            tarjeta("Correlación de la muestra", ui.output_ui("dat_mapa"), sub="Correlación de Pearson de las series "
                                                                            "preparadas."),
            tarjeta("Desfase entre dos series", ui.output_ui("dat_cruzadas"), clave="alineacion",
                    sub="Correlación de la primera serie en t con la segunda en t + k, con las fechas tal como se "
                        "publican. Un máximo fuera de k = 0 delata un desfase."),
            col_widths=(5, 7),
        ),
    ),
)

opciones_variables = {}
_CON_DATOS = set(datos.panel_bancos()["variable"].unique())
for _v in bancos.VARIABLES.values():
    if not _v.solo_sistema and _v.codigo in _CON_DATOS:
        opciones_variables.setdefault(_v.grupo, {})[_v.codigo] = _v.nombre
opciones_bancos = {"Z": "Sistema bancario", **{b.codigo: b.nombre for b in bancos.BANCOS if b.vigente},
                   **{b.codigo: f"{b.nombre} (histórico)" for b in bancos.BANCOS if not b.vigente}}

datos_bancos = ui.nav_panel(
    "Bancos",
    ui.layout_sidebar(
        barra(
            ui.input_selectize("ban_variable", "Indicador", opciones_variables, selected="mora90", width="100%"),
            ui.input_selectize("ban_entidades", "Bancos", opciones_bancos, selected=["Z", "BSAN", "BDCH", "BEST", "BBCI"],
                               multiple=True, remove_button=True, width="100%", options={"maxItems": 10}),
            ui.input_action_button("ban_agregar", "Agregar a las series de la sesión", class_="btn-primary lb-boton"),
            ui.p("Las series agregadas aparecen en todos los selectores del laboratorio, en el grupo «Bancos».",
                 class_="lb-nota-barra"),
        ),
        tarjeta("Indicador por banco", ui.output_ui("ban_grafico"), sub=ui.output_text("ban_sub", inline=True)),
        tarjeta("Último dato", ui.output_ui("ban_tabla")),
    ),
)

datos_explorador = ui.nav_panel(
    "Explorador BCCh y CMF",
    ui.layout_sidebar(
        barra(
            segmentado("exp_fuente", {"BCCh": "Banco Central", "CMF": "CMF"}, "BCCh", "Catálogo"),
            ui.input_text("exp_texto", "Buscar", placeholder="Por ejemplo: tasa colocación vivienda", width="100%"),
            ui.panel_conditional("input.exp_fuente === 'BCCh'",
                                 ui.input_select("exp_frecuencia", "Frecuencia",
                                                 {"": "Todas", "D": "Diaria", "M": "Mensual", "T": "Trimestral",
                                                  "A": "Anual"})),
            ui.panel_conditional("input.exp_fuente === 'CMF'",
                                 ui.input_select("exp_entidad", "Entidades supervisadas", {})),
            ui.output_ui("exp_claves"),
        ),
        tarjeta("Resultados", ui.output_data_frame("exp_resultados"), sub=ui.output_text("exp_sub", inline=True)),
        tarjeta("Serie elegida", ui.output_ui("exp_detalle"),
                ui.layout_columns(
                    ui.input_select("exp_unidad", "Unidad", {"tasa": "Tasa de interés, %", "pct": "Razón en %",
                                                             "var": "Variación en %", "precio": "Precio o nivel positivo",
                                                             "indice": "Índice", "monto": "Monto positivo",
                                                             "otro": "Otro, puede ser negativo"}),
                    ui.input_date("exp_desde", "Desde", value="2018-01-01", format="dd-mm-yyyy", language="es"),
                    col_widths=(6, 6)),
                ui.input_task_button("exp_agregar", "Descargar y agregar a la sesión", label_busy="Descargando…",
                                     class_="btn-primary lb-boton"),
                ui.output_ui("exp_estado")),
    ),
)

datos_csv = ui.nav_panel(
    "Subir CSV",
    ui.layout_columns(
        tarjeta("Subir una serie propia",
                ui.p("La primera columna debe tener fechas y las demás, números. Acepta coma, punto y coma o "
                     "tabulación como separador, y números como 1.234,5 o 1,234.5. Cada columna se agrega como una "
                     "serie de la sesión.", class_="lb-texto"),
                ui.input_file("csv_archivo", None, accept=[".csv", ".txt"], button_label="Elegir archivo",
                              placeholder="Ningún archivo"),
                ui.input_select("csv_unidad", "Unidad de las columnas", {"precio": "Precio o nivel positivo",
                                                                         "tasa": "Tasa de interés, %",
                                                                         "pct": "Razón en %", "var": "Variación en %",
                                                                         "otro": "Otro, puede ser negativo"}),
                ui.input_action_button("csv_agregar", "Agregar a la sesión", class_="btn-primary lb-boton")),
        tarjeta("Vista previa", ui.output_ui("csv_vista")),
        col_widths=(5, 7),
    ),
)

datos_sesion = ui.nav_panel(
    "Series de la sesión",
    tarjeta("Series agregadas en esta sesión", ui.output_ui("ses_tabla"),
            sub="Viven mientras la página esté abierta. Para conservarlas, descarga los datos desde la sección Series.",
            acciones=[ui.input_action_button("ses_limpiar", "Quitar todas", class_="btn-lb")]),
)

pagina_datos = ui.nav_panel(
    "Datos",
    encabezado("Datos", "Más de cien series curadas del Banco Central, la CMF y FRED, el resto de sus catálogos a un "
                        "clic, y tus propios datos. Diagnostica antes de estimar."),
    ui.div(ui.navset_pill(datos_series, datos_bancos, datos_explorador, datos_csv, datos_sesion, id="datos_pestana"),
           class_="lb-navset"),
    value="datos",
)

# --- Volatilidad ----------------------------------------------------------------------------------

vol_estimacion = ui.nav_panel(
    "Estimación",
    ui.output_ui("vol_estado"),
    ui.output_ui("vol_kpis"),
    tarjeta("Volatilidad condicional anualizada", ui.output_ui("vol_grafico"),
            sub="Pronóstico a un período de cada modelo, con la información hasta el día anterior."),
    ui.layout_columns(
        tarjeta("Comparación de modelos", ui.output_ui("vol_comparacion"), clave="aic",
                sub="Más baja es mejor en AIC y BIC. La vida media está en períodos de la frecuencia elegida."),
        tarjeta("Lectura", ui.output_ui("vol_lectura")),
        col_widths=(7, 5),
    ),
    ui.layout_columns(
        tarjeta("Curva de impacto de noticias", ui.output_ui("vol_impacto"), clave="impacto_noticias",
                sub="Volatilidad del período siguiente según el shock de hoy."),
        tarjeta("Pronóstico de la volatilidad", ui.output_ui("vol_pronostico"),
                sub="Anualizada, por horizonte. Los GARCH vuelven a su nivel de largo plazo; la EWMA queda plana."),
        col_widths=(6, 6),
    ),
    tarjeta("Parámetros", ui.input_select("vol_modelo_param", None, {}, width="280px"), ui.output_ui("vol_tabla_parametros"),
            sub="Errores estándar robustos de arch. ω y la media están en la escala de la serie."),
    ui.layout_columns(
        tarjeta("Diagnóstico de los residuos", ui.output_ui("vol_residuos"), clave="ljung_box",
                sub="Si el modelo captura la volatilidad, no quedan efectos ARCH: p-valores altos en las tres primeras."),
        tarjeta("Cuantiles de los residuos", ui.output_ui("vol_qq"), clave="qq",
                sub="Frente a la distribución estimada."),
        col_widths=(6, 6),
    ),
)

vol_fuera = ui.nav_panel(
    "Pronóstico fuera de muestra",
    tarjeta("Configuración",
            ui.layout_columns(
                ui.input_date("vof_inicio", "Inicio de la prueba", value="2018-01-01", format="dd-mm-yyyy", language="es"),
                ui.input_select("vof_cada", "Reestimación", REESTIMACION, selected="A"),
                ui.div(ui.input_task_button("vof_estimar", "Comparar fuera de muestra", label_busy="Comparando…",
                                            class_="btn-primary lb-boton"), class_="lb-alinear-abajo"),
                col_widths=(4, 4, 4)),
            sub="Usa la serie y los modelos de la barra lateral. En cada corte se reestiman los modelos con la historia "
                "hasta ese día.", clave="qlike"),
    ui.output_ui("vof_estado"),
    ui.layout_columns(
        tarjeta("Pérdidas y pruebas", ui.output_ui("vof_tabla"), clave="mcs"),
        tarjeta("Lectura", ui.output_ui("vof_lectura")),
        col_widths=(8, 4),
    ),
    tarjeta("Pronósticos fuera de muestra", ui.output_ui("vof_grafico"),
            sub="Volatilidad anualizada pronosticada por cada modelo y el valor absoluto del cambio realizado."),
)

vol_simulacion = ui.nav_panel(
    "Simulación",
    ui.layout_columns(
        tarjeta("Parámetros verdaderos",
                ui.input_select("sim_modelo", "Modelo", {"garch": "GARCH(1,1)", "gjr": "GJR-GARCH(1,1)",
                                                         "egarch": "EGARCH(1,1)"}),
                ui.input_select("sim_dist", "Distribución", {"normal": "Normal", "t": "t de Student"}, selected="t"),
                ui.layout_columns(ui.input_numeric("sim_omega", "ω", 0.02, step=0.01),
                                  ui.input_numeric("sim_alpha", "α", 0.06, step=0.01), col_widths=(6, 6)),
                ui.layout_columns(ui.input_numeric("sim_gamma", "γ", 0.04, step=0.01),
                                  ui.input_numeric("sim_beta", "β", 0.90, step=0.01), col_widths=(6, 6)),
                ui.layout_columns(ui.input_numeric("sim_nu", "ν", 7, step=1),
                                  ui.input_numeric("sim_n", "Observaciones", 2500, min=300, max=20000, step=500),
                                  col_widths=(6, 6)),
                ui.input_numeric("sim_semilla", "Semilla", 1, min=0, step=1),
                ui.input_task_button("sim_estimar", "Simular y estimar", label_busy="Simulando…",
                                     class_="btn-primary lb-boton"),
                sub="Elige un modelo, simúlalo y comprueba si la estimación recupera los parámetros."),
        ui.div(
            tarjeta("¿Recupera la estimación los parámetros?", ui.output_ui("sim_tabla"),
                    sub="Con pocos datos, la persistencia se estima con mucho error: prueba con 500 y con 10.000."),
            tarjeta("Serie simulada y volatilidad verdadera", ui.output_ui("sim_grafico")),
        ),
        col_widths=(4, 8),
    ),
)

pagina_volatilidad = ui.nav_panel(
    "Volatilidad",
    encabezado("Volatilidad", "EWMA, GARCH, GJR y EGARCH sobre cualquier serie: ajuste, asimetría, pronóstico, "
                              "diagnóstico y comparación fuera de muestra.", "garch"),
    ui.layout_sidebar(
        barra(
            selector_series("vol_serie", "Serie", "dolar", multiple=False),
            bloque_datos("vol", "D", "cambios", "2010-01-01"),
            ui.hr(),
            ui.input_checkbox_group("vol_modelos", "Modelos", {k: v for k, v in vo.MODELOS.items()},
                                    selected=list(vo.MODELOS)),
            ui.layout_columns(ui.input_numeric("vol_p", "p (β)", 1, min=1, max=3),
                              ui.input_numeric("vol_q", "q (α)", 1, min=1, max=3), col_widths=(6, 6)),
            ui.input_select("vol_dist", "Distribución", vo.DISTRIBUCIONES, selected="t"),
            ui.input_select("vol_media", "Media", vo.MEDIAS, selected="Constant"),
            ui.input_slider("vol_lambda", "λ de la EWMA", 0.80, 0.995, 0.94, step=0.005),
            ui.input_checkbox("vol_estimar_lambda", "Estimar λ por máxima verosimilitud", False),
            ui.input_slider("vol_horizonte", "Horizonte del pronóstico", 5, 250, 60, step=5),
            botones("vol"),
        ),
        ui.div(ui.navset_pill(vol_estimacion, vol_fuera, vol_simulacion, id="vol_pestana"), class_="lb-navset"),
    ),
    value="volatilidad",
)

# --- Correlación ----------------------------------------------------------------------------------

pagina_correlacion = ui.nav_panel(
    "Correlación",
    encabezado("Correlación dinámica", "Correlación móvil, EWMA, constante y DCC entre dos a seis series, con el efecto "
                                       "de alinear las fechas.", "dcc"),
    ui.layout_sidebar(
        barra(
            selector_series("cor_series", "Series", ["dolar", "cobre", "spc_10a", "ust_10a"]),
            bloque_datos("cor", "D", "cambios", "2013-01-01"),
            ui.hr(),
            ui.input_checkbox_group("cor_metodos", "Métodos", co.METODOS, selected=["movil", "ewma", "ccc", "dcc"]),
            ui.input_numeric("cor_ventana", "Ventana móvil, períodos", 250, min=20, max=2000, step=10),
            ui.input_slider("cor_lambda", "λ de la EWMA", 0.80, 0.995, 0.94, step=0.005),
            ui.input_select("cor_marginal", "GARCH de cada serie", {"garch": "GARCH(1,1)", "gjr": "GJR-GARCH(1,1)"}),
            ui.input_select("cor_dist", "Distribución", {"normal": "Normal", "t": "t de Student"}, selected="t"),
            botones("cor"),
        ),
        ui.output_ui("cor_estado"),
        tarjeta("Correlación en el tiempo", ui.input_select("cor_par", None, {}, width="100%"), ui.output_ui("cor_grafico"),
                clave="dcc", sub="Elige un par. La línea punteada es la correlación de toda la muestra."),
        ui.layout_columns(
            tarjeta("Matriz en una fecha",
                    ui.layout_columns(ui.input_select("cor_metodo_mapa", None, {}),
                                      ui.input_date("cor_fecha", None, value=HOY, format="dd-mm-yyyy", language="es"),
                                      col_widths=(6, 6)),
                    ui.output_ui("cor_mapa")),
            tarjeta("Lectura", ui.output_ui("cor_lectura")),
            col_widths=(7, 5),
        ),
        tarjeta("Último dato y promedio por método", ui.output_ui("cor_tabla")),
        ui.layout_columns(
            tarjeta("Efecto de alinear las fechas", ui.output_ui("cor_alineacion"), clave="alineacion",
                    sub="Correlación de toda la muestra con las fechas tal como se publican y alineadas."),
            tarjeta("Parámetros", ui.output_ui("cor_tabla_parametros"), sub="DCC y GARCH de cada serie."),
            col_widths=(6, 6),
        ),
    ),
    value="correlacion",
)

# --- VaR --------------------------------------------------------------------------------------------

pagina_var = ui.nav_panel(
    "VaR",
    encabezado("VaR y backtesting", "El riesgo de una cartera lineal con siete métodos, pronosticado fuera de muestra y "
                                    "evaluado con Kupiec, Christoffersen, el semáforo de Basilea y el ES.", "var_riesgo"),
    ui.layout_sidebar(
        barra(
            selector_series("var_series", "Factores de riesgo", ["dolar", "spc_10a", "ust_10a"], maximo=6),
            ui.output_ui("var_exposiciones"),
            ui.input_checkbox("var_alinear", ui.span("Alinear al día de mercado ", ayuda("alineacion")), True),
            ui.input_date_range("var_rango", "Datos", start="2012-01-01", end=HOY, min="1990-01-01", max=HOY,
                                format="dd-mm-yyyy", language="es", separator=" a "),
            ui.hr(),
            ui.input_checkbox_group("var_metodos", "Métodos", riesgo.METODOS, selected=["hs", "ewma", "fhs", "dcc"]),
            ui.input_select("var_nivel", "Nivel", NIVELES_VAR, selected="0.99"),
            ui.input_date("var_inicio", "Inicio de la prueba", value="2015-01-01", format="dd-mm-yyyy", language="es"),
            ui.input_numeric("var_ventana", "Ventana histórica, días", 250, min=60, max=2000, step=10),
            ui.input_slider("var_lambda", "λ de la EWMA", 0.80, 0.995, 0.94, step=0.005),
            ui.input_select("var_cada", "Reestimación de los GARCH", REESTIMACION, selected="A"),
            botones("var"),
        ),
        ui.output_ui("var_estado"),
        tarjeta("Backtesting", ui.output_ui("var_tabla"), clave="kupiec",
                sub="En verde, p-valores bajo 5%: el método falla la prueba. Z2 positivo: el ES subestima la cola."),
        tarjeta("Resultado diario y VaR", ui.input_selectize("var_metodos_grafico", None, {}, multiple=True, width="100%",
                                                             options={"maxItems": 3}),
                ui.output_ui("var_grafico"), clave="excepcion",
                sub="Columnas: resultado del día. Líneas: −VaR pronosticado el día anterior. Puntos: excepciones."),
        ui.layout_columns(
            tarjeta("Excepciones en 250 días", ui.output_ui("var_semaforo"), clave="semaforo"),
            tarjeta("Lectura", ui.output_ui("var_lectura")),
            col_widths=(7, 5),
        ),
        tarjeta("Riesgo de cada factor y diversificación", ui.output_ui("var_contribuciones"),
                sub="Desviación diaria del resultado de cada factor solo y de la cartera, en toda la muestra."),
    ),
    value="var",
)

# --- VAR estructural --------------------------------------------------------------------------------

pagina_svar = ui.nav_panel(
    "VAR estructural",
    encabezado("VAR estructural", "Transmisión de shocks entre tasas, monedas, actividad y banca: respuestas al impulso, "
                                  "descomposición de varianza e histórica.", "svar"),
    ui.layout_sidebar(
        barra(
            selector_series("svar_series", ui.span("Variables, en orden recursivo ", ayuda("cholesky")),
                            SVAR_ORDEN, maximo=7),
            ui.p("El orden de selección es el orden de la identificación recursiva: las primeras son las más exógenas. "
                 "Para mover una variable al final, quítala y vuelve a agregarla.", class_="lb-nota-barra"),
            bloque_datos("svar", "M", "niveles", "2010-01-01", alinear=False),
            ui.hr(),
            ui.layout_columns(ui.input_numeric("svar_rezagos", ui.span("Rezagos ", ayuda("rezagos")), 2, min=1, max=24),
                              ui.input_select("svar_tendencia", "Determinísticos", {"c": "Constante",
                                                                                     "ct": "Constante y tendencia",
                                                                                     "n": "Ninguno"}, selected="ct"),
                              col_widths=(5, 7)),
            segmentado("svar_esquema", {"cholesky": "Recursiva", "signos": "Signos"}, "cholesky", "Identificación"),
            ui.input_select("svar_choque", "Shock de", {}),
            ui.panel_conditional("input.svar_esquema === 'signos'",
                                 ui.output_ui("svar_signos"),
                                 ui.input_numeric("svar_h_signos", "Signos durante los primeros períodos", 2, min=0,
                                                  max=12),
                                 ui.input_selectize("svar_bloque", "Bloque que se rota", {}, multiple=True,
                                                    width="100%")),
            ui.layout_columns(ui.input_select("svar_norm", "Normalizar en", {}),
                              ui.input_numeric("svar_tamano", "Tamaño", 25, step=5), col_widths=(7, 5)),
            ui.p("El tamaño está en la unidad de la variable: puntos base en tasas y % en precios. Vacío: una desviación.",
                 class_="lb-nota-barra"),
            ui.layout_columns(ui.input_numeric("svar_horizonte", "Horizonte", 36, min=4, max=120),
                              ui.input_select("svar_repeticiones", "Bootstrap", {"0": "Sin bandas", "100": "100",
                                                                                 "200": "200", "500": "500"},
                                              selected="200"), col_widths=(6, 6)),
            ui.input_select("svar_confianza", "Bandas", CONFIANZAS, selected="0.68"),
            botones("svar"),
        ),
        ui.output_ui("svar_estado"),
        ui.output_ui("svar_kpis"),
        tarjeta("Respuestas al impulso", ui.input_checkbox("svar_acumular", "Acumular las respuestas de variables en "
                                                                            "cambios", False),
                ui.output_ui("svar_irf"), clave="irf", sub=ui.output_text("svar_irf_sub", inline=True)),
        ui.layout_columns(
            tarjeta("Lectura", ui.output_ui("svar_lectura")),
            tarjeta("Descomposición de varianza", ui.input_select("svar_fevd_var", None, {}, width="100%"),
                    ui.output_ui("svar_fevd"), clave="fevd"),
            col_widths=(5, 7),
        ),
        tarjeta("Descomposición histórica", ui.input_select("svar_hd_var", None, {}, width="320px"),
                ui.output_ui("svar_hd"), clave="historica",
                sub="Desvío de la variable respecto de su trayectoria base, repartido entre los shocks."),
        ui.layout_columns(
            tarjeta("Selección de rezagos", ui.output_ui("svar_rezagos_tabla"), clave="aic"),
            tarjeta("Diagnóstico", ui.output_ui("svar_diagnostico"), clave="estabilidad"),
            col_widths=(6, 6),
        ),
        tarjeta("Causalidad de Granger", ui.output_ui("svar_granger"), clave="granger",
                sub="p-valor de que la variable de la columna no ayuda a pronosticar a la de la fila."),
    ),
    value="svar",
)

# --- Cointegración ------------------------------------------------------------------------------------

pagina_coint = ui.nav_panel(
    "Cointegración",
    encabezado("Cointegración y VECM", "Relaciones de largo plazo, velocidades de ajuste, tendencias comunes y pronóstico "
                                       "contra el VAR en diferencias y la caminata aleatoria.", "johansen"),
    ui.layout_sidebar(
        barra(
            selector_series("coi_series", "Variables", ["tpm", "spc_2a", "spc_10a"], maximo=6),
            bloque_datos("coi", "M", "nivel", "2010-01-01", alinear=False),
            ui.hr(),
            ui.input_numeric("coi_k", "Rezagos de las diferencias", 1, min=0, max=12),
            ui.input_checkbox("coi_propia", "Simular valores críticos para esta muestra", True),
            ui.input_select("coi_r", ui.span("Rango ", ayuda("rango")), {"auto": "Sugerido por la traza", "0": "0",
                                                                           "1": "1", "2": "2", "3": "3", "4": "4",
                                                                           "5": "5"}),
            ui.input_date("coi_inicio", "Inicio del pronóstico", value="2016-01-01", format="dd-mm-yyyy", language="es"),
            ui.input_select("coi_horizonte", "Horizonte del pronóstico", {"1": "1", "3": "3", "6": "6", "12": "12"},
                            selected="12"),
            botones("coi"),
        ),
        ui.output_ui("coi_estado"),
        ui.layout_columns(
            tarjeta("Prueba de la traza", ui.output_ui("coi_traza"), clave="rango",
                    sub="Secuencial: el rango es el primero que no se rechaza al 5%. Constante restringida."),
            tarjeta("Lectura", ui.output_ui("coi_lectura")),
            col_widths=(7, 5),
        ),
        ui.layout_columns(
            tarjeta("Relaciones de largo plazo (β)", ui.output_ui("coi_beta"), clave="beta",
                    sub="Normalizadas: identidad en las primeras variables. Cada columna iguala a cero en equilibrio."),
            tarjeta("Velocidades de ajuste (α)", ui.output_ui("coi_alfa"), clave="alfa"),
            col_widths=(5, 7),
        ),
        tarjeta("Desequilibrios", ui.output_ui("coi_desequilibrios"),
                sub="β' y + c: distancia de cada relación a su equilibrio."),
        ui.layout_columns(
            tarjeta("Tendencias comunes", ui.output_ui("coi_tendencias"), clave="tendencia_comun"),
            tarjeta("Pronóstico fuera de muestra", ui.output_ui("coi_pronostico"), clave="dm",
                    sub="Raíz del error cuadrático medio y Diebold-Mariano del VECM contra cada rival."),
            col_widths=(4, 8),
        ),
    ),
    value="cointegracion",
)

# --- Guía ----------------------------------------------------------------------------------------------


def _cobertura_html() -> str:
    filas = []
    for fuente, descripcion in [("Banco Central de Chile", "Tasas, swaps, bonos, monedas, materias primas, Imacec, IPC, "
                                                           "empleo, expectativas y estados financieros por banco."),
                                ("CMF, base BEST", "Solvencia de Basilea III, morosidad, cartera deteriorada, "
                                                   "provisiones y liquidez por banco."),
                                ("FRED", "Tesoro de EE.UU., VIX y dólar global.")]:
        filas.append(f"<tr><td class='lb-nombre'><b>{fuente}</b></td><td>{descripcion}</td></tr>")
    return f"<table class='lb-tabla'><tbody>{''.join(filas)}</tbody></table>"


pagina_guia = ui.nav_panel(
    "Guía",
    encabezado("Guía", "Cómo usar el laboratorio, qué hace cada modelo, con qué datos y con qué límites."),
    ui.div(
        *[ui.div(ui.span(str(k + 1), class_="lb-paso-n"), ui.h3(t), ui.p(d), class_="lb-paso") for k, (t, d) in enumerate([
            ("Elige y diagnostica", "En Datos, elige series, frecuencia y transformación. Mira raíz unitaria, "
                                    "autocorrelación de los cuadrados y desfases antes de estimar."),
            ("Estima", "Cada sección tiene su barra de especificación y un botón Estimar. La estimación corre en "
                       "segundo plano; la primera vez que abres una sección se estima sola con valores de ejemplo."),
            ("Lee y contrasta", "Cada resultado trae una lectura automática y sus pruebas. Cambia un supuesto, como el "
                                "orden del VAR o la distribución del GARCH, y mira qué conclusiones sobreviven."),
            ("Reproduce", "Ver código entrega el Python que repite la estimación; Excel descarga las tablas."),
        ])],
        class_="lb-pasos",
    ),
    tarjeta("Modelos", ui.HTML("".join(vistas.ficha(k) for k in textos.FICHAS)), clase="lb-fichas"),
    tarjeta("Glosario",
            ui.HTML('<input type="search" class="lb-buscador" placeholder="Busca un término, por ejemplo persistencia" '
                    'oninput="LB.filtrarGlosario(this.value)" aria-label="Buscar en el glosario">'),
            ui.HTML(vistas.glosario())),
    ui.layout_columns(
        tarjeta("Fuentes", ui.HTML(_cobertura_html()), ui.output_ui("guia_actualizacion")),
        tarjeta("Validación",
                ui.div(ui.p("Las piezas de econometría vienen del paquete cuantbanca de finanzas-cuantitativas-banca, "
                            "validadas contra statsmodels, arch y tablas publicadas. El laboratorio agrega pruebas que "
                            "reproducen sus resultados con estos mismos datos:"),
                       ui.tags.ul(ui.tags.li("VaR al 99% desde 2015: 37 excepciones del DCC-GARCH, 49 de la simulación "
                                             "histórica y 48 de la EWMA, frente a 29 esperadas. La pestaña VaR, con "
                                             "los valores por defecto, muestra 36 del DCC-GARCH: el notebook arma la "
                                             "muestra junto con el cobre, que no está en la cartera pero cambia "
                                             "levemente la estimación de los GARCH."),
                                  ui.tags.li("VAR estructural: un alza de 25 pb de la TPM sube el swap a 2 años 11 pb en "
                                             "el mes y 27 pb en tres meses; el Tesoro explica 40% de la sorpresa del "
                                             "swap a 10 años."),
                                  ui.tags.li("VECM: el swap a 10 años sube 0,43 puntos por punto de TPM en el largo "
                                             "plazo, y la hipótesis de expectativas se rechaza al 5%.")),
                       ui.p("No es asesoría financiera. Los resultados dependen de los supuestos de cada modelo."),
                       class_="lb-texto")),
        col_widths=(6, 6),
    ),
    value="guia",
)

app_ui = ui.page_navbar(
    pagina_datos,
    pagina_volatilidad,
    pagina_correlacion,
    pagina_var,
    pagina_svar,
    pagina_coint,
    pagina_guia,
    ui.nav_spacer(),
    ui.nav_control(ui.input_dark_mode(id="modo")),
    id="pagina",
    title=MARCA,
    window_title="Laboratorio econométrico Chile",
    header=CABEZA,
    footer=ui.div(ui.span(f"Datos hasta el {fecha_corta(METADATOS['ultimo_dia'])}." if METADATOS.get("ultimo_dia") else ""),
                  ui.span("Fuentes: Banco Central de Chile, CMF y FRED."),
                  ui.span("Modelos: arch, statsmodels y cuantbanca. Gráficos: Highcharts."),
                  ui.span("No es asesoría financiera."), class_="lb-pie"),
    lang="es",
    fillable=False,
)


# --- Utilidades del servidor ----------------------------------------------------------------------------


def _ejecutar(funcion, *argumentos):
    """Corre una estimación y devuelve el error como texto, para mostrarlo en la página."""
    try:
        return funcion(*argumentos)
    except Exception as error:  # noqa: BLE001 - cualquier falla del modelo se informa en la página
        return {"error": f"{error}" if isinstance(error, ValueError) else f"{type(error).__name__}: {error}"}


def estado(tarea, mensaje_inicial: str, mensaje_ocupado: str = "Estimando…"):
    situacion = tarea.status()
    if situacion == "running":
        return ui.div(ui.span(class_="lb-girando", aria_hidden="true"), mensaje_ocupado, class_="lb-estado")
    if situacion == "initial":
        return ui.div(mensaje_inicial, class_="lb-estado")
    if situacion == "error":
        return ui.HTML(vistas.alertas([("alto", "La estimación falló. Revisa la especificación.")]))
    r = tarea.result()
    if isinstance(r, dict) and r.get("error"):
        return ui.HTML(vistas.alertas([("alto", r["error"])]))
    return ui.HTML(vistas.alertas(r.get("alertas", []) if isinstance(r, dict) else []))


def resultado(tarea) -> dict:
    req(tarea.status() == "success")
    r = tarea.result()
    req(isinstance(r, dict) and not r.get("error"))
    return r


def mostrar_codigo(titulo: str, texto: str):
    ui.modal_show(ui.modal(
        ui.tags.pre(ui.tags.code(texto), id="lb-codigo-texto", class_="lb-codigo"),
        ui.tags.button("Copiar", type="button", class_="btn btn-lb", onclick="LB.copiar('lb-codigo-texto', this)"),
        title=titulo, easy_close=True, size="l", footer=None))


def tabla_ui(df, **opciones):
    return ui.HTML(vistas.tabla(df, **opciones))


def sin_datos(texto: str = "Sin resultados todavía."):
    return ui.div(texto, class_="lb-vacio")


# --- Servidor -------------------------------------------------------------------------------------------------


def server(input, output, session):
    extras = reactive.value({})  # id -> (Serie, pd.Series): series del explorador, de bancos y de CSV
    visitadas: set[str] = set()

    SELECTORES = {"dat_series": True, "vol_serie": False, "cor_series": True, "var_series": True,
                  "svar_series": True, "coi_series": True}

    def opciones_actuales() -> dict:
        series = [*catalogo.SERIES, *[s for s, _ in extras.get().values()]]
        return catalogo.opciones(series)

    @reactive.effect
    def _orden_inicial():
        # Selectize muestra la selección inicial en el orden del catálogo; en el VAR el orden es el supuesto de
        # identificación, así que se fija explícitamente al abrir la sesión.
        ui.update_selectize("svar_series", selected=SVAR_ORDEN)

    @reactive.effect
    @reactive.event(extras, ignore_init=True)
    def _actualizar_selectores():
        opciones = opciones_actuales()
        for id_ in SELECTORES:
            with reactive.isolate():
                actual = input[id_]()
            ui.update_selectize(id_, choices=opciones, selected=actual)

    def ex() -> dict:
        with reactive.isolate():
            return dict(extras.get())

    def rango(prefijo: str):
        desde, hasta = input[f"{prefijo}_rango"]()
        return desde, hasta

    # Fichas de los modelos
    for clave in ("garch", "dcc", "var_riesgo", "svar", "johansen"):
        def _crear(clave=clave):
            @reactive.effect
            @reactive.event(input[f"ficha_{clave}"])
            def _():
                extra = {"garch": ["ewma", "garch", "gjr", "egarch", "qlike"], "dcc": ["dcc"],
                         "var_riesgo": ["var_riesgo", "kupiec", "z2"], "svar": ["svar", "signos", "fevd"],
                         "johansen": ["johansen"]}[clave]
                ui.modal_show(ui.modal(ui.HTML("".join(vistas.ficha(k) for k in extra)), title="Cómo funciona",
                                       easy_close=True, size="l", footer=None))
        _crear()

    # ======================== Datos: series y diagnóstico ========================

    @reactive.calc
    def dat_tabla() -> pd.DataFrame:
        ids = list(input.dat_series())
        req(ids)
        desde, hasta = rango("dat")
        e = dict(extras.get())
        transformaciones = datos.transformaciones_modo(ids, input.dat_modo(), e)
        try:
            return datos.preparar(ids, input.dat_frecuencia(), transformaciones, desde, hasta, input.dat_alinear(),
                                  input.dat_agregacion(), e)
        except (ValueError, KeyError) as error:
            ui.notification_show(str(error), type="warning", duration=6)
            req(False)

    @reactive.effect
    def _acf_opciones():
        ids = list(input.dat_series())
        e = ex()
        ui.update_select("dat_acf_serie", choices={i: datos.meta(i, e).nombre for i in ids},
                         selected=ids[0] if ids else None)

    @render.text
    def dat_sub():
        t = dat_tabla()
        return (f"{num(len(t), 0)} períodos en común, del {fecha_corta(t.index[0])} al {fecha_corta(t.index[-1])}. "
                f"{datos.MODOS[input.dat_modo()]}.")

    @render.ui
    def dat_alertas():
        t = dat_tabla()
        e = ex()
        avisos = []
        for c in t.columns:
            s = datos.meta(c, e)
            if s.nota:
                avisos.append(("medio", f"{s.nombre}: {s.nota}"))
        if input.dat_modo() == "cambios":
            for c in t.columns:
                avisos += dg.alertas(t[c], "volatilidad", input.dat_frecuencia(), datos.meta(c, e).nombre)
        return ui.HTML(vistas.alertas(avisos[:6]))

    @render.ui
    def dat_grafico():
        t = dat_tabla()
        e = ex()
        transformaciones = datos.transformaciones_modo(list(t.columns), input.dat_modo(), e)
        series = [{"name": datos.etiqueta(c, transformaciones[c], e), "data": hc.puntos(t[c])} for c in t.columns]
        unidades = {datos.unidad_transformada(datos.meta(c, e), transformaciones[c]) for c in t.columns}
        sufijo = unidades.pop() if len(unidades) == 1 else ""
        opciones = hc.historia(series, sufijo=f" {sufijo}" if sufijo in ("pb", "pp") else sufijo, decimales=2,
                               rango="Todo" if input.dat_frecuencia() != "D" else "5A")
        return hc.grafico(opciones, alto=380, tipo="stock")

    @render.ui
    def dat_estadisticos():
        t = dat_tabla()
        e = ex()
        tabla = dg.estadisticos(t).drop(columns=["desde", "hasta"])
        tabla.index = [datos.meta(c, e).nombre for c in tabla.index]
        return tabla_ui(tabla, decimales={"datos": 0}, titulo_indice="Serie")

    @render.ui
    def dat_raiz():
        t = dat_tabla()
        e = ex()
        tabla = dg.raiz_unitaria(t)
        tabla.index = [datos.meta(c, e).nombre for c in tabla.index]
        return tabla_ui(tabla, titulo_indice="Serie")

    @render.ui
    def dat_acf():
        t = dat_tabla()
        serie = input.dat_acf_serie()
        req(serie in t.columns)
        a = dg.autocorrelaciones(t[serie], 20)
        tipo = input.dat_acf_tipo()
        return hc.grafico(hc.correlograma(list(a.index), a[tipo].tolist(), float(a["banda"].iloc[0]), tipo), alto=260)

    @render.ui
    def dat_pruebas():
        t = dat_tabla()
        serie = input.dat_acf_serie()
        req(serie in t.columns)
        x = t[serie]
        lb = dg.ljung_box(x)
        lb.index = [f"Ljung-Box, {r} rezagos" for r in lb.index]
        try:
            lm = dg.arch_lm(x)
            lb.loc["ARCH-LM, 5 rezagos"] = [np.nan, lm["p-valor"]]
        except (ValueError, np.linalg.LinAlgError):
            pass
        return tabla_ui(lb, titulo_indice="Prueba")

    @render.ui
    def dat_mapa():
        t = dat_tabla()
        req(t.shape[1] > 1)
        e = ex()
        return hc.grafico(hc.mapa_correlacion([datos.meta(c, e).nombre for c in t.columns], t.corr().to_numpy()),
                          alto=80 + 52 * t.shape[1])

    @render.ui
    def dat_cruzadas():
        ids = list(input.dat_series())
        req(len(ids) > 1)
        desde, hasta = rango("dat")
        e = ex()
        transformaciones = datos.transformaciones_modo(ids[:2], "cambios", e)
        try:
            publicadas = datos.preparar(ids[:2], input.dat_frecuencia(), transformaciones, desde, hasta, False,
                                        input.dat_agregacion(), e)
        except ValueError:
            req(False)
        cruzadas = dg.correlaciones_cruzadas(publicadas[ids[0]], publicadas[ids[1]])
        nombres = [datos.meta(i, e).nombre for i in ids[:2]]
        opciones = hc.barras_cambio([f"k = {k:+d}" for k in cruzadas.index], cruzadas.tolist(), horizontal=False,
                                    formato="fn:num2", unidad="", decimales=3, nombre="Correlación")
        opciones["yAxis"]["labels"] = {"format": "{value:.2f}"}
        maximo = int(cruzadas.abs().idxmax())
        return ui.TagList(hc.grafico(opciones, alto=250),
                          ui.p(f"{nombres[0]} en t con {nombres[1]} en t + k, en cambios. Máximo en k = {maximo:+d}.",
                               class_="lb-leyenda"))

    @render.download_button(filename=lambda: f"datos_laboratorio_{HOY:%Y%m%d}.csv")
    def dat_csv():
        yield dat_tabla().to_csv(sep=";", decimal=",", float_format="%.8g").encode("utf-8-sig")

    # ======================== Datos: bancos ========================

    @reactive.calc
    def ban_tabla_datos() -> pd.DataFrame:
        variable = input.ban_variable()
        entidades = list(input.ban_entidades())
        req(variable, entidades)
        columnas = {}
        for entidad in entidades:
            serie = datos.serie_bancaria(variable, entidad)
            if len(serie):
                columnas[bancos.NOMBRE_ENTIDAD.get(entidad, entidad)] = serie
        req(columnas)
        return pd.DataFrame(columnas)

    @render.text
    def ban_sub():
        v = bancos.VARIABLES[input.ban_variable()]
        return f"{v.nombre}. Fuente: {v.fuente}. {v.nota}"

    @render.ui
    def ban_grafico():
        t = ban_tabla_datos()
        v = bancos.VARIABLES[input.ban_variable()]
        sufijo = "%" if v.unidad == "pct" else ""
        series = [{"name": c, "data": hc.puntos(t[c])} for c in t.columns]
        return hc.grafico(hc.historia(series, sufijo=sufijo, decimales=2, rango="Todo"), alto=400, tipo="stock")

    @render.ui
    def ban_tabla():
        t = ban_tabla_datos()
        ultimo = pd.DataFrame({"último dato": t.ffill().iloc[-1], "fecha": [t[c].last_valid_index() for c in t.columns],
                               "promedio 12 meses": t.ffill().iloc[-12:].mean(),
                               "cambio en 12 meses": t.ffill().iloc[-1] - t.ffill().iloc[-13] if len(t) > 12 else np.nan})
        return tabla_ui(ultimo, decimales=2, titulo_indice="Entidad")

    @reactive.effect
    @reactive.event(input.ban_agregar)
    def _agregar_bancos():
        variable = input.ban_variable()
        nuevas = dict(extras.get())
        agregadas = 0
        for entidad in input.ban_entidades():
            if entidad == bancos.SISTEMA:
                continue  # el total del sistema ya está en el catálogo
            s = bancos.serie_bancaria(variable, entidad)
            serie = datos.serie_bancaria(variable, entidad)
            if len(serie):
                nuevas[s.id] = (s, serie)
                agregadas += 1
        extras.set(nuevas)
        ui.notification_show(f"Se agregaron {agregadas} series. El sistema bancario ya está en el catálogo."
                             if agregadas else "El sistema bancario ya está en el catálogo: elige uno o más bancos.",
                             type="message", duration=5)

    # ======================== Datos: explorador ========================

    @reactive.effect
    def _entidades_cmf():
        ui.update_select("exp_entidad", choices={"": "Todas", **{e: e for e in explorador.entidades_cmf()}},
                         selected="Bancos" if "Bancos" in explorador.entidades_cmf() else "")

    @reactive.calc
    def exp_busqueda() -> pd.DataFrame:
        texto = input.exp_texto()
        fuente = input.exp_fuente()
        tabla = explorador.buscar(texto or "", fuente, input.exp_frecuencia() or None if fuente == "BCCh" else None,
                                  input.exp_entidad() or None if fuente == "CMF" else None)
        return tabla

    @render.text
    def exp_sub():
        n = len(exp_busqueda())
        total = len(explorador.catalogo_bcch()) if input.exp_fuente() == "BCCh" else len(explorador.catalogo_cmf())
        return (f"{n} resultados de {total:,} series del catálogo".replace(",", ".") +
                (" (se muestran los primeros 150)." if n >= 150 else ". Elige una fila."))

    @render.data_frame
    def exp_resultados():
        t = exp_busqueda()
        columnas = ["codigo", "nombre", "frecuencia", "desde", "hasta"] if input.exp_fuente() == "BCCh" else \
            ["codigo", "nombre", "cuadro", "entidad"]
        return render.DataGrid(t[[c for c in columnas if c in t]].reset_index(drop=True), selection_mode="row",
                               height="380px", width="100%", summary="Filas {start} a {end} de {total}")

    @reactive.calc
    def exp_elegida() -> dict | None:
        filas = exp_resultados.cell_selection().get("rows", ())
        if not filas:
            return None
        t = exp_busqueda().reset_index(drop=True)
        if filas[0] >= len(t):
            return None
        return t.iloc[filas[0]].to_dict()

    @reactive.effect
    def _unidad_sugerida():
        fila = exp_elegida()
        if fila:
            unidad = explorador.inferir_unidad(str(fila.get("nombre", "")), pd.Series([1.0]))
            ui.update_select("exp_unidad", selected=unidad)

    @render.ui
    def exp_detalle():
        fila = exp_elegida()
        if not fila:
            return sin_datos("Elige una serie en la tabla de resultados.")
        campo = lambda clave: html.escape(str(fila.get(clave, "")))  # noqa: E731 - catálogos externos
        partes = [f"<b>{campo('nombre')}</b>", f"<code>{campo('codigo')}</code>"]
        if input.exp_fuente() == "CMF":
            desde = input.exp_desde() or date(2018, 1, 1)
            n = explorador.consultas_necesarias(desde, HOY)
            partes.append(f"Cuadro: {campo('cuadro')}. Descargarla desde {fecha_corta(desde)} usa <b>{n}</b> "
                          f"consultas; hoy van {explorador.consultas_cmf_hoy()} de {explorador.CUOTA_CMF}.")
        else:
            partes.append(f"Frecuencia {html.escape(str(FRECUENCIAS.get(fila.get('frecuencia'), fila.get('frecuencia'))))}, "
                          f"desde {campo('desde')} hasta {campo('hasta')}. Hoy van "
                          f"{explorador.consultas_hoy('BCCh')} de {explorador.CUOTA_BCCH} descargas del Banco Central "
                          "en este servidor.")
        return ui.HTML("<div class='lb-texto'>" + "<br>".join(partes) + "</div>")

    @render.ui
    def exp_claves():
        claves = explorador.claves_disponibles()
        texto = []
        for fuente, nombre, variable in (("BCCh", "Banco Central", "BCCH_TOKEN"), ("CMF", "CMF", "CMF_API_KEY")):
            texto.append(f"<li>{nombre}: {'disponible' if claves[fuente] else f'sin clave ({variable})'}</li>")
        return ui.HTML("<div class='lb-nota-barra'>Descargas a pedido:<ul>" + "".join(texto) + "</ul>Sin clave, el "
                       "buscador funciona, pero la serie no se puede descargar. Las descargas usan las claves del "
                       f"servidor, con topes diarios compartidos: {explorador.CUOTA_BCCH} del Banco Central y "
                       f"{explorador.CUOTA_CMF} consultas a la CMF.</div>")

    @ui.bind_task_button(button_id="exp_agregar")
    @reactive.extended_task
    async def tarea_explorador(fuente: str, fila: dict, unidad: str, desde: date):
        def trabajo():
            codigo_serie = str(fila["codigo"])
            if fuente == "BCCh":
                serie = explorador.descargar_bcch(codigo_serie, desde)
            else:
                serie = explorador.descargar_cmf(codigo_serie, desde)
            frecuencia = explorador.inferir_frecuencia(serie)
            id_ = explorador.id_seguro(fuente.lower(), codigo_serie)
            meta = explorador.serie_de_sesion(id_, str(fila.get("nombre", codigo_serie))[:90], fuente, codigo_serie,
                                              unidad, frecuencia)
            return {"id": id_, "meta": meta, "serie": serie}
        return await asyncio.to_thread(_ejecutar, trabajo)

    @reactive.effect
    @reactive.event(input.exp_agregar)
    def _lanzar_explorador():
        fila = exp_elegida()
        if not fila:
            ui.notification_show("Primero elige una serie en la tabla.", type="warning")
            return
        tarea_explorador.invoke(input.exp_fuente(), fila, input.exp_unidad(), input.exp_desde() or date(2018, 1, 1))

    @reactive.effect
    def _recibir_explorador():
        req(tarea_explorador.status() == "success")
        r = tarea_explorador.result()
        if r.get("error"):
            return
        with reactive.isolate():
            nuevas = dict(extras.get())
        nuevas[r["id"]] = (r["meta"], r["serie"])
        extras.set(nuevas)
        ui.notification_show(f"Se agregó «{r['meta'].nombre}» con {len(r['serie'])} datos.", type="message", duration=5)

    @render.ui
    def exp_estado():
        if tarea_explorador.status() == "initial":
            return None
        return estado(tarea_explorador, "", "Descargando…")

    # ======================== Datos: CSV y sesión ========================

    @reactive.calc
    def csv_datos() -> pd.DataFrame:
        archivos = input.csv_archivo()
        req(archivos)
        try:
            return explorador.leer_csv(Path(archivos[0]["datapath"]).read_bytes())
        except ValueError as error:
            ui.notification_show(str(error), type="error", duration=8)
            req(False)

    @render.ui
    def csv_vista():
        if not input.csv_archivo():
            return sin_datos("Sube un archivo para ver la vista previa.")
        t = csv_datos()
        resumen = pd.DataFrame({"datos": t.notna().sum(), "desde": [t[c].first_valid_index() for c in t],
                                "hasta": [t[c].last_valid_index() for c in t],
                                "frecuencia": [FRECUENCIAS.get(explorador.inferir_frecuencia(t[c].dropna()), "anual")
                                               for c in t]})
        return tabla_ui(resumen, titulo_indice="Columna")

    @reactive.effect
    @reactive.event(input.csv_agregar)
    def _agregar_csv():
        t = csv_datos()
        nombre_archivo = Path(input.csv_archivo()[0]["name"]).stem
        nuevas = dict(extras.get())
        for columna in t.columns:
            serie = t[columna].dropna()
            id_ = explorador.id_seguro("csv", nombre_archivo, columna)
            meta = explorador.serie_de_sesion(id_, f"{columna} ({nombre_archivo})", "CSV", str(columna),
                                              input.csv_unidad(), explorador.inferir_frecuencia(serie))
            nuevas[id_] = (meta, serie)
        extras.set(nuevas)
        ui.notification_show(f"Se agregaron {t.shape[1]} series del archivo.", type="message")

    @render.ui
    def ses_tabla():
        e = extras.get()
        if not e:
            return sin_datos("Todavía no agregas series. Usa Bancos, el explorador o Subir CSV.")
        filas = {s.nombre: {"fuente": s.fuente, "código": s.codigo, "frecuencia": FRECUENCIAS.get(s.frecuencia, s.frecuencia),
                            "unidad": catalogo.UNIDADES.get(s.unidad, s.unidad), "datos": len(x),
                            "desde": x.index.min(), "hasta": x.index.max()} for s, x in e.values()}
        return tabla_ui(pd.DataFrame(filas).T, titulo_indice="Serie")

    @reactive.effect
    @reactive.event(input.ses_limpiar)
    def _limpiar():
        extras.set({})

    # ======================== Volatilidad ========================

    def vol_parametros() -> dict:
        serie = input.vol_serie()
        desde, hasta = rango("vol")
        e = ex()
        modo = input.vol_modo()
        transformacion = datos.transformaciones_modo([serie], modo, e)[serie] if serie else "dif"
        return {"serie": serie, "frecuencia": input.vol_frecuencia(), "transformacion": transformacion,
                "desde": desde, "hasta": hasta, "alinear": input.vol_alinear(), "agregacion": input.vol_agregacion(),
                "modelos": list(input.vol_modelos()), "p": int(input.vol_p() or 1), "q": int(input.vol_q() or 1),
                "dist": input.vol_dist(), "media": input.vol_media(), "lam": float(input.vol_lambda()),
                "estimar_lambda": input.vol_estimar_lambda(), "horizonte": int(input.vol_horizonte())}

    @ui.bind_task_button(button_id="vol_estimar")
    @reactive.extended_task
    async def tarea_vol(p: dict, e: dict):
        return await asyncio.to_thread(_ejecutar, tareas.volatilidad, p, e)

    def lanzar_vol():
        tarea_vol.invoke(vol_parametros(), ex())

    @reactive.effect
    @reactive.event(input.vol_estimar)
    def _():
        lanzar_vol()

    @render.ui
    def vol_estado():
        return estado(tarea_vol, "Elige una serie y presiona Estimar.")

    @reactive.effect
    def _opciones_param():
        r = resultado(tarea_vol)
        nombres = {k: a.nombre for k, a in r["ajustes"].items()}
        ui.update_select("vol_modelo_param", choices=nombres,
                         selected=next((k for k in ("gjr", "garch", "egarch", "ewma") if k in nombres), None))

    @render.ui
    def vol_kpis():
        r = resultado(tarea_vol)
        f = r["parametros"]["frecuencia"]
        mejor = r["comparacion"]["BIC"].astype(float).idxmin()
        a = next(x for x in r["ajustes"].values() if x.nombre == mejor)
        u = r["unidad"]
        nu = a.parametros["coeficiente"].get("nu", np.nan) if a.clave != "ewma" else np.nan
        return ui.HTML(vistas.kpis([
            ("Mejor modelo por BIC", mejor, f"{a.n:,} datos de {r['nombre']}".replace(",", ".")),
            ("Volatilidad actual", f"{num(datos.anualizar(float(a.sigma.iloc[-1]), f), 1)}<small>{u}</small>",
             "anualizada"),
            ("Largo plazo", f"{num(datos.anualizar(a.vol_largo_plazo, f), 1)}<small>{u}</small>", "anualizada"),
            ("Persistencia", num(a.persistencia, 3), "α + β (+ γ/2)" if a.clave != "egarch" else "β"),
            ("Vida media", num(a.vida_media, 0) if np.isfinite(a.vida_media) else "∞",
             {"D": "días", "S": "semanas", "M": "meses", "T": "trimestres"}.get(f, "períodos")),
            ("Grados de libertad ν", num(nu, 1) if np.isfinite(nu) else "–", "colas: menor es más pesada"),
        ]))

    @render.ui
    def vol_grafico():
        r = resultado(tarea_vol)
        f = r["parametros"]["frecuencia"]
        series = [{"name": a.nombre, "data": hc.puntos(datos.anualizar(a.sigma, f), 3)} for a in r["ajustes"].values()]
        series.append({"name": "|cambio| anualizado", "type": "scatter", "visible": False, "color": "@tinta-3/0.4",
                       "marker": {"radius": 1.5}, "data": hc.puntos(datos.anualizar(r["x"].abs(), f), 3)})
        return hc.grafico(hc.historia(series, sufijo=f" {r['unidad']}" if r["unidad"] in ("pb", "pp") else r["unidad"],
                                      decimales=2, rango="5A"), alto=400, tipo="stock")

    @render.ui
    def vol_comparacion():
        r = resultado(tarea_vol)
        return tabla_ui(r["comparacion"], decimales={"log-verosimilitud": 1, "parámetros": 0, "AIC": 1, "BIC": 1,
                                                     "persistencia": 4, "vida media": 0, "vol. actual anualizada": 2,
                                                     "vol. largo plazo anualizada": 2}, titulo_indice="Modelo")

    @render.ui
    def vol_lectura():
        return ui.HTML(vistas.lectura(resultado(tarea_vol)["lectura"]))

    @render.ui
    def vol_impacto():
        r = resultado(tarea_vol)
        series = [{"name": n, "data": [[round(float(a), 4), round(float(b), 4)] for a, b in zip(c["shock"], c["volatilidad"])]}
                  for n, c in r["impacto"].items()]
        u = r["unidad"]
        return hc.grafico(hc.lineas_xy(series, f"shock de hoy, {u}", sufijo=f" {u}" if u in ("pb", "pp") else u,
                                       cero=False, formato_x="{value:.1f}", encabezado="Shock {point.key:.2f}"), alto=300)

    @render.ui
    def vol_pronostico():
        r = resultado(tarea_vol)
        f = r["parametros"]["frecuencia"]
        series = [{"name": n, "data": [[int(h), round(float(datos.anualizar(v, f)), 4)] for h, v in s.items()]}
                  for n, s in r["pronosticos"].items()]
        u = r["unidad"]
        return hc.grafico(hc.lineas_xy(series, "períodos hacia adelante", sufijo=f" {u}" if u in ("pb", "pp") else u,
                                       cero=False, encabezado="h = {point.key}"), alto=300)

    @render.ui
    def vol_tabla_parametros():
        r = resultado(tarea_vol)
        clave = input.vol_modelo_param()
        req(clave in r["ajustes"])
        a = r["ajustes"][clave]
        nota = ui.p(f"Estimado sobre la serie × {num(a.escala, 0)}: α, β y γ no cambian con la escala.",
                    class_="lb-leyenda") if a.escala != 1 else None
        return ui.TagList(tabla_ui(a.parametros, decimales=4, titulo_indice="Parámetro"), nota)

    @render.ui
    def vol_residuos():
        r = resultado(tarea_vol)
        clave = input.vol_modelo_param()
        req(clave in r["ajustes"])
        return tabla_ui(vo.diagnostico_residuos(r["ajustes"][clave]), titulo_indice="Prueba")

    @render.ui
    def vol_qq():
        r = resultado(tarea_vol)
        clave = input.vol_modelo_param()
        req(clave in r["ajustes"])
        q = vo.cuantiles_qq(r["ajustes"][clave])
        return hc.grafico(hc.qq(q["teórico"].tolist(), q["empírico"].tolist()), alto=300)

    @render.download_button(filename=lambda: f"volatilidad_{HOY:%Y%m%d}.xlsx")
    def vol_excel():
        r = resultado(tarea_vol)
        hojas = {"comparación": r["comparacion"],
                 "volatilidades": pd.DataFrame({a.nombre: a.sigma for a in r["ajustes"].values()}).assign(dato=r["x"]),
                 "pronóstico": pd.DataFrame(r["pronosticos"])}
        hojas.update({f"parámetros {a.nombre}": a.parametros for a in r["ajustes"].values()})
        yield vistas.excel(hojas)

    @reactive.effect
    @reactive.event(input.vol_codigo)
    def _():
        mostrar_codigo("Código de la estimación de volatilidad", codigo.volatilidad(vol_parametros()))

    # Fuera de muestra
    @ui.bind_task_button(button_id="vof_estimar")
    @reactive.extended_task
    async def tarea_vof(p: dict, e: dict):
        return await asyncio.to_thread(_ejecutar, tareas.fuera_de_muestra, p, e)

    @reactive.effect
    @reactive.event(input.vof_estimar)
    def _():
        p = vol_parametros()
        p.update({"inicio": input.vof_inicio(), "cada": input.vof_cada()})
        if len(p["modelos"]) < 2:
            ui.notification_show("Elige al menos dos modelos en la barra lateral para compararlos.", type="warning")
            return
        tarea_vof.invoke(p, ex())

    @render.ui
    def vof_estado():
        return estado(tarea_vof, "Configura el inicio de la prueba y presiona Comparar. Tarda unos segundos por modelo.",
                      "Reestimando cada modelo en cada corte…")

    @render.ui
    def vof_tabla():
        r = resultado(tarea_vof)
        return tabla_ui(r["tabla"], decimales=4, titulo_indice="Modelo")

    @render.ui
    def vof_lectura():
        return ui.HTML(vistas.lectura(resultado(tarea_vof)["lectura"]))

    @render.ui
    def vof_grafico():
        r = resultado(tarea_vof)
        f = r["parametros"]["frecuencia"]
        sigmas = r["res"]["sigmas"]
        series = [{"name": c, "data": hc.puntos(datos.anualizar(sigmas[c], f), 3)} for c in sigmas.columns]
        series.append({"name": "|cambio| anualizado", "type": "scatter", "color": "@tinta-3/0.35", "marker": {"radius": 1.5},
                       "data": hc.puntos(datos.anualizar(r["x"].reindex(sigmas.index).abs(), f), 3)})
        return hc.grafico(hc.historia(series, sufijo="", decimales=2, rango="Todo"), alto=380, tipo="stock")

    # Simulación
    @ui.bind_task_button(button_id="sim_estimar")
    @reactive.extended_task
    async def tarea_sim(modelo, dist, parametros, n, semilla):
        return await asyncio.to_thread(_ejecutar, tareas.simulacion, modelo, dist, parametros, n, semilla)

    @reactive.effect
    @reactive.event(input.sim_estimar)
    def _():
        parametros = {"mu": 0.0, "omega": float(input.sim_omega()), "alpha[1]": float(input.sim_alpha()),
                      "gamma[1]": float(input.sim_gamma()), "beta[1]": float(input.sim_beta()), "nu": float(input.sim_nu())}
        tarea_sim.invoke(input.sim_modelo(), input.sim_dist(), parametros, int(input.sim_n()), int(input.sim_semilla()))

    @render.ui
    def sim_tabla():
        if tarea_sim.status() != "success":
            return estado(tarea_sim, "Define los parámetros y presiona Simular y estimar.", "Simulando…")
        r = tarea_sim.result()
        if r.get("error"):
            return ui.HTML(vistas.alertas([("alto", r["error"])]))
        return tabla_ui(r["tabla"], decimales=4, titulo_indice="Parámetro")

    @render.ui
    def sim_grafico():
        r = resultado(tarea_sim)
        s = r["simulado"]
        series = [{"name": "Serie simulada", "type": "column", "color": "@tinta-3/0.5", "data": hc.puntos(s["datos"])},
                  {"name": "Volatilidad verdadera", "color": "@s1", "data": hc.puntos(s["volatilidad"])}]
        opciones = hc.historia(series, sufijo="", decimales=3, rango="Todo")
        opciones["plotOptions"]["column"] = {"pointPadding": 0, "groupPadding": 0, "borderRadius": 0}
        return hc.grafico(opciones, alto=340, tipo="stock")

    # ======================== Correlación ========================

    def cor_parametros() -> dict:
        ids = list(input.cor_series())
        desde, hasta = rango("cor")
        return {"series": ids, "frecuencia": input.cor_frecuencia(),
                "transformaciones": datos.transformaciones_modo(ids, input.cor_modo(), ex()), "desde": desde,
                "hasta": hasta, "alinear": input.cor_alinear(), "agregacion": input.cor_agregacion(),
                "metodos": list(input.cor_metodos()), "ventana": int(input.cor_ventana() or 250),
                "lam": float(input.cor_lambda()), "marginal": input.cor_marginal(), "dist": input.cor_dist()}

    @ui.bind_task_button(button_id="cor_estimar")
    @reactive.extended_task
    async def tarea_cor(p: dict, e: dict):
        return await asyncio.to_thread(_ejecutar, tareas.correlacion, p, e)

    def lanzar_cor():
        tarea_cor.invoke(cor_parametros(), ex())

    @reactive.effect
    @reactive.event(input.cor_estimar)
    def _():
        lanzar_cor()

    @render.ui
    def cor_estado():
        return estado(tarea_cor, "Elige dos o más series y presiona Estimar.")

    @reactive.effect
    def _opciones_cor():
        r = resultado(tarea_cor)
        columnas = r["resultado"]["columnas"]
        pares = {f"{i}-{j}": f"{r['nombres'][columnas[i]]} con {r['nombres'][columnas[j]]}" for i, j in co.pares(columnas)}
        ui.update_select("cor_par", choices=pares, selected=next(iter(pares)))
        metodos = {m: co.METODOS[m] for m in r["resultado"]["correlaciones"]}
        ui.update_select("cor_metodo_mapa", choices=metodos, selected="dcc" if "dcc" in metodos else next(iter(metodos)))

    @render.ui
    def cor_grafico():
        r = resultado(tarea_cor)
        par = input.cor_par()
        req(par and "-" in par)
        i, j = (int(k) for k in par.split("-"))
        res = r["resultado"]
        req(i < len(res["columnas"]) and j < len(res["columnas"]))
        series = []
        colores = {"movil": "@s2", "ewma": "@tinta-3", "ccc": "@s4", "dcc": "@s1"}
        for metodo, correlaciones in res["correlaciones"].items():
            s = co.serie_par(correlaciones, res["fechas"], i, j)
            series.append({"name": co.METODOS[metodo], "data": hc.puntos(s, 4), "color": colores[metodo],
                           "lineWidth": 2.2 if metodo == "dcc" else 1.3})
        muestra = r["x"].iloc[:, i].corr(r["x"].iloc[:, j])
        opciones = hc.historia(series, sufijo="", decimales=3, rango="Todo",
                               eje={"plotLines": [{"value": muestra, "color": "@tinta-3", "dashStyle": "Dot", "width": 1.5,
                                                   "label": {"text": f"muestra {num(muestra, 2)}", "align": "left",
                                                             "style": {"color": "@tinta-3", "fontSize": "11px"}}},
                                                  {"value": 0, "color": "@eje", "width": 1}]})
        opciones["yAxis"]["labels"] = {"format": "{value:.1f}"}
        return hc.grafico(opciones, alto=380, tipo="stock")

    @render.ui
    def cor_mapa():
        r = resultado(tarea_cor)
        metodo = input.cor_metodo_mapa()
        req(metodo in r["resultado"]["correlaciones"])
        fecha, matriz = co.matriz_en(r["resultado"]["correlaciones"][metodo], r["resultado"]["fechas"],
                                     input.cor_fecha() or HOY)
        nombres = [r["nombres"][c] for c in r["resultado"]["columnas"]]
        return ui.TagList(hc.grafico(hc.mapa_correlacion(nombres, matriz), alto=90 + 55 * len(nombres)),
                          ui.p(f"{co.METODOS[metodo]} vigente el {fecha_corta(fecha)}.", class_="lb-leyenda"))

    @render.ui
    def cor_lectura():
        return ui.HTML(vistas.lectura(resultado(tarea_cor)["lectura"]))

    @render.ui
    def cor_tabla():
        return tabla_ui(resultado(tarea_cor)["tabla"], titulo_indice="Par")

    @render.ui
    def cor_alineacion():
        r = resultado(tarea_cor)
        if "alineacion" not in r:
            return sin_datos("Ninguna de las series elegidas tiene desfase de publicación, o la frecuencia no es diaria.")
        return tabla_ui(r["alineacion"], titulo_indice="Par")

    @render.ui
    def cor_tabla_parametros():
        r = resultado(tarea_cor)
        res = r["resultado"]
        partes = []
        if "dcc" in res:
            d = res["dcc"]
            partes.append(tabla_ui(pd.DataFrame({"valor": [d["a"], d["b"], d["persistencia"], d["log_verosimilitud"]]},
                                                index=["a", "b", "a + b", "log-verosimilitud"]), decimales=4,
                                   titulo_indice="DCC"))
        if "marginales" in res:
            filas = {r["nombres"][c]: {"α": a.parametros["coeficiente"].get("alpha[1]", np.nan),
                                       "β": a.parametros["coeficiente"].get("beta[1]", np.nan),
                                       "γ": a.parametros["coeficiente"].get("gamma[1]", np.nan),
                                       "ν": a.parametros["coeficiente"].get("nu", np.nan),
                                       "persistencia": a.persistencia} for c, a in res["marginales"].items()}
            partes.append(tabla_ui(pd.DataFrame(filas).T, decimales=3, titulo_indice="GARCH"))
        return ui.TagList(*partes) if partes else sin_datos("Elige CCC o DCC para ver los GARCH de cada serie.")

    @render.download_button(filename=lambda: f"correlacion_{HOY:%Y%m%d}.xlsx")
    def cor_excel():
        r = resultado(tarea_cor)
        res = r["resultado"]
        hojas = {"resumen": r["tabla"]}
        for metodo, correlaciones in res["correlaciones"].items():
            hojas[co.METODOS[metodo]] = pd.DataFrame(
                {f"{r['nombres'][res['columnas'][i]]} con {r['nombres'][res['columnas'][j]]}": correlaciones[:, i, j]
                 for i, j in co.pares(res["columnas"])}, index=res["fechas"]).dropna(how="all")
        yield vistas.excel(hojas)

    @reactive.effect
    @reactive.event(input.cor_codigo)
    def _():
        mostrar_codigo("Código de la correlación dinámica", codigo.correlacion(cor_parametros()))

    # ======================== VaR ========================

    EXPOSICIONES_EJEMPLO = {"dolar": (0.1, True), "spc_10a": (-40.0, False), "ust_10a": (-0.0425, True)}
    # Las entradas se identifican por posición; al cambiar los factores se guardan por serie para no perderlas.
    exposiciones_escritas: dict[str, tuple[float, bool]] = {}
    factores_mostrados: list[str] = []

    @render.ui
    def var_exposiciones():
        ids = list(input.var_series())
        e = ex()
        with reactive.isolate():
            for k, id_ in enumerate(factores_mostrados):
                try:
                    exposiciones_escritas[id_] = (float(input[f"var_w_{k}"]() or 0.0), bool(input[f"var_usd_{k}"]()))
                except Exception:  # noqa: BLE001 - la entrada todavía no llega del navegador
                    pass
        factores_mostrados[:] = ids
        if not ids:
            return None
        filas = []
        for k, id_ in enumerate(ids):
            s = datos.meta(id_, e)
            unidad = "pb" if s.unidad == "tasa" else ("pp" if s.unidad in ("pct", "var") else "1%")
            valor, en_dolares = exposiciones_escritas.get(id_) or EXPOSICIONES_EJEMPLO.get(id_, (1.0, False))
            filas.append(ui.div(
                ui.div(s.nombre, class_="lb-exposicion-nombre"),
                ui.layout_columns(
                    ui.input_numeric(f"var_w_{k}", f"por {unidad}", valor, step=0.01),
                    ui.input_checkbox(f"var_usd_{k}", "en US$", en_dolares), col_widths=(7, 5)),
                class_="lb-exposicion"))
        return ui.div(ui.div(ui.span("Exposiciones, millones ", ayuda("exposicion")), class_="control-label"), *filas,
                      ui.p("En US$: la sensibilidad está en millones de dólares y se convierte con el dólar del día "
                           "anterior.", class_="lb-nota-barra"))

    def var_parametros() -> dict:
        ids = list(input.var_series())
        e = ex()
        exposiciones, en_dolares = {}, {}
        for k, id_ in enumerate(ids):
            try:
                exposiciones[id_] = float(input[f"var_w_{k}"]() or 0.0)
                en_dolares[id_] = bool(input[f"var_usd_{k}"]())
            except Exception:  # noqa: BLE001 - las entradas recién creadas aún no llegan
                valor, usd = exposiciones_escritas.get(id_) or EXPOSICIONES_EJEMPLO.get(id_, (1.0, False))
                exposiciones[id_], en_dolares[id_] = valor, usd
        desde, hasta = input.var_rango()
        return {"series": ids, "transformaciones": datos.transformaciones_modo(ids, "cambios", e), "desde": desde,
                "hasta": hasta, "alinear": input.var_alinear(), "exposiciones": exposiciones, "en_dolares": en_dolares,
                "metodos": list(input.var_metodos()), "nivel": float(input.var_nivel()), "inicio": input.var_inicio(),
                "ventana": int(input.var_ventana() or 250), "lam": float(input.var_lambda()), "cada": input.var_cada(),
                "dolar": "dolar" if any(en_dolares.values()) else None}

    @ui.bind_task_button(button_id="var_estimar")
    @reactive.extended_task
    async def tarea_var(p: dict, e: dict):
        return await asyncio.to_thread(_ejecutar, tareas.var, p, e)

    def lanzar_var():
        tarea_var.invoke(var_parametros(), ex())

    @reactive.effect
    @reactive.event(input.var_estimar)
    def _():
        lanzar_var()

    @render.ui
    def var_estado():
        return estado(tarea_var, "Define la cartera y presiona Estimar.",
                      "Pronosticando el VaR de cada día con cada método; los GARCH tardan unos segundos por año…")

    @reactive.effect
    def _opciones_var_grafico():
        r = resultado(tarea_var)
        metodos = {riesgo.METODOS[m]: riesgo.METODOS[m] for m in r["res"]["pronosticos"]}
        seleccion = [m for m in ("Simulación histórica", "DCC-GARCH") if m in metodos] or list(metodos)[:2]
        ui.update_selectize("var_metodos_grafico", choices=metodos, selected=seleccion)

    @render.ui
    def var_tabla():
        r = resultado(tarea_var)
        return tabla_ui(r["tabla"], decimales={"días": 0, "excepciones": 0, "esperadas": 1, "tasa, %": 2,
                                               "excepciones último año": 0, "VaR promedio": 1, "ES promedio": 1,
                                               "pérdida media / VaR en excepciones": 2, "Z2 del ES": 3},
                        titulo_indice="Método")

    def _excepciones(r) -> dict:
        res = r["res"]
        resultado_diario = res["resultado"]
        salida = {}
        for clave, p in res["pronosticos"].items():
            datos_metodo = pd.concat([resultado_diario, p["var"]], axis=1).dropna()
            dias = datos_metodo.index[datos_metodo["resultado"] < -datos_metodo["var"]]
            salida[riesgo.METODOS[clave]] = (p["var"], resultado_diario.loc[dias])
        return salida

    @render.ui
    def var_grafico():
        r = resultado(tarea_var)
        elegidos = list(input.var_metodos_grafico())
        req(elegidos)
        excepciones = _excepciones(r)
        lineas = {m: excepciones[m][0] for m in elegidos if m in excepciones}
        dias = {m: excepciones[m][1] for m in elegidos if m in excepciones}
        return hc.grafico(hc.backtest(r["res"]["resultado"], lineas, dias), alto=420, tipo="stock")

    @render.ui
    def var_semaforo():
        r = resultado(tarea_var)
        series = []
        for k, (m, (var, dias)) in enumerate(_excepciones(r).items()):
            indicador = pd.Series(0.0, index=r["res"]["resultado"].index)
            indicador.loc[dias.index] = 1.0
            conteo = indicador.where(var.reindex(indicador.index).notna()).rolling(250).sum()
            series.append({"name": m, "data": hc.puntos(conteo, 0), "step": "left", "color": hc.PALETA[k % 8]})
        opciones = hc.historia(series, sufijo="", decimales=0, rango="Todo", navegador=False)
        nivel = r["parametros"]["nivel"]
        if abs(nivel - 0.99) < 1e-9:
            opciones["yAxis"]["plotBands"] = [{"from": 0, "to": 4.5, "color": "@s6/0.07"},
                                              {"from": 4.5, "to": 9.5, "color": "@s4/0.12"},
                                              {"from": 9.5, "to": 60, "color": "@baja/0.08"}]
        opciones["yAxis"]["min"] = 0
        return hc.grafico(opciones, alto=320, tipo="stock")

    @render.ui
    def var_lectura():
        return ui.HTML(vistas.lectura(resultado(tarea_var)["lectura"]))

    @render.ui
    def var_contribuciones():
        r = resultado(tarea_var)
        return tabla_ui(r["contribuciones"], decimales=2, titulo_indice="Factor",
                        resaltar_filas={"Cartera", "Suma, sin diversificar"})

    @render.download_button(filename=lambda: f"var_backtesting_{HOY:%Y%m%d}.xlsx")
    def var_excel():
        r = resultado(tarea_var)
        res = r["res"]
        pronosticos = pd.concat({riesgo.METODOS[m]: p for m, p in res["pronosticos"].items()}, axis=1)
        pronosticos.columns = [f"{a} · {b}" for a, b in pronosticos.columns]
        yield vistas.excel({"backtesting": r["tabla"], "resultado y VaR": pronosticos.assign(resultado=res["resultado"]),
                            "exposiciones": res["exposiciones"], "contribuciones": r["contribuciones"]})

    @reactive.effect
    @reactive.event(input.var_codigo)
    def _():
        mostrar_codigo("Código del backtesting del VaR", codigo.riesgo(var_parametros()))

    # ======================== VAR estructural ========================

    @reactive.effect
    def _opciones_svar():
        # Los selectores guardan el id de la serie, no su posición: así sobreviven a un cambio de orden.
        ids = list(input.svar_series())
        req(ids)
        e = ex()
        nombres = {i: datos.meta(i, e).nombre for i in ids}
        with reactive.isolate():
            anterior_choque = input.svar_choque()
            anterior_norm = input.svar_norm()
            anterior_bloque = [b for b in (input.svar_bloque() or ()) if b in nombres]
        choque = anterior_choque if anterior_choque in nombres else ("tpm" if "tpm" in nombres else ids[0])
        ui.update_select("svar_choque", choices=nombres, selected=choque)
        ui.update_select("svar_norm", choices={"": "Una desviación estándar", **nombres},
                         selected=anterior_norm if anterior_norm in nombres or anterior_norm == "" else choque)
        bloque = anterior_bloque or [i for i in ids if i in ("tpm", "spc_2a", "spc_10a", "dolar")] or ids[1:]
        ui.update_selectize("svar_bloque", choices=nombres, selected=bloque)
        for id_ in ("svar_fevd_var", "svar_hd_var"):
            ui.update_select(id_, choices=nombres, selected="spc_10a" if "spc_10a" in nombres else ids[0])

    @render.ui
    def svar_signos():
        ids = list(input.svar_series())
        e = ex()
        filas = []
        for k, id_ in enumerate(ids):
            defecto = "1" if id_ in ("tpm", "spc_2a") else "0"
            filas.append(ui.div(ui.span(datos.meta(id_, e).nombre, class_="lb-signo-nombre"),
                                ui.input_select(f"svar_signo_{k}", None, SIGNOS, selected=defecto, width="110px"),
                                class_="lb-signo"))
        return ui.div(ui.div("Respuesta exigida al shock", class_="control-label"), *filas)

    def svar_parametros() -> dict:
        ids = list(input.svar_series())
        e = ex()
        desde, hasta = rango("svar")
        signos = {}
        if input.svar_esquema() == "signos":
            for k in range(len(ids)):
                try:
                    valor = int(input[f"svar_signo_{k}"]() or 0)
                except Exception:  # noqa: BLE001 - controles aún no creados
                    valor = 0
                if valor:
                    signos[k] = valor
        transformaciones = datos.transformaciones_modo(ids, input.svar_modo(), e)
        norm = input.svar_norm()
        tamano = input.svar_tamano()
        variable_norm, tamano_modelo = None, None
        if norm in ids and tamano not in (None, ""):
            variable_norm = ids.index(norm)
            factor, _ = datos.unidad_respuesta(datos.meta(norm, e), transformaciones[norm])
            tamano_modelo = float(tamano) / factor
        choque = input.svar_choque()
        return {"series": ids, "frecuencia": input.svar_frecuencia(), "transformaciones": transformaciones,
                "desde": desde, "hasta": hasta, "alinear": input.svar_alinear(), "agregacion": input.svar_agregacion(),
                "rezagos": int(input.svar_rezagos() or 2), "tendencia": input.svar_tendencia(),
                "esquema": input.svar_esquema(), "choque": ids.index(choque) if choque in ids else 0, "signos": signos,
                "horizonte_signos": int(input.svar_h_signos() or 0),
                "bloque": [ids.index(b) for b in (input.svar_bloque() or ()) if b in ids] or None,
                "aceptadas": 1000, "variable_norm": variable_norm, "tamano": tamano_modelo,
                "tamano_mostrado": tamano, "horizonte": int(input.svar_horizonte() or 36),
                "repeticiones": int(input.svar_repeticiones()), "confianza": float(input.svar_confianza())}

    @ui.bind_task_button(button_id="svar_estimar")
    @reactive.extended_task
    async def tarea_svar(p: dict, e: dict):
        return await asyncio.to_thread(_ejecutar, tareas.var_estructural, p, e)

    def lanzar_svar():
        tarea_svar.invoke(svar_parametros(), ex())

    @reactive.effect
    @reactive.event(input.svar_estimar)
    def _():
        lanzar_svar()

    @render.ui
    def svar_estado():
        return estado(tarea_svar, "Elige las variables en orden y presiona Estimar.")

    @reactive.calc
    def svar_respuestas() -> dict:
        r = resultado(tarea_svar)
        p = r["parametros"]
        acumular = r["diferenciadas"] if input.svar_acumular() else None
        return svar.respuestas_choque(r["ident"], p["variable_norm"], p["tamano"], p["confianza"], acumular)

    @render.ui
    def svar_kpis():
        r = resultado(tarea_svar)
        res = r["res"]
        modulo = svar.raices(res)[0]
        elegidos = ", ".join(f"{k} {v}" for k, v in r["elegidos"].items())
        return ui.HTML(vistas.kpis([
            ("Períodos", f"{res.nobs}", f"{fecha_corta(r['datos'].index[0])} a {fecha_corta(r['datos'].index[-1])}"),
            ("Rezagos", f"{res.k_ar}", f"criterios: {elegidos}"),
            ("Raíz más grande", num(modulo, 3), "estable" if modulo < 1 else "inestable"),
            ("Identificación", "Recursiva" if r["ident"].esquema == "cholesky" else "Signos",
             f"{r['ident'].extra.get('aceptadas', r['parametros']['repeticiones'])} "
             + ("rotaciones" if r["ident"].esquema == "signos" else "muestras bootstrap")),
        ]))

    @render.text
    def svar_irf_sub():
        r = resultado(tarea_svar)
        p = r["parametros"]
        choque = r["nombres"][p["choque"]]
        if p["variable_norm"] is not None:
            factor, unidad = r["unidades"][p["variable_norm"]]
            tamano = f"que mueve {r['nombres'][p['variable_norm']]} en {num(p['tamano'] * factor, 1)} {unidad} en el impacto"
        else:
            tamano = "de una desviación estándar"
        banda = f" Banda del {num(100 * p['confianza'], 0)}%." if svar_respuestas()["inferior"] is not None else ""
        orden = " → ".join(r["nombres"]) if r["ident"].esquema == "cholesky" else ""
        orden = f" Orden recursivo: {orden}." if orden else ""
        return f"Shock de {choque} {tamano}.{banda}{orden} Horizonte en períodos de la frecuencia elegida."

    @render.ui
    def svar_irf():
        r = resultado(tarea_svar)
        resp = svar_respuestas()
        h = np.arange(resp["central"].shape[0])
        etiqueta = "Banda de rotaciones" if r["ident"].esquema == "signos" else "Banda bootstrap"
        graficos = []
        for i, nombre in enumerate(r["nombres"]):
            factor, unidad = r["unidades"][i]
            opciones = hc.respuesta_impulso(
                h, resp["central"][:, i] * factor,
                None if resp["inferior"] is None else resp["inferior"][:, i] * factor,
                None if resp["superior"] is None else resp["superior"][:, i] * factor,
                nombre, sufijo=f" {unidad}", decimales=2, color=hc.PALETA[0],
                mediana=None if resp["mediana"] is None or r["ident"].esquema != "signos" else resp["mediana"][:, i] * factor,
                etiqueta_banda=etiqueta)
            graficos.append(ui.div(ui.div(f"{nombre}, {unidad}", class_="lb-mini-titulo"), hc.grafico(opciones, alto=210),
                                   class_="lb-mini"))
        return ui.div(*graficos, class_="lb-rejilla")

    @render.ui
    def svar_lectura():
        r = resultado(tarea_svar)
        p = r["parametros"]
        factores = [f for f, _ in r["unidades"]]
        unidades = [u for _, u in r["unidades"]]
        variable_norm = r["nombres"][p["variable_norm"]] if p["variable_norm"] is not None else None
        tamano = p["tamano"] * r["unidades"][p["variable_norm"]][0] if p["variable_norm"] is not None else None
        unidad_tamano = r["unidades"][p["variable_norm"]][1] if p["variable_norm"] is not None else ""
        frases = textos.lectura_svar(r["nombres"], svar_respuestas(), r["nombres"][p["choque"]], variable_norm, tamano,
                                     unidades, factores, unidad_tamano=unidad_tamano)
        fevd = r["fevd"]
        h = min(24, fevd.shape[0] - 1)
        if r["ident"].esquema == "cholesky":
            i = p["choque"]
            frases.append(("Varianza", "A " + str(h) + " períodos, el shock explica " + ", ".join(
                f"{num(100 * fevd[h, j, i], 0)}% de {r['nombres'][j]}" for j in range(len(r['nombres'])) if j != i) + "."))
        return ui.HTML(vistas.lectura(frases))

    @render.ui
    def svar_fevd():
        r = resultado(tarea_svar)
        ids = r["parametros"]["series"]
        req(input.svar_fevd_var() in ids)
        variable = ids.index(input.svar_fevd_var())
        fevd = r["fevd"]
        h = list(range(fevd.shape[0]))
        nombres = svar.nombres_choques(r["nombres"], r["ident"])
        if r["ident"].esquema == "signos":
            j = r["ident"].choque
            series = [{"name": nombres[j], "data": [round(100 * float(v), 2) for v in fevd[:, variable, j]]},
                      {"name": "Resto de los shocks", "color": "@tinta-3/0.35",
                       "data": [round(100 * float(1 - v), 2) for v in fevd[:, variable, j]]}]
        else:
            series = [{"name": nombres[j], "data": [round(100 * float(v), 2) for v in fevd[:, variable, j]]}
                      for j in range(fevd.shape[2])]
        opciones = hc.apiladas([str(x) for x in h], series, tipo="area", porcentaje=True, decimales=1)
        opciones["xAxis"]["title"] = {"text": "períodos hacia adelante"}
        opciones["xAxis"]["tickInterval"] = max(1, len(h) // 8)
        return hc.grafico(opciones, alto=320)

    @render.ui
    def svar_hd():
        r = resultado(tarea_svar)
        ids = r["parametros"]["series"]
        req(input.svar_hd_var() in ids)
        variable = ids.index(input.svar_hd_var())
        tabla = svar.historica_agrupada(r["res"], r["ident"], variable, r["nombres"])
        factor, unidad = r["unidades"][variable]
        tabla = tabla * factor
        observado = tabla.pop("observado menos base")
        series = [{"name": c, "data": hc.puntos(tabla[c], 3)} for c in tabla.columns]
        opciones = hc.apiladas(None, series, tipo="column", sufijo=f" {unidad}", decimales=1, eje_tiempo=True,
                               linea={"name": "Observado menos base", "data": hc.puntos(observado, 3)})
        return hc.grafico(opciones, alto=380)

    @render.ui
    def svar_rezagos_tabla():
        r = resultado(tarea_svar)
        tabla = r["tabla_rezagos"].copy()
        return ui.TagList(tabla_ui(tabla, decimales=3, titulo_indice="Rezagos"),
                          ui.p("Elegido por cada criterio: " + ", ".join(f"{k} {v}" for k, v in r["elegidos"].items())
                               + ".", class_="lb-leyenda"))

    @render.ui
    def svar_diagnostico():
        r = resultado(tarea_svar)
        tabla = r["diagnostico"].copy()
        tabla = tabla.rename(columns={"valor": "p-valor o módulo"})
        return tabla_ui(tabla, titulo_indice="Prueba")

    @render.ui
    def svar_granger():
        r = resultado(tarea_svar)
        tabla = r["granger"].copy()
        tabla.index = r["nombres"]
        tabla.columns = [f"p-valor {n}" for n in r["nombres"]]
        return tabla_ui(tabla, titulo_indice="Causada \\ causante")

    @render.download_button(filename=lambda: f"var_estructural_{HOY:%Y%m%d}.xlsx")
    def svar_excel():
        r = resultado(tarea_svar)
        resp = svar_respuestas()
        respuestas = pd.DataFrame(resp["central"] * np.array([f for f, _ in r["unidades"]]),
                                  columns=[f"{n}, {u}" for n, (_, u) in zip(r["nombres"], r["unidades"])])
        respuestas.index.name = "período"
        yield vistas.excel({"respuestas": respuestas, "diagnóstico": r["diagnostico"], "granger": r["granger"],
                            "rezagos": r["tabla_rezagos"], "datos": r["datos"]})

    @reactive.effect
    @reactive.event(input.svar_codigo)
    def _():
        mostrar_codigo("Código del VAR estructural", codigo.svar(svar_parametros()))

    # ======================== Cointegración ========================

    def coi_parametros() -> dict:
        ids = list(input.coi_series())
        desde, hasta = rango("coi")
        return {"series": ids, "frecuencia": input.coi_frecuencia(),
                "transformaciones": datos.transformaciones_modo(ids, input.coi_modo(), ex()), "desde": desde,
                "hasta": hasta, "alinear": input.coi_alinear(), "agregacion": input.coi_agregacion(),
                "k_ar_diff": int(input.coi_k() or 0), "muestra_propia": input.coi_propia(),
                "rango_elegido": input.coi_r(), "inicio": input.coi_inicio(), "horizonte": int(input.coi_horizonte()),
                "rango": None}

    @ui.bind_task_button(button_id="coi_estimar")
    @reactive.extended_task
    async def tarea_coi(p: dict, e: dict):
        return await asyncio.to_thread(_ejecutar, tareas.cointegracion, p, e)

    def lanzar_coi():
        tarea_coi.invoke(coi_parametros(), ex())

    @reactive.effect
    @reactive.event(input.coi_estimar)
    def _():
        lanzar_coi()

    @render.ui
    def coi_estado():
        return estado(tarea_coi, "Elige las variables en nivel y presiona Estimar.")

    def _nombrar(tabla: pd.DataFrame, r) -> pd.DataFrame:
        tabla = tabla.copy()
        tabla.index = [r["nombres"].get(i, i) for i in tabla.index]
        return tabla

    @render.ui
    def coi_traza():
        r = resultado(tarea_coi)
        return ui.TagList(tabla_ui(r["tabla"], decimales={"autovalor": 3, "traza": 2, "crítico 95%": 2,
                                                          "máximo autovalor": 2}, titulo_indice="Hipótesis nula"),
                          ui.p(f"Rango sugerido: {r['sugerido']}. Rango usado: {r['rango']}. Valores críticos "
                               + ("simulados para esta muestra." if r["parametros"]["muestra_propia"] else
                                  "simulados con 500 observaciones."), class_="lb-leyenda"))

    @render.ui
    def coi_lectura():
        return ui.HTML(vistas.lectura(resultado(tarea_coi)["lectura"]))

    @render.ui
    def coi_beta():
        r = resultado(tarea_coi)
        if "beta" not in r:
            return sin_datos("Sin relaciones de largo plazo con este rango.")
        return tabla_ui(_nombrar(r["beta"], r), decimales=3, titulo_indice="Variable")

    @render.ui
    def coi_alfa():
        r = resultado(tarea_coi)
        if "alfa" not in r:
            return sin_datos("Sin relaciones de largo plazo con este rango.")
        alfa = _nombrar(r["alfa"], r)
        alfa.columns = [f"{a}, {b}" for a, b in alfa.columns]
        vidas = ", ".join(num(v, 1) for v in r["vidas"])
        return ui.TagList(tabla_ui(alfa, decimales=3, titulo_indice="Variable"),
                          ui.p(f"Vida media de los desequilibrios: {vidas} períodos. |t| > 2: corrige con significancia.",
                               class_="lb-leyenda"))

    @render.ui
    def coi_desequilibrios():
        r = resultado(tarea_coi)
        if "desequilibrios" not in r:
            return sin_datos("Sin relaciones de largo plazo con este rango.")
        d = r["desequilibrios"]
        series = [{"name": c, "data": hc.puntos(d[c], 4)} for c in d.columns]
        return hc.grafico(hc.historia(series, sufijo="", decimales=3, rango="Todo"), alto=320, tipo="stock")

    @render.ui
    def coi_tendencias():
        r = resultado(tarea_coi)
        if r.get("tendencias") is None:
            return sin_datos("Sin tendencias comunes que mostrar.")
        return tabla_ui(_nombrar(r["tendencias"], r), decimales=2, titulo_indice="Variable")

    @render.ui
    def coi_pronostico():
        r = resultado(tarea_coi)
        if "pronostico" not in r:
            return sin_datos("Sin pronóstico fuera de muestra: revisa el inicio y el horizonte.")
        f = r["pronostico"]
        rmse = _nombrar(f["rmse"], r)
        dm = f["dm"].copy()
        dm.index = [f"{r['nombres'].get(a, a)} · VECM contra {b}" for a, b in dm.index]
        return ui.TagList(tabla_ui(rmse, decimales=3, titulo_indice="Variable"),
                          tabla_ui(dm.rename(columns={"p-valor": "p-valor DM"}), decimales=3, titulo_indice="Prueba"),
                          ui.p(f"{f['origenes']} orígenes de pronóstico a {r['parametros']['horizonte']} períodos. "
                               "Diebold-Mariano negativo: el VECM tiene menor error.", class_="lb-leyenda"))

    @render.download_button(filename=lambda: f"cointegracion_{HOY:%Y%m%d}.xlsx")
    def coi_excel():
        r = resultado(tarea_coi)
        hojas = {"traza": r["tabla"], "datos": r["datos"]}
        for clave in ("beta", "alfa", "desequilibrios", "tendencias"):
            if r.get(clave) is not None:
                hojas[clave] = r[clave]
        if "pronostico" in r:
            hojas["rmse"] = r["pronostico"]["rmse"]
            hojas["diebold-mariano"] = r["pronostico"]["dm"]
        yield vistas.excel(hojas)

    @reactive.effect
    @reactive.event(input.coi_codigo)
    def _():
        p = coi_parametros()
        p["rango"] = p["rango_elegido"] if p["rango_elegido"] != "auto" else 1
        mostrar_codigo("Código de la cointegración", codigo.cointegracion(p))

    # ======================== Guía y primera visita ========================

    @render.ui
    def guia_actualizacion():
        if not METADATOS:
            return None
        return ui.p(f"Última actualización: mercado al {fecha_corta(METADATOS['ultimo_dia'])}, bancos a "
                    f"{METADATOS.get('ultimo_mes_bancos', '–')} y CMF a {METADATOS.get('ultimo_mes_cmf', '–')}. "
                    f"{METADATOS.get('series_diarias', 0)} series diarias y {METADATOS.get('series_mensuales', 0)} "
                    "mensuales, más el panel de bancos.", class_="lb-leyenda")

    LANZADORES = {"volatilidad": lanzar_vol, "correlacion": lanzar_cor, "var": lanzar_var, "svar": lanzar_svar,
                  "cointegracion": lanzar_coi}

    @reactive.effect
    @reactive.event(input.pagina)
    def _primera_visita():
        pagina = input.pagina()
        if pagina in LANZADORES and pagina not in visitadas:
            visitadas.add(pagina)
            LANZADORES[pagina]()


app = App(app_ui, server, static_assets={"/estatico": RAIZ / "www"})
