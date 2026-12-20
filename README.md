# Laboratorio econométrico Chile

Aplicación interactiva para estimar modelos econométricos con datos reales de Chile: volatilidad con EWMA y la familia GARCH, correlación dinámica, VaR con backtesting, VAR estructural y cointegración. Cada modelo se configura con sus parámetros, se estima sobre series del Banco Central, la CMF o FRED, y entrega sus pruebas, una lectura automática del resultado y el código Python que lo reproduce.

Está pensada para profesionales de tesorería, riesgo y estudios económicos, y para quien está aprendiendo econometría financiera: cambiar un supuesto y ver qué conclusiones sobreviven es la mejor forma de entender un modelo.

**[Abrir la aplicación en Posit Connect Cloud](https://01a27a13-5a2c-836f-7a16-2c3fedf80f95.share.connect.posit.cloud/)**. Si estuvo inactiva, tarda unos segundos en despertar.

![Volatilidad](docs/captura_volatilidad.png)

## Qué tiene

| Sección | Modelos y parámetros | Resultados |
|---|---|---|
| **Datos** | Más de 140 series curadas, frecuencia, transformación, rango y alineación al día de mercado. Indicadores por banco, explorador de los catálogos completos del Banco Central y de la CMF, y CSV propios | Estadísticos, ADF y KPSS, autocorrelación de la serie y de sus cuadrados, Ljung-Box, ARCH-LM, correlaciones y desfases de publicación |
| **Volatilidad** | EWMA (λ fijo o estimado), GARCH(p,q), GJR y EGARCH; media cero, constante o AR(1); innovaciones normales, t, t asimétrica o GED | Parámetros, persistencia, vida media, volatilidad de largo plazo, curva de impacto de noticias, pronóstico por horizonte, diagnóstico de residuos, gráfico de cuantiles, comparación fuera de muestra con QLIKE, Diebold-Mariano y MCS, y un simulador que comprueba si la estimación recupera los parámetros |
| **Correlación** | Móvil, EWMA, constante (CCC) y DCC(1,1) entre dos y seis series, con GARCH o GJR por serie | Correlación de cada par en el tiempo, matriz en cualquier fecha, parámetros y el efecto de alinear las fechas |
| **VaR** | Cartera lineal de hasta seis factores con exposiciones en pesos o en dólares. Simulación histórica, normal, EWMA, GARCH t, simulación histórica filtrada, CCC y DCC-GARCH, al 95%, 97,5% o 99% | Kupiec, Christoffersen, semáforo de Basilea, ES, severidad de las excepciones, Z2 de Acerbi y Székely, excepciones en 250 días y diversificación |
| **VAR estructural** | Hasta siete variables en cualquier frecuencia, rezagos, términos determinísticos, identificación recursiva o por restricciones de signo con un bloque exógeno, normalización del shock y bandas por bootstrap | Respuestas al impulso, descomposición de varianza e histórica, selección de rezagos, estabilidad, blancura, normalidad y causalidad de Granger |
| **Cointegración** | Johansen con constante restringida y valores críticos simulados para la muestra, rango sugerido o elegido | Relaciones de largo plazo, velocidades de ajuste con su estadístico t, vida media de los desequilibrios, tendencias comunes, hipótesis de spreads y pronóstico fuera de muestra contra el VAR en diferencias y la caminata aleatoria |
| **Guía** | — | Ficha de cada modelo con su ecuación, supuestos y limitaciones, y un glosario con buscador |

En cada sección:

- **Lectura automática.** El resultado en frases, con sus números, como la lectura del día del monitor de mercado.
- **Alertas de supuestos.** Por ejemplo, una muestra corta para un GARCH, una serie escalonada como la TPM, persistencia casi integrada, un VAR inestable, pocos grados de libertad o series estacionarias en una prueba de cointegración.
- **Ver código y Excel.** El Python que repite la estimación con los mismos parámetros, y las tablas en un libro de Excel.
- **Estimación en segundo plano.** La página sigue respondiendo mientras estima. La primera vez que se abre una sección, se estima sola con un ejemplo.

![VAR estructural](docs/captura_svar.png)

## Datos

| Fuente | Qué trae | Acceso |
|---|---|---|
| Banco Central de Chile, Base de Datos Estadísticos | TPM, tasa interbancaria, swaps cámara en pesos y UF, bonos en pesos y UF, compensación inflacionaria, dólar observado y otras seis monedas, tipo de cambio multilateral, UF, cobre, petróleo, oro, plata y litio, tasas de política externas, Imacec, IPC, desempleo, tipo de cambio real y las encuestas de expectativas y de operadores financieros | Token gratuito |
| Banco Central, con datos de la CMF | 42 partidas de los estados financieros de 30 bancos y del sistema desde 2008, más ROE, ROA, margen, eficiencia, costo de riesgo y colocaciones en UF | Token gratuito |
| CMF, base BEST | Solvencia de Basilea III, morosidad de 90 días, cartera deteriorada y provisiones por cartera y por banco desde 2021, y la distribución del LCR y el NSFR | Clave gratuita, 100 consultas al día |
| FRED | Tesoro de EE.UU. de 1 mes a 30 años, VIX y dólar global | Sin clave |
| Catálogos completos | Las 25.881 series del Banco Central y las 38.009 de la CMF, para buscarlas y descargarlas a pedido | Token o clave en el servidor |

**Alineación al día de mercado.** El dólar observado que se publica un día es el promedio del día hábil anterior; el cobre de la Bolsa de Metales de Londres llega dos días hábiles después; el oro y la plata, uno. El catálogo guarda el desfase de cada serie, medido con correlaciones cruzadas, y las series se alinean antes de calcular cambios. Sin ese paso, la correlación diaria del peso con el cobre se mide en −0,13 en vez de −0,36.

**Períodos incompletos.** Al llevar una serie diaria a frecuencia mensual o trimestral, el período en curso se descarta: el promedio de diez días no es el promedio de un mes.

![Correlación dinámica](docs/captura_correlacion.png)

## Validación

La econometría viene del paquete `cuantbanca` de [finanzas-cuantitativas-banca](https://github.com/yerkocp28/finanzas-cuantitativas-banca), validado contra statsmodels, arch y tablas publicadas. Las pruebas de este repositorio agregan dos capas.

**Reproducción de los resultados publicados** del proyecto 04 de ese repositorio, con los datos y el código del laboratorio:

| Resultado | Notebook | Laboratorio |
|---|---|---|
| VaR al 99% desde 2015: excepciones del DCC-GARCH, la simulación histórica y la EWMA | 37, 49 y 48 frente a 29 esperadas | 37, 49 y 48 frente a 28,8 |
| Respuesta del swap a 2 años a un alza de 25 pb de la TPM, en el mes y a tres meses | 11 y 27 pb | 11,3 y 26,6 pb |
| Parte de la sorpresa del swap a 10 años que explica el Tesoro | 40% | 40,5% |
| Parte de la incertidumbre del dólar a dos años que explica el cobre | 60% | 60,4% |
| Elasticidad de largo plazo del swap a 10 años frente a la TPM | 0,43 | 0,432 |
| Corrección de la TPM hacia lo que anticipa el swap a 2 años | 37,5 pb por 100 pb | 37,5 pb |

En el VaR, el notebook arma la muestra con el dólar, el cobre y las dos tasas, aunque el cobre no entre en la cartera. La pestaña VaR usa solo los tres factores de la cartera y, con sus valores por defecto, muestra 36 excepciones del DCC-GARCH en vez de 37.

**Propiedades de cada modelo** con datos simulados:

- El GARCH recupera sus parámetros.
- Cambiar la escala de la serie no cambia α ni β.
- La EWMA coincide con la de `dsaplicado`.
- La curva de impacto es simétrica en el GARCH.
- El pronóstico converge a la volatilidad de largo plazo.
- Alterar el último dato no cambia ningún pronóstico anterior.
- La descomposición histórica suma lo observado.

## Cómo ejecutarla

Requiere Python 3.10 o superior.

```bash
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                           # 50 pruebas, cerca de un minuto
shiny run app.py                 # abre http://127.0.0.1:8000
```

La aplicación lee los datos de `datos/` y funciona sin conexión ni claves. Para actualizar los datos, o para descargar series a pedido desde el explorador, crea un archivo `.env` en la raíz con `BCCH_TOKEN=...`, `CMF_API_KEY=...` y `FRED_API_KEY=...`. La clave de FRED es gratuita, se pide en fredaccount.stlouisfed.org y sirve para el Tesoro de EE.UU., el VIX y el dólar global. Ese archivo está excluido de git.

```bash
python -m lab.actualizar              # mercado diario y macro mensual
python -m lab.actualizar --bancos     # estados financieros por banco
python -m lab.actualizar --cmf        # cuadros de la CMF (unas 20 consultas por corrida)
python -m lab.actualizar --catalogos  # catálogos completos del Banco Central y la CMF
```

Un flujo de GitHub Actions actualiza el mercado cada día hábil y los bancos y la CMF una vez al mes, con los secretos `BCCH_TOKEN`, `CMF_API_KEY` y `FRED_API_KEY`.

## Publicación en Posit Connect Cloud

La aplicación está publicada en [Posit Connect Cloud](https://01a27a13-5a2c-836f-7a16-2c3fedf80f95.share.connect.posit.cloud/). Para publicar una copia propia:

1. En [connect.posit.cloud](https://connect.posit.cloud/), entra con tu cuenta y presiona **Publish**. La primera vez, instala la aplicación de GitHub cuando lo pida.
2. Elige **Shiny**, el repositorio `laboratorio-econometrico-chile`, la rama `main` y `app.py` como archivo principal. Python 3.11 es el valor por defecto y es el que usan las pruebas.
3. Deja activado **Automatically publish on push**: así la actualización diaria de datos también actualiza la aplicación.
4. Opcional: en **Environment**, agrega `BCCH_TOKEN` para que el explorador descargue series del Banco Central, y `CMF_API_KEY` para la CMF. **Ojo:** en una app pública, cualquier visitante descarga con tus claves. El explorador nunca muestra las claves y pone topes diarios compartidos por todos los visitantes: 100 consultas a la CMF, que es la cuota de la clave, y 50 descargas del Banco Central. Cambia este último con `LAB_CUOTA_BCCH`; con `0` se desactivan esas descargas. Si no quieres compartir tus claves, no las agregues: el resto de la app funciona igual.

Los paquetes propios se instalan desde un commit fijo de GitHub en formato zip, así que el servidor no necesita git. La aplicación también corre en shinyapps.io o en un contenedor en Hugging Face Spaces o Render. Las claves van siempre como variables de entorno del servicio, nunca en el repositorio.

## Arquitectura

```
├── app.py                interfaz y lógica reactiva (Shiny para Python)
├── lab/
│   ├── catalogo.py       series curadas: fuente, código, frecuencia, unidad y desfase de publicación
│   ├── bancos.py         partidas por banco, cuadros de la CMF, flujos de 12 meses e indicadores derivados
│   ├── actualizar.py     descarga incremental y armado de los paneles
│   ├── datos.py          lectura, alineación, cambio de frecuencia y transformaciones
│   ├── explorador.py     búsqueda en los catálogos completos y descarga a pedido, con la cuota de la CMF
│   ├── diagnosticos.py   estadísticos, raíz unitaria, autocorrelación, ARCH-LM y alertas
│   ├── volatilidad.py    EWMA y familia GARCH, impacto de noticias, pronóstico, fuera de muestra y simulación
│   ├── correlacion.py    correlación móvil, EWMA, CCC y DCC
│   ├── riesgo.py         VaR y ES de una cartera con siete métodos, y backtesting
│   ├── svar.py           VAR, identificación recursiva y por signos, respuestas y descomposiciones
│   ├── cointegracion.py  Johansen, VECM, hipótesis de spreads y pronóstico fuera de muestra
│   ├── tareas.py         cada estimación completa, de los parámetros de la interfaz al resultado
│   ├── textos.py         fichas de los modelos, glosario y lecturas automáticas
│   ├── codigo.py         código que reproduce cada estimación
│   ├── graficos.py       opciones de Highcharts armadas en Python
│   └── vistas.py         tablas, alertas, indicadores y exportación a Excel
├── www/                  estilo con modo claro y oscuro, tema de Highcharts y ecuaciones con KaTeX
├── datos/                paneles diario, mensual y de bancos, catálogos y valores críticos de Johansen
├── tests/                pruebas de datos, modelos, reproducción de resultados y aplicación
└── .github/workflows/    pruebas y actualización de datos
```

- **La estimación no depende de la interfaz.** `lab/tareas.py` recibe los mismos parámetros que arma la aplicación y corre en un hilo aparte. Por eso cada resultado también se puede reproducir y probar sin abrir la página.
- **Los gráficos se arman en Python y se dibujan en el navegador.** Los colores viajan como roles y siguen el modo claro u oscuro sin volver al servidor, como en el [monitor de mercado](https://github.com/yerkocp28/monitor-mercado-chile).

![Modo oscuro](docs/captura_volatilidad_oscuro.png)

## Limitaciones

- **Indicadores de la CMF.** Parten a fines de 2021, unas 60 observaciones mensuales. Sirven para un VAR macrofinanciero pequeño, no para un GARCH: el laboratorio lo advierte.
- **Total del sistema en morosidad, cartera deteriorada y provisiones.** Viene de cuadros propios de la CMF. Mientras no se descargan, se aproxima con el promedio de los bancos ponderado por sus colocaciones.
- **Bandas del VAR.** Las del bootstrap no incluyen la incertidumbre del número de rezagos. Las de restricciones de signo miden incertidumbre de identificación, no de estimación.
- **VaR.** Supone una cartera lineal con exposiciones fijas, sin gamma ni rebalanceo.
- **Uso.** No es asesoría financiera.

## Licencia

Código bajo licencia MIT. Los datos pertenecen a sus respectivas fuentes. Highcharts es gratuito para uso no comercial.
