/* Laboratorio econométrico Chile: tema de Highcharts, gráficos desde Shiny y utilidades de la página.
 *
 * Los gráficos llegan desde Python como opciones JSON. Los colores vienen como "@rol" o "@rol/opacidad"
 * (por ejemplo "@s1" o "@sube/0.1") y se cambian aquí por la variable CSS --lb-rol del tema activo. Al
 * pasar de modo claro a oscuro, cada gráfico se vuelve a dibujar con los colores nuevos.
 */
(function () {
  "use strict";

  const raiz = document.documentElement;
  const css = (nombre) => getComputedStyle(raiz).getPropertyValue("--lb-" + nombre).trim();

  function signo(valor, decimales) {
    if (valor === null || valor === undefined || isNaN(valor)) return "–";
    const redondeado = Number(valor.toFixed(decimales));
    const texto = Highcharts.numberFormat(Math.abs(redondeado), decimales);
    return (redondeado > 0 ? "+" : redondeado < 0 ? "−" : "") + texto;
  }

  // Formateadores que las opciones piden por nombre ("fn:pb1"), porque el JSON no lleva funciones.
  const formatos = {
    pb1: function () { return signo(this.y, 1) + " pb"; },
    pb0: function () { return signo(this.y, 0) + " pb"; },
    pct2: function () { return signo(this.y, 2) + "%"; },
    num2: function () { return signo(this.y, 2); },
    num3: function () { return signo(this.y, 3); },
    ejePb: function () { return signo(this.value, 0) + " pb"; },
  };

  const COLOR = /^@([a-z0-9-]+)(?:\/([0-9.]+))?$/;

  function resolver(valor) {
    if (typeof valor === "string") {
      const color = valor.match(COLOR);
      if (color) {
        const base = css(color[1]);
        if (!base) return valor;
        return color[2] ? Highcharts.color(base).setOpacity(parseFloat(color[2])).get("rgba") : base;
      }
      if (valor.startsWith("fn:") && formatos[valor.slice(3)]) return formatos[valor.slice(3)];
      return valor;
    }
    if (Array.isArray(valor)) return valor.map(resolver);
    if (valor && typeof valor === "object") {
      const copia = {};
      for (const clave in valor) copia[clave] = resolver(valor[clave]);
      return copia;
    }
    return valor;
  }

  const MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
    "octubre", "noviembre", "diciembre"];

  Highcharts.setOptions({
    lang: {
      locale: "es-CL",
      decimalPoint: ",",
      thousandsSep: ".",
      months: MESES,
      shortMonths: ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"],
      weekdays: ["domingo", "lunes", "martes", "miércoles", "jueves", "viernes", "sábado"],
      rangeSelectorZoom: "",
      rangeSelectorFrom: "Desde",
      rangeSelectorTo: "Hasta",
      resetZoom: "Quitar zoom",
      resetZoomTitle: "Volver al rango completo",
      viewFullscreen: "Ver en pantalla completa",
      exitFullscreen: "Salir de pantalla completa",
      printChart: "Imprimir",
      downloadPNG: "Descargar imagen PNG",
      downloadJPEG: "Descargar imagen JPEG",
      downloadSVG: "Descargar imagen SVG",
      downloadPDF: "Descargar PDF",
      downloadCSV: "Descargar datos en CSV",
      downloadXLS: "Descargar datos en Excel",
      viewData: "Ver tabla de datos",
      hideData: "Ocultar tabla de datos",
      contextButtonTitle: "Opciones del gráfico",
      noData: "Sin datos para mostrar",
      loading: "Cargando…",
    },
  });

  function tema() {
    const tinta = css("tinta"), tinta2 = css("tinta-2"), tinta3 = css("tinta-3");
    const grilla = css("grilla"), eje = css("eje"), superficie = css("superficie"), relleno = css("relleno");
    const acento = css("acento");
    const ejes = {
      lineColor: eje, tickColor: eje, gridLineColor: grilla,
      labels: { style: { color: tinta3, fontSize: "11px" } },
      title: { style: { color: tinta3, fontSize: "11px", fontWeight: "500" } },
    };
    return {
      colors: [1, 2, 3, 4, 5, 6, 7, 8].map((k) => css("s" + k)),
      chart: {
        backgroundColor: "transparent",
        style: { fontFamily: css("fuente") },
        spacing: [8, 4, 6, 4],
        animation: { duration: 450 },
        zooming: { resetButton: { theme: { fill: relleno, stroke: "none", r: 8, style: { color: tinta } } } },
      },
      title: { text: null },
      subtitle: { text: null },
      credits: { enabled: false },
      xAxis: Highcharts.merge(ejes, {
        tickLength: 4, crosshair: { color: eje, width: 1 },
        dateTimeLabelFormats: { day: "%e %b", week: "%e %b", month: "%b %Y", year: "%Y" },
      }),
      yAxis: Highcharts.merge(ejes, { gridLineWidth: 1, title: { text: null } }),
      legend: {
        align: "left", verticalAlign: "top", width: "90%", margin: 6, padding: 2, symbolWidth: 14, symbolHeight: 8, symbolRadius: 2,
        itemDistance: 16, itemStyle: { color: tinta2, fontWeight: "500", fontSize: "12px" },
        itemHoverStyle: { color: tinta }, itemHiddenStyle: { color: tinta3, textDecoration: "line-through" },
      },
      tooltip: {
        useHTML: true, shared: true, split: false, outside: false,
        backgroundColor: css("tooltip"), borderColor: css("borde-fuerte"), borderWidth: 1, borderRadius: 10,
        shadow: { color: "rgba(0,0,0,0.18)", offsetX: 0, offsetY: 3, width: 10, opacity: 0.25 },
        padding: 10, style: { color: tinta, fontSize: "12px" },
        headerFormat: '<div class="lb-tt-titulo">{point.key}</div>',
        pointFormat: '<div class="lb-tt-fila"><span class="lb-tt-clave" style="background:{series.color}"></span>' +
          '<b>{point.y}</b><span class="lb-tt-nombre">{series.name}</span></div>',
        xDateFormat: "%e %b %Y",
      },
      plotOptions: {
        series: {
          lineWidth: 2,
          marker: { enabled: false, radius: 4, lineWidth: 2, lineColor: superficie, symbol: "circle" },
          states: { hover: { lineWidthPlus: 0, halo: { size: 7 } }, inactive: { opacity: 0.3 } },
          dataLabels: { style: { color: tinta2, textOutline: "none", fontWeight: "500", fontSize: "11px" } },
          dataGrouping: { enabled: false },
        },
        column: { borderWidth: 0, borderRadius: { radius: 4, where: "end" }, maxPointWidth: 24, groupPadding: 0.12 },
        bar: { borderWidth: 0, borderRadius: { radius: 4, where: "end" }, maxPointWidth: 18, groupPadding: 0.08 },
        area: { fillOpacity: 0.1 },
        scatter: { lineWidth: 0, marker: { enabled: true, radius: 4.5 }, tooltip: { headerFormat: "" } },
      },
      navigator: {
        height: 34, margin: 10, maskFill: Highcharts.color(acento).setOpacity(0.1).get("rgba"),
        outlineColor: grilla, outlineWidth: 1,
        handles: { backgroundColor: superficie, borderColor: eje, height: 14, width: 7 },
        series: { color: css("s1"), lineWidth: 1, fillOpacity: 0.06 },
        xAxis: {
          gridLineColor: grilla, dateTimeLabelFormats: { month: "%b %Y", year: "%Y" },
          labels: { style: { color: tinta3, fontSize: "10px", textOutline: "none", fontWeight: "400" } },
        },
      },
      rangeSelector: {
        inputEnabled: false, buttonSpacing: 2, buttonPosition: { x: 0 }, labelStyle: { display: "none" },
        buttonTheme: {
          fill: "none", stroke: "none", r: 7, height: 20, width: 34, padding: 3,
          style: { color: tinta2, fontWeight: "500", fontSize: "12px" },
          states: {
            hover: { fill: relleno, style: { color: tinta } },
            select: { fill: css("acento-suave"), style: { color: acento, fontWeight: "600" } },
            disabled: { style: { color: grilla } },
          },
        },
      },
      scrollbar: { enabled: false },
      navigation: {
        buttonOptions: {
          symbolStroke: tinta3, symbolStrokeWidth: 1.5, symbolSize: 12, height: 26, width: 26,
          theme: { fill: "none", stroke: "none", r: 7, states: { hover: { fill: relleno }, select: { fill: relleno } } },
        },
        menuStyle: {
          background: superficie, border: "1px solid " + css("borde-fuerte"), borderRadius: "12px",
          boxShadow: "0 8px 24px rgba(0,0,0,0.14)", padding: "6px 0",
        },
        menuItemStyle: { color: tinta, fontSize: "12.5px", padding: "6px 14px", fontFamily: css("fuente") },
        menuItemHoverStyle: { background: relleno, color: tinta },
      },
      exporting: {
        fallbackToExportServer: false,
        sourceWidth: 1000, scale: 2,
        csv: { itemDelimiter: ";", decimalPoint: "," },
        chartOptions: { chart: { backgroundColor: superficie } },
        buttons: {
          contextButton: {
            menuItems: ["viewFullscreen", "separator", "downloadPNG", "downloadSVG", "separator",
              "downloadCSV", "downloadXLS", "viewData"],
          },
        },
      },
      accessibility: { enabled: true },
    };
  }

  function crear(contenedor, animar) {
    const { opciones, tipo } = contenedor._lb;
    const final = Highcharts.merge(tema(), resolver(opciones));
    if (!animar) {
      final.chart = Highcharts.merge(final.chart || {}, { animation: false });
      final.plotOptions = Highcharts.merge(final.plotOptions || {}, { series: { animation: false } });
    }
    const fabrica = tipo === "stock" ? Highcharts.stockChart : Highcharts.chart;
    contenedor._lbGrafico = fabrica(contenedor, final);
  }

  function limpiar() {
    Highcharts.charts.forEach((grafico) => {
      if (grafico && grafico.renderTo && !grafico.renderTo.isConnected) grafico.destroy();
    });
  }

  function redibujar() {
    document.querySelectorAll(".lb-grafico").forEach((contenedor) => {
      if (!contenedor._lb) return;
      if (contenedor._lbGrafico) contenedor._lbGrafico.destroy();
      crear(contenedor, false);
    });
  }

  function normalizar(texto) {
    return texto.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
  }

  window.LB = {
    grafico(id, opciones, tipo) {
      limpiar();
      const contenedor = document.getElementById(id);
      if (!contenedor) return;
      contenedor._lb = { opciones, tipo };
      crear(contenedor, true);
      if (window.ResizeObserver) {
        new ResizeObserver(() => contenedor._lbGrafico && contenedor._lbGrafico.reflow()).observe(contenedor);
      }
    },
    redibujar,
    filtrarGlosario(texto) {
      const buscado = normalizar(texto.trim());
      let visibles = 0;
      document.querySelectorAll(".lb-termino").forEach((termino) => {
        const coincide = !buscado || normalizar(termino.textContent).includes(buscado);
        termino.hidden = !coincide;
        if (coincide) visibles += 1;
      });
      document.querySelectorAll(".lb-glosario-grupo").forEach((grupo) => {
        grupo.hidden = !grupo.querySelector(".lb-termino:not([hidden])");
      });
      const vacio = document.getElementById("glosario-vacio");
      if (vacio) vacio.hidden = visibles > 0;
    },
  };

  // El interruptor de modo oscuro cambia data-bs-theme en <html>: se redibujan los gráficos con el tema nuevo.
  new MutationObserver(() => requestAnimationFrame(redibujar))
    .observe(raiz, { attributes: true, attributeFilter: ["data-bs-theme"] });
})();

/* Utilidades del laboratorio: copiar código y dibujar ecuaciones con KaTeX. */
(function () {
  "use strict";

  window.LB.copiar = function (id, boton) {
    const elemento = document.getElementById(id);
    if (!elemento) return;
    const texto = elemento.innerText;
    const listo = () => {
      if (!boton) return;
      const original = boton.textContent;
      boton.textContent = "Copiado";
      setTimeout(() => { boton.textContent = original; }, 1600);
    };
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(texto).then(listo).catch(() => {});
    } else {
      const area = document.createElement("textarea");
      area.value = texto;
      document.body.appendChild(area);
      area.select();
      try { document.execCommand("copy"); listo(); } catch (e) { /* sin portapapeles */ }
      area.remove();
    }
  };

  function ecuaciones(raiz) {
    if (!window.renderMathInElement) return;
    window.renderMathInElement(raiz || document.body, {
      delimiters: [{ left: "$$", right: "$$", display: true }, { left: "\\(", right: "\\)", display: false }],
      throwOnError: false,
    });
  }
  window.LB.ecuaciones = ecuaciones;

  // KaTeX se carga con defer: se dibuja al cargar la página y cada vez que Shiny muestra un modal o una salida.
  window.addEventListener("load", () => ecuaciones(document.body));
  document.addEventListener("shiny:value", (evento) => {
    setTimeout(() => ecuaciones(document.getElementById(evento.target.id) || document.body), 0);
  });
  new MutationObserver((cambios) => {
    for (const cambio of cambios) {
      for (const nodo of cambio.addedNodes) {
        if (nodo.nodeType === 1 && nodo.querySelector && nodo.querySelector(".lb-ecuacion")) ecuaciones(nodo);
      }
    }
  }).observe(document.body || document.documentElement, { childList: true, subtree: true });
})();
