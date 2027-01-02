"use strict";
/*
 * Sponsor the Moment — demo.
 *
 * SCORE: ensemble real XGBoost + HistGradientBoosting (39 features,
 * árboles en modelo_v3_arboles.json) recorrido en JS puro; costo ~0.
 * MAE honesto 0.898 ± 0.002 con rescatistas nuevos (GroupKFold
 * repetido, 3 shuffles de grupos); adopción como
 * proxy declarado de conversión para donación.
 *   score = 100 * (1 - clip(pred, 0, 4) / 4)
 * Si el modelo no carga, respaldo: heurística transparente del EDA (abajo),
 * y la página indica cuál se usó.
 *
 * Anclas con datos reales del baseline (corrida Kaggle 2026-12-18):
 *  - velocidad media global ≈ 2.52  -> score base ≈ 37
 *  - fotos: 0 -> 3.11 | 1 -> 2.60 | 2 -> 2.52 | 3-4 -> 2.48 | 5+ -> 2.45
 *  - con nombre 2.51 vs sin nombre 2.60
 * Supuestos a calibrar con la importancia del modelo v2 (marcados abajo):
 *  edad, care_score, longitud de historia, video, urgencia.
 * El score final vendrá del modelo entrenado exportado a ONNX.
 */

var VELOCIDAD_BASE = 2.52;

function palabras(texto) {
  var t = String(texto || "").trim();
  return t ? t.split(/\s+/).length : 0;
}

function esGenerica(texto) {
  var t = String(texto || "").toLowerCase().replace(/\s+/g, " ").trim()
    .replace(/[.!]+$/, "");
  var genericas = ["for adoption", "dog 4 adoption", "cat for adoption",
    "adoption", "please adopt", "adopt me", "for adopt", "urgent adoption",
    "en adopción", "se da en adopción"];
  return genericas.indexOf(t) !== -1 || palabras(t) <= 3;
}

function tieneNombre(nombre) {
  var t = String(nombre || "").trim().toLowerCase();
  return t !== "" && t !== "no name" && t !== "sin nombre" && t !== "unnamed";
}

/* Cada palanca devuelve delta de velocidad (negativo = convierte más rápido)
   y la explicación que se muestra en el desglose. */
function palancas(p) {
  var lista = [];

  // Fotos: ancla real del EDA.
  var deltaFotos = p.fotos <= 0 ? 0.59 : p.fotos === 1 ? 0.08 :
    p.fotos === 2 ? 0 : p.fotos <= 4 ? -0.04 : -0.07;
  lista.push({ id: "fotos", delta: deltaFotos,
    texto: "Photos (" + p.fotos + "): in the history, mean speed with no photo " +
      "was 3.11 and with 5+ photos 2.45." });

  // Nombre: ancla real del EDA.
  lista.push({ id: "nombre", delta: tieneNombre(p.nombre) ? 0 : 0.08,
    texto: tieneNombre(p.nombre)
      ? "Has a name: in the history, named pets convert a bit better (2.51 vs 2.60)."
      : "No name: in the history it converts a bit worse (2.60 vs 2.51). Give her a name." });

  // Edad: supuesto a calibrar (los bebés convierten solos; ver notebook).
  var deltaEdad = p.edadMeses <= 3 ? -0.45 : p.edadMeses <= 12 ? -0.20 :
    p.edadMeses >= 96 ? 0.50 : p.edadMeses >= 60 ? 0.30 : 0;
  lista.push({ id: "edad", delta: deltaEdad,
    texto: "Age (" + p.edadMeses + " months): demo assumption to calibrate with the v2 model." });

  // Care score: supuesto a calibrar.
  var care = (p.vacunado ? 1 : 0) + (p.desparasitado ? 1 : 0) +
    (p.esterilizado ? 1 : 0) + (p.sano ? 1 : 0);
  lista.push({ id: "care", delta: -0.06 * care,
    texto: "Declared care signals: " + care + "/4 (vaccinated, " +
      "dewormed, sterilized, healthy). Demo assumption to calibrate." });

  // Historia: el EDA salió contra-intuitivo (genérica 2.39 vs real 2.52,
  // probable confusión), así que el castigo es chico y se declara.
  var nPalabras = palabras(p.descripcion);
  var deltaDesc = nPalabras < 10 ? 0.15 : nPalabras < 30 ? 0.05 :
    nPalabras <= 80 ? -0.05 : 0;
  lista.push({ id: "descripcion", delta: deltaDesc,
    texto: "Story (" + nPalabras + " words" +
      (esGenerica(p.descripcion) ? ", sounds generic" : "") +
      "): small, declared penalty; in the EDA generic descriptions did not " +
      "do worse, probably confounded by large rescuers." });

  // Video y urgencia: palancas de campaña, supuestos demo.
  lista.push({ id: "video", delta: p.video ? -0.10 : 0,
    texto: p.video ? "Has a video: helps donors connect (demo assumption)."
      : "No video: a short video helps donors connect (demo assumption)." });
  lista.push({ id: "urgencia",
    delta: p.urgencia === "alta" ? -0.10 : p.urgencia === "media" ? -0.03 : 0,
    texto: "Campaign urgency (" + p.urgencia + "): a campaign lever, not a profile one." });

  return lista;
}

function calcularScore(p) {
  var detalle = palancas(p);
  var velocidad = VELOCIDAD_BASE +
    detalle.reduce(function (s, x) { return s + x.delta; }, 0);
  velocidad = Math.max(0.3, Math.min(3.9, velocidad));
  var score = Math.round(100 * (1 - velocidad / 4));
  detalle.forEach(function (x) {
    x.puntos = Math.round(-x.delta * 25); // delta velocidad -> puntos de score
  });
  return { score: score, velocidad: velocidad, detalle: detalle };
}

function etiquetaScore(score) {
  if (score >= 70) return "Converts very well: campaign ready to push";
  if (score >= 55) return "Converts well: small tweaks and share it";
  if (score >= 40) return "Converts so-so: the fixes below will help";
  return "Needs a boost: predicted slow conversion, long-stay risk — push this one first";
}

/* ===== Modelo real: vector de 39 features en el orden exacto del
   metadata (columnas_transformadas). Definiciones idénticas al notebook.
   Campos que el formulario no pide, valores por defecto declarados:
   Gender=3 (mixto/no declarado), MaturitySize=2 (mediano), FurLength=1
   (corto), Breed1 = el más frecuente por tipo (perro 307 mestizo,
   gato 266 doméstico pelo corto), Breed2=0 (sin segunda raza),
   State=41326 (el más frecuente), n_colores=2, color_negro=0,
   Fee=0 (gratis), Quantity=1. Si el perfil trae breed1/breed2/state/
   gender/maturitySize/furLength/nColores/colorNegro/fee/quantity, se usan. */
var COLUMNAS = ["Breed1_freq", "Breed2_freq", "State_freq", "Type",
  "Gender", "Age", "age_log", "es_bebe", "es_joven", "es_mayor",
  "MaturitySize", "FurLength", "es_mestizo", "n_colores", "color_negro",
  "vacunado", "desparasitado", "esterilizado", "sano", "care_score",
  "Fee", "fee_log", "es_gratis", "Quantity", "es_grupo", "PhotoAmt",
  "sin_foto", "pocas_fotos", "muchas_fotos", "VideoAmt", "con_video",
  "tiene_nombre", "desc_caracteres", "desc_palabras",
  "desc_palabras_log", "desc_generica", "kw_urgente", "kw_carino",
  "kw_salud"];

/* Frecuencias de respaldo si el metadata no carga (valores por defecto). */
var FREQ_DEFECTO = { Breed1: { "307": 0.39531781498032414,
    "266": 0.2423797772293737 },
  Breed2: { "0": 0.7178016407656906 },
  State: { "41326": 0.5812045621289935 } };

/* Keywords del notebook (inglés, como se entrenó) + equivalentes en
   español, adaptación declarada para historias en español. */
var KW = {
  kw_urgente: ["urgent", "urgently", "rescue", "rescued", "emergency",
    "urgente", "rescate", "rescatada", "rescatado", "emergencia"],
  kw_carino: ["friendly", "loving", "playful", "sweet", "gentle",
    "affectionate", "cuddly", "juguetona", "juguetón", "cariñosa",
    "cariñoso", "dulce", "amigable", "tierna", "tierno"],
  kw_salud: ["vaccinated", "sterilized", "neutered", "spayed", "dewormed",
    "healthy", "vacunada", "vacunado", "esterilizada", "esterilizado",
    "desparasitada", "desparasitado", "sana", "sano"]
};

function freq(mapa, clave) {
  var v = mapa ? mapa[String(clave)] : undefined;
  return typeof v === "number" ? v : 0; // categoría no vista = 0, como el notebook
}

function construirVector(p, metadata) {
  var mapas = (metadata && metadata.mapas_frecuencia) || FREQ_DEFECTO;
  var esGato = p.tipo === "gato" || p.tipo === 2;
  var breed1 = p.breed1 != null ? p.breed1 : (esGato ? 266 : 307);
  var breed2 = p.breed2 != null ? p.breed2 : 0;
  var state = p.state != null ? p.state : 41326;
  var edad = Math.max(0, Number(p.edadMeses) || 0);
  var fotos = Math.max(0, Number(p.fotos) || 0);
  var fee = Math.max(0, Number(p.fee) || 0);
  var quantity = Math.max(1, Number(p.quantity) || 1);
  var videoAmt = p.video ? 1 : 0;
  var desc = String(p.descripcion || "");
  var descLow = desc.toLowerCase();
  var nPalabras = palabras(desc);
  var care = (p.vacunado ? 1 : 0) + (p.desparasitado ? 1 : 0) +
    (p.esterilizado ? 1 : 0) + (p.sano ? 1 : 0);
  function kw(nombre) {
    return KW[nombre].some(function (w) {
      return descLow.indexOf(w) !== -1;
    }) ? 1 : 0;
  }
  var valores = {
    Breed1_freq: freq(mapas.Breed1, breed1),
    Breed2_freq: freq(mapas.Breed2, breed2),
    State_freq: freq(mapas.State, state),
    Type: esGato ? 2 : 1,
    Gender: p.gender != null ? p.gender : 3,
    Age: edad,
    age_log: Math.log1p(edad),
    es_bebe: edad <= 3 ? 1 : 0,
    es_joven: edad <= 12 ? 1 : 0,
    es_mayor: edad >= 96 ? 1 : 0,
    MaturitySize: p.maturitySize != null ? p.maturitySize : 2,
    FurLength: p.furLength != null ? p.furLength : 1,
    es_mestizo: breed2 > 0 ? 1 : 0,
    n_colores: p.nColores != null ? p.nColores : 2,
    color_negro: p.colorNegro ? 1 : 0,
    vacunado: p.vacunado ? 1 : 0,
    desparasitado: p.desparasitado ? 1 : 0,
    esterilizado: p.esterilizado ? 1 : 0,
    sano: p.sano ? 1 : 0,
    care_score: care,
    Fee: fee,
    fee_log: Math.log1p(fee),
    es_gratis: fee === 0 ? 1 : 0,
    Quantity: quantity,
    es_grupo: quantity > 1 ? 1 : 0,
    PhotoAmt: fotos,
    sin_foto: fotos === 0 ? 1 : 0,
    pocas_fotos: fotos <= 1 ? 1 : 0,
    muchas_fotos: fotos >= 5 ? 1 : 0,
    VideoAmt: videoAmt,
    con_video: videoAmt > 0 ? 1 : 0,
    tiene_nombre: tieneNombre(p.nombre) ? 1 : 0,
    desc_caracteres: desc.length,
    desc_palabras: nPalabras,
    desc_palabras_log: Math.log1p(nPalabras),
    desc_generica: esGenerica(desc) ? 1 : 0,
    kw_urgente: kw("kw_urgente"),
    kw_carino: kw("kw_carino"),
    kw_salud: kw("kw_salud")
  };
  return COLUMNAS.map(function (c) { return valores[c]; });
}

function scoreDesdeVelocidad(velocidad) {
  var v = Math.max(0, Math.min(4, velocidad));
  return Math.round(100 * (1 - v / 4));
}

/* Mejoras accionables: se recalcula el score aplicando cada cambio.
   puntuar(p) puede ser síncrono (heurística, devuelve score) — la
   versión async con el modelo es mejorasAsync. */
function candidatasMejora(p) {
  var lista = [];
  if (p.fotos < 5) lista.push({ texto: "Add photos until you have 5 or more (the first one front-facing and well lit).", cambios: { fotos: 5 } });
  if (!tieneNombre(p.nombre)) lista.push({ texto: "Give her a name and use it in the campaign title.", cambios: { nombre: "Luna" } });
  if (palabras(p.descripcion) < 30) lista.push({ texto: "Tell her story in 30-80 words: how she arrived, her character, and what she needs.", cambios: {
    descripcion: "She arrived rescued and today she is healthy, playful, and ready for a home. " +
      "She loves people, gets along with other animals, and needs sponsorship " +
      "for her food and her next vet check this month." } });
  var careFaltante = {};
  ["vacunado", "desparasitado", "esterilizado", "sano"].forEach(function (k) {
    if (!p[k]) careFaltante[k] = true;
  });
  if (Object.keys(careFaltante).length) {
    lista.push({ texto: "Declare (and complete) her care signals: vaccination, deworming, sterilization, and health.",
      cambios: careFaltante });
  }
  if (!p.video) lista.push({ texto: "Add a short video (15-30 s) of her playing or being cuddled.", cambios: { video: true } });
  return lista;
}

function mejoras(p, puntuar) {
  puntuar = puntuar || function (x) { return calcularScore(x).score; };
  var base = puntuar(p);
  return candidatasMejora(p).map(function (c) {
    return { texto: c.texto,
      ganancia: puntuar(Object.assign({}, p, c.cambios)) - base };
  }).filter(function (m) { return m.ganancia > 0; })
    .sort(function (a, b) { return b.ganancia - a.ganancia; });
}

/* Igual que mejoras, pero puntuarAsync(p) devuelve Promise<score>:
   así las ganancias salen del modelo real cuando está cargado. */
function mejorasAsync(p, puntuarAsync) {
  return puntuarAsync(p).then(function (base) {
    var promesas = candidatasMejora(p).map(function (c) {
      return puntuarAsync(Object.assign({}, p, c.cambios))
        .then(function (s) {
          return { texto: c.texto, ganancia: s - base };
        });
    });
    return Promise.all(promesas);
  }).then(function (lista) {
    return lista.filter(function (m) { return m.ganancia > 0; })
      .sort(function (a, b) { return b.ganancia - a.ganancia; });
  });
}
function montosSugeridos(meta) {
  meta = Math.max(0, Number(meta) || 0);
  var base = [50, 100, 200, 500];
  if (meta > 0) {
    base = [meta * 0.02, meta * 0.05, meta * 0.1, meta * 0.25]
      .map(function (m) { return Math.max(20, Math.round(m / 10) * 10); });
  }
  return Array.from(new Set(base)).sort(function (a, b) { return a - b; });
}

function textoCompartir(p, score) {
  var nombre = tieneNombre(p.nombre) ? p.nombre : "this pet";
  return "🐾 Sponsor the Moment: " + nombre + " needs your help. " +
    (p.descripcion ? p.descripcion.trim().slice(0, 160) + " " : "") +
    "Goal: $" + (Number(p.meta) || 0).toLocaleString("en-US") +
    ". Every contribution helps with her food and vet care. " +
    "(Demo: conversion score " + score + "/100, simulated donation.)";
}


/* ===== Inferencia ensemble en JS puro (sin onnxruntime ni CDN) =====
   modelo_v3_arboles.json trae los árboles de XGBoost y de
   HistGradientBoosting; nodo = [feature, umbral|peso, izq, der] y en
   HistGB un 5.º elemento missing_go_to_left. feature -1 = hoja.
   Recorrido idéntico al verificado en Python al exportar:
   XGB float32(x) < float32(umbral) -> izq; HistGB x <= umbral -> izq.
   Predicción = media de ambos modelos. */
function predecirArboles(modelo, vector) {
  var suma = modelo.base;
  var arboles = modelo.arboles;
  for (var t = 0; t < arboles.length; t++) {
    var arbol = arboles[t], nodo = arbol[0], pasos = 0;
    while (nodo[0] !== -1 && pasos++ < 64) {
      nodo = arbol[Math.fround(vector[nodo[0]]) < Math.fround(nodo[1])
        ? nodo[2] : nodo[3]];
    }
    suma += nodo[1];
  }
  return suma;
}

function predecirHistGB(modelo, vector) {
  var suma = modelo.base;
  var arboles = modelo.arboles;
  for (var t = 0; t < arboles.length; t++) {
    var arbol = arboles[t], nodo = arbol[0], pasos = 0;
    while (nodo[0] !== -1 && pasos++ < 64) {
      var v = vector[nodo[0]];
      nodo = arbol[Number.isNaN(v) ? (nodo[4] ? nodo[2] : nodo[3])
        : (v <= nodo[1] ? nodo[2] : nodo[3])];
    }
    suma += nodo[1];
  }
  return suma;
}

function predecirEnsemble(modeloV3, vector) {
  return (predecirArboles(modeloV3.xgb, vector) +
          predecirHistGB(modeloV3.histgb, vector)) / 2;
}

/* Exportable para pruebas en Node sin navegador. */
if (typeof module !== "undefined" && module.exports) {
  module.exports = { calcularScore, mejoras, mejorasAsync,
    candidatasMejora, construirVector, scoreDesdeVelocidad, COLUMNAS,
    montosSugeridos, textoCompartir, etiquetaScore, palabras,
    esGenerica, tieneNombre, predecirArboles, predecirHistGB,
    predecirEnsemble };
}

/* ================= UI (solo navegador) ================= */
if (typeof document !== "undefined") {
  var $ = function (id) { return document.getElementById(id); };
  var estado = { recaudado: 0, monto: null, perfil: null, score: null };
  var metadataModelo = null, renderToken = 0;

  /* Ensemble real sin onnxruntime: los árboles de XGBoost y de
     HistGradientBoosting van en modelo_v3_arboles.json y se recorren
     en JS puro (paridad verificada al exportar). Sin WASM ni CDN:
     nada puede colgar la pestaña. Si el JSON no carga, heurística. */
  var modeloArboles = null, errorModelo = null, cargandoModelo = null;

  function fetchConTimeout(url, ms) {
    var ctrl = ("AbortController" in window) ? new AbortController() : null;
    var timer = ctrl ? setTimeout(function () { ctrl.abort(); }, ms) : null;
    return fetch(url + "?v=20261228-1",
        Object.assign({ cache: "no-cache" },
          ctrl ? { signal: ctrl.signal } : {}))
      .then(function (r) {
        if (timer) clearTimeout(timer);
        if (!r.ok) throw new Error(url + " HTTP " + r.status);
        return r.json();
      });
  }

  function cargarModelo() {
    if (cargandoModelo) return cargandoModelo;
    cargandoModelo = Promise.all([
      fetchConTimeout("modelo_v3_metadata.json", 10000).catch(function () { return null; }),
      fetchConTimeout("modelo_v3_arboles.json", 10000)
    ]).then(function (res) {
      metadataModelo = res[0];
      modeloArboles = res[1];
      errorModelo = null;
    }).catch(function (e) {
      if (typeof console !== "undefined") console.warn("Modelo no cargó:", e);
      modeloArboles = null;
      errorModelo = (e && e.message) ? e.message : String(e);
    }).then(function () { cargandoModelo = null; });
    return cargandoModelo;
  }

  /* Puntúa con el modelo real si está; si no, heurística de respaldo.
     Devuelve Promise<{score, velocidad, fuente}>. */
  function puntuar(p) {
    if (!modeloArboles) {
      var h = calcularScore(p);
      return Promise.resolve({ score: h.score, velocidad: h.velocidad,
        fuente: "fallback heuristic (the model did not load" +
          (errorModelo ? ": " + errorModelo : "") + ")" });
    }
    var pred = predecirEnsemble(modeloArboles,
      construirVector(p, metadataModelo));
    var velocidad = Math.max(0, Math.min(4, pred));
    return Promise.resolve({ score: scoreDesdeVelocidad(pred),
      velocidad: velocidad,
      fuente: "real ensemble model in your browser" });
  }

  function leerPerfil() {
    return {
      nombre: $("f-nombre").value,
      tipo: $("f-tipo").value,
      edadMeses: Math.max(0, Number($("f-edad").value) || 0),
      fotos: Math.max(0, Number($("f-fotos").value) || 0),
      video: $("f-video").value === "1",
      descripcion: $("f-desc").value,
      vacunado: $("f-vacunado").checked,
      desparasitado: $("f-desparasitado").checked,
      esterilizado: $("f-esterilizado").checked,
      sano: $("f-sano").checked,
      urgencia: $("f-urgencia").value,
      meta: Math.max(0, Number($("f-meta").value) || 0)
    };
  }

  function dinero(n) { return "$" + Number(n).toLocaleString("en-US"); }

  function render() {
    var p = leerPerfil();
    estado.perfil = p;
    var token = ++renderToken;
    $("desc-contador").textContent = palabras(p.descripcion) + " words";
    var nombre = tieneNombre(p.nombre) ? p.nombre : "this pet";
    $("campana-titulo").textContent = "Sponsor " + nombre;
    $("campana-historia").textContent = p.descripcion.trim() ||
      "Her story will appear here. Tell it in the form.";
    renderProgreso();
    renderMontos();

    puntuar(p).then(function (r) {
      if (token !== renderToken) return;
      estado.score = r.score;
      $("score-num").textContent = r.score;
      $("score-label").textContent = etiquetaScore(r.score);
      $("score-barra").style.width = r.score + "%";
      $("score-detalle").textContent =
        "Estimated speed " + r.velocidad.toFixed(2) + " on a 0-4 scale · " +
        "source: " + r.fuente + ".";
      /* Desglose: palancas del EDA como referencia transparente. */
      var detalle = calcularScore(p).detalle;
      $("desglose").innerHTML = detalle.map(function (x) {
        var clase = x.puntos > 0 ? "pos" : x.puntos < 0 ? "neg" : "";
        var signo = x.puntos > 0 ? "+" : "";
        return "<li><span class='pts " + clase + "'>" + signo + x.puntos +
          " pts</span> — " + x.texto + "</li>";
      }).join("");
      return mejorasAsync(p, function (x) {
        return puntuar(x).then(function (s) { return s.score; });
      });
    }).then(function (lista) {
      if (!lista || token !== renderToken) return;
      $("mejoras").innerHTML = lista.length
        ? lista.map(function (m) {
            return "<li>" + m.texto + " <span class='pts pos'>(+" +
              m.ganancia + " pts per the model)</span></li>";
          }).join("")
        : "<li>The profile already has the main levers. Time to share.</li>";
    });
  }

  function renderProgreso() {
    var meta = estado.perfil ? estado.perfil.meta : 0;
    var pct = meta > 0 ? Math.min(100, 100 * estado.recaudado / meta) : 0;
    $("progreso-barra").style.width = pct + "%";
    $("progreso-texto").textContent = dinero(estado.recaudado) + " of " +
      dinero(meta) + " (" + Math.round(pct) + "%) · simulated donation";
  }

  function renderMontos() {
    var montos = montosSugeridos(estado.perfil.meta);
    if (estado.monto === null || montos.indexOf(estado.monto) === -1) {
      estado.monto = montos[Math.min(1, montos.length - 1)];
    }
    $("montos").innerHTML = montos.map(function (m) {
      return "<button type='button' class='monto' data-monto='" + m +
        "' aria-pressed='" + (m === estado.monto) + "'>" + dinero(m) +
        "</button>";
    }).join("");
    Array.prototype.forEach.call(
      document.querySelectorAll(".monto"), function (b) {
        b.addEventListener("click", function () {
          estado.monto = Number(b.dataset.monto);
          renderMontos();
        });
      });
  }

  $("form-mascota").addEventListener("submit", function (e) {
    e.preventDefault();
    if (!modeloArboles) { cargarModelo().then(render); }
    render();
    document.getElementById("t-score").scrollIntoView({ behavior: "smooth" });
  });
  /* Debounce: teclear no dispara una ráfaga de inferencias. */
  var renderTimer = null;
  function renderProgramado() {
    clearTimeout(renderTimer);
    renderTimer = setTimeout(render, 180);
  }
  ["f-nombre", "f-tipo", "f-edad", "f-fotos", "f-video", "f-desc",
   "f-vacunado", "f-desparasitado", "f-esterilizado", "f-sano",
   "f-urgencia", "f-meta"].forEach(function (id) {
    $(id).addEventListener("input", renderProgramado);
    $(id).addEventListener("change", renderProgramado);
  });

  $("f-foto").addEventListener("change", function () {
    var archivo = $("f-foto").files[0];
    if (!archivo) return;
    var url = URL.createObjectURL(archivo);
    var caja = $("campana-foto");
    caja.textContent = "";
    caja.style.backgroundImage = "url(" + url + ")";
    if (Number($("f-fotos").value) < 1) $("f-fotos").value = 1;
    render();
  });

  $("btn-ejemplo").addEventListener("click", function () {
    $("f-nombre").value = "Luna";
    $("f-tipo").value = "perro";
    $("f-edad").value = 8;
    $("f-fotos").value = 1;
    $("f-video").value = "0";
    $("f-desc").value = "For Adoption";
    $("f-vacunado").checked = true;
    $("f-desparasitado").checked = false;
    $("f-esterilizado").checked = false;
    $("f-sano").checked = true;
    $("f-urgencia").value = "alta";
    $("f-meta").value = 3000;
    estado.recaudado = 0;
    render();
  });

  $("btn-donar").addEventListener("click", function () {
    var nombre = tieneNombre(estado.perfil.nombre)
      ? estado.perfil.nombre : "this pet";
    $("modal-texto").textContent = "You are about to donate " + dinero(estado.monto) +
      " for " + nombre + ".";
    $("modal").hidden = false;
  });
  $("btn-cancelar").addEventListener("click", function () {
    $("modal").hidden = true;
  });
  $("btn-confirmar").addEventListener("click", function () {
    estado.recaudado += estado.monto;
    $("modal").hidden = true;
    renderProgreso();
    $("compartir-ok").textContent =
      "Thank you! Simulated donation recorded. Share the campaign.";
  });

  $("btn-compartir").addEventListener("click", function () {
    var texto = textoCompartir(estado.perfil, estado.score);
    function ok() { $("compartir-ok").textContent = "Text copied. Paste it wherever you want to share it."; }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(texto).then(ok, function () {
        $("compartir-ok").textContent = texto;
      });
    } else {
      $("compartir-ok").textContent = texto;
    }
  });

  render(); // heurística inmediata mientras carga el modelo
  /* El modelo carga después del primer pintado, sin bloquear la UI. */
  setTimeout(function () { cargarModelo().then(render); }, 300);
}
