/* LLM Systems Lab — interactive figures.
   Every number comes from window.LAB_DATA (assets/data.js) and the two formulas
   taught in Lesson 0.1:
     time to read weights = bytes read per token / memory bandwidth
     time to do the math  = 2 FLOPs x parameters read x users / compute
   The HTML already contains a correct static render, so pages read fine without scripts. */
(function () {
  "use strict";

  var D = window.LAB_DATA;
  if (!D) return;

  function byId(list, id) {
    for (var i = 0; i < list.length; i++) if (list[i].id === id) return list[i];
    return null;
  }

  /* ---------- formatting: the prose uses the same rules ---------- */

  function fmtMs(ms) {
    if (ms >= 1) return ms.toFixed(1);
    if (ms >= 0.1) return ms.toFixed(2);
    return ms.toPrecision(2);
  }
  function fmtRate(perSecond) {
    if (perSecond < 100) return String(Math.round(perSecond));
    return Number(perSecond.toPrecision(3)).toLocaleString("en-US");
  }
  function fmtGB(gb) { return gb.toFixed(1); }

  /* ---------- the model of one decode step ---------- */

  function step(gpu, model, users) {
    var bytesRead = model.readParams * D.bytesPerParam;                 // bytes per step
    var memMs = bytesRead / (gpu.bandwidthGBs * 1e9) * 1e3;
    var cmpMs = 2 * model.readParams * users / (gpu.bf16TFLOPS * 1e12) * 1e3;
    var stepMs = Math.max(memMs, cmpMs);
    return {
      memMs: memMs,
      cmpMs: cmpMs,
      stepMs: stepMs,
      totalRate: users / (stepMs / 1e3),
      perUserRate: 1 / (stepMs / 1e3),
      ridge: gpu.bf16TFLOPS * 1e12 / (gpu.bandwidthGBs * 1e9),          // FLOPs per byte = users at crossover
      weightsGB: countParams(model.config).total * D.bytesPerParam / 1e9,   // counted from config.json
      fits: countParams(model.config).total * D.bytesPerParam / 1e9 < gpu.memoryGB
    };
  }

  function checkedValue(root, name) {
    var el = root.querySelector('input[name="' + name + '"]:checked');
    return el ? el.value : null;
  }
  function setText(root, sel, text) {
    var el = root.querySelector(sel);
    if (el) el.textContent = text;
  }
  function setWidth(root, sel, fraction) {
    var el = root.querySelector(sel);
    if (el) el.style.width = (Math.max(0, Math.min(1, fraction)) * 100).toFixed(3) + "%";
  }

  var reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---------- widget 1: one token, two clocks ---------- */

  function tokenClock(root) {
    var verdict = root.querySelector('[data-out="verdict"]');
    var fitsBlock = root.querySelector('[data-out="fits"]');
    var nofit = root.querySelector('[data-out="nofit"]');

    function render() {
      var gpu = byId(D.gpus, checkedValue(root, "tc-gpu"));
      var model = byId(D.models, checkedValue(root, "tc-model"));
      if (!gpu || !model) return;
      var s = step(gpu, model, 1);

      if (!s.fits) {
        fitsBlock.hidden = true;
        nofit.hidden = false;
        nofit.textContent = model.name + "'s weights take " + fmtGB(s.weightsGB) + " GB. They don't fit in the " +
          gpu.name + "'s " + gpu.memoryGB + " GB, so there is no speed to show. To run it, the model must be " +
          "split across several GPUs — Lesson 0.4 shows how.";
        return;
      }
      fitsBlock.hidden = false;
      nofit.hidden = true;

      setWidth(root, '[data-bar="mem"]', 1);
      setWidth(root, '[data-bar="cmp"]', s.cmpMs / s.memMs);
      setText(root, '[data-val="mem"]', fmtMs(s.memMs) + " ms");
      setText(root, '[data-val="cmp"]', fmtMs(s.cmpMs) + " ms");

      var busy = s.cmpMs / s.memMs * 100;
      verdict.textContent = "";
      verdict.appendChild(document.createTextNode(
        "Reading takes " + Math.round(s.memMs / s.cmpMs) + "× longer than the math, so the tensor cores are busy only " +
        busy.toFixed(1) + "% of the time. Fastest possible speed for one user: "));
      var strong = document.createElement("strong");
      strong.textContent = "~" + fmtRate(s.perUserRate) + " tokens/s";
      verdict.appendChild(strong);
      verdict.appendChild(document.createTextNode(
        "." + (s.weightsGB > gpu.memoryGB * 0.6 ? " The weights fill " + fmtGB(s.weightsGB) + " of its " + gpu.memoryGB + " GB." : "")));
    }

    root.addEventListener("change", render);
    render();

    if (!reduceMotion) {
      root.classList.add("is-intro");
      requestAnimationFrame(function () {
        requestAnimationFrame(function () {
          root.classList.add("intro-run");
          root.classList.remove("is-intro");
          setTimeout(function () { root.classList.remove("intro-run"); }, 1500);
        });
      });
    }
  }

  /* ---------- widget 2: batching ---------- */

  function sliderToUsers(v) { return Math.max(1, Math.round(Math.pow(2, v / 10))); }

  function batchExplorer(root) {
    var slider = root.querySelector('input[type="range"]');
    var model = byId(D.models, root.getAttribute("data-model") || "qwen3-8b");

    function render() {
      var gpu = byId(D.gpus, checkedValue(root, "be-gpu"));
      if (!gpu || !slider) return;
      var users = sliderToUsers(Number(slider.value));
      var s = step(gpu, model, users);
      var maxUsers = sliderToUsers(Number(slider.max));
      var scale = Math.max(s.memMs, step(gpu, model, maxUsers).cmpMs);

      setText(root, '[data-val="users"]', users + (users === 1 ? " user" : " users"));
      slider.setAttribute("aria-valuetext", users + (users === 1 ? " user" : " users"));

      setWidth(root, '[data-bar="mem"]', s.memMs / scale);
      setWidth(root, '[data-bar="cmp"]', s.cmpMs / scale);
      setText(root, '[data-val="mem"]', fmtMs(s.memMs) + " ms");
      setText(root, '[data-val="cmp"]', fmtMs(s.cmpMs) + " ms");

      setText(root, '[data-val="step"]', fmtMs(s.stepMs) + " ms");
      setText(root, '[data-val="total"]', "~" + fmtRate(s.totalRate));
      setText(root, '[data-val="each"]', "~" + fmtRate(s.perUserRate));
      setText(root, '[data-val="limit"]', s.cmpMs > s.memMs ? "Compute" : "Memory");
      setText(root, '[data-val="ridge"]',
        "On the " + gpu.name + ", the math catches up with memory at about " + Math.round(s.ridge) + " users.");
    }

    root.addEventListener("input", render);
    root.addEventListener("change", render);
    render();
  }

  /* ---------- parameter counting from config.json (Lesson 0.2) ---------- */

  function countParams(c) {
    var attnPerLayer = c.hidden * c.heads * c.headDim        // query projection
                     + 2 * c.hidden * c.kvHeads * c.headDim  // key and value projections
                     + c.heads * c.headDim * c.hidden;       // output projection
    var mlpPerLayer = 3 * c.hidden * c.ffn;                  // gate, up and down projections
    var table = c.vocab * c.hidden;
    var parts = {
      embed: table,
      attn: c.layers * attnPerLayer,
      mlp: c.layers * mlpPerLayer,
      out: c.tied ? 0 : table,
      norms: c.layers * (2 * c.hidden + 2 * c.headDim) + c.hidden,   // two per layer, Qwen3's query and key norms, the final norm
      attnPerLayer: attnPerLayer,
      mlpPerLayer: mlpPerLayer
    };
    parts.total = parts.embed + parts.attn + parts.mlp + parts.out + parts.norms;
    return parts;
  }

  function fmtParams(n) {
    if (n >= 1e9) return (n / 1e9).toFixed(2) + " billion";
    if (n >= 1e6) return Math.round(n / 1e6) + " million";
    return Math.round(n / 1e3) + " thousand";
  }
  function fmtGBFromParams(n) {
    var gb = n * D.bytesPerParam / 1e9;
    return (gb >= 10 ? gb.toFixed(1) : gb.toFixed(2)) + " GB";
  }

  /* ---------- widget 3: where the parameters live ---------- */

  function paramMap(root) {
    var verdict = root.querySelector('[data-out="verdict"]');

    function render() {
      var model = byId(D.models, checkedValue(root, "pm-model"));
      if (!model) return;
      var p = countParams(model.config);
      ["embed", "attn", "mlp", "out"].forEach(function (key) {
        var row = root.querySelector('[data-row="' + key + '"]');
        if (!row) return;
        var shared = key === "out" && model.config.tied;
        row.classList.toggle("is-empty", shared);
        setWidth(row, "[data-bar]", shared ? 0 : p[key] / p.total);
        setText(row, "[data-val]", shared ? "Shared with the input table" : fmtParams(p[key]));
        setText(row, "[data-share]", shared ? "" : (p[key] / p.total * 100).toFixed(1) + "%");
        setText(row, "[data-gb]", shared ? "" : fmtGBFromParams(p[key]));
      });

      verdict.textContent = "";
      var lead = document.createElement("strong");
      lead.textContent = "Total: " + fmtParams(p.total) + " parameters, " + fmtGBFromParams(p.total) + " in BF16";
      verdict.appendChild(lead);
      verdict.appendChild(document.createTextNode(
        " (model card: " + (model.totalParams / 1e9) + "B). The MLPs hold " +
        Math.round(p.mlp / p.total * 100) + "% of the model. " +
        (model.config.tied
          ? "This model uses one table for both input and output, and that table alone is " +
            Math.round(p.embed / p.total * 100) + "% of the model."
          : "The input and output tables are " + Math.round((p.embed + p.out) / p.total * 100) +
            "% together, and the share shrinks as models get deeper.")));
    }

    root.addEventListener("change", render);
    render();
  }

  /* ---------- widget 4: attention math grows with the prompt squared ---------- */

  function fmtTFLOP(x) {
    if (x >= 100) return String(Math.round(x));
    if (x >= 10) return x.toFixed(1);
    return x.toFixed(2);
  }
  function fmtDuration(ms) {
    if (ms >= 1000) return (ms / 1000).toFixed(1) + " s";
    return Math.round(ms) + " ms";
  }
  function sliderToTokens(v) { return Math.round(Math.pow(2, v / 10)); }

  function promptGrowth(root) {
    var slider = root.querySelector('input[type="range"]');
    var model = byId(D.models, root.getAttribute("data-model") || "qwen3-8b");
    var gpu = byId(D.gpus, root.getAttribute("data-gpu") || "a30");
    var c = model.config;
    var p = countParams(c);
    var layerWeights = p.attn + p.mlp;

    function render() {
      var T = sliderToTokens(Number(slider.value));
      var weights = 2 * layerWeights * T / 1e12;                         // TFLOP
      var attention = 2 * c.heads * c.headDim * c.layers * T * T / 1e12; // TFLOP
      var total = weights + attention;
      var share = attention / total;

      var label = T.toLocaleString("en-US") + " tokens";
      setText(root, '[data-val="tokens"]', label);
      slider.setAttribute("aria-valuetext", label);

      var segW = root.querySelector('[data-seg="weights"]');
      var segA = root.querySelector('[data-seg="attention"]');
      segW.style.flexBasis = ((1 - share) * 100).toFixed(3) + "%";
      segA.style.flexBasis = (share * 100).toFixed(3) + "%";
      segW.querySelector("span").textContent = (1 - share) >= 0.12 ? Math.round((1 - share) * 100) + "%" : "";
      segA.querySelector("span").textContent = share >= 0.12 ? Math.round(share * 100) + "%" : "";
      segW.setAttribute("aria-label", "Weights math: " + ((1 - share) * 100).toFixed(1) + "%");
      segA.setAttribute("aria-label", "Attention math: " + (share * 100).toFixed(1) + "%");

      setText(root, '[data-val="weights"]', fmtTFLOP(weights));
      setText(root, '[data-val="attention"]', fmtTFLOP(attention));
      setText(root, '[data-val="share"]', (share * 100).toFixed(1) + "%");
      setText(root, '[data-val="time"]', fmtDuration(total / gpu.bf16TFLOPS * 1e3));
    }

    root.addEventListener("input", render);
    render();
  }

  /* ---------- memory math (Lesson 0.3) ----------
     GPU memory is in binary units: the spec-sheet "24 GB" is read as 24 GiB.
     Quantized releases shrink the layers only; the vocabulary tables stay 16-bit.
     KV cache room = GPU memory - weights - overhead (an assumption the reader picks). */

  var GiB = 1073741824;

  function weightBytes(model, prec) {
    var p = countParams(model.config);
    return (p.attn + p.mlp) * prec.bytes + (p.embed + p.out + p.norms) * 2;
  }
  function kvPerToken(model) {
    var c = model.config;
    return 2 * c.layers * c.kvHeads * c.headDim * D.kvBytes;   // key + value, every layer
  }
  function kvRoom(gpu, model, prec, overheadGiB) {
    var cap = gpu.memoryGB * GiB;
    var weights = weightBytes(model, prec);
    var over = overheadGiB * GiB;
    var room = cap - weights - over;
    return {
      cap: cap, weights: weights, over: over, room: room,
      fits: room > 0,
      tokens: room > 0 ? Math.floor(room / kvPerToken(model)) : 0
    };
  }
  function fmtGiB(bytes) {
    var g = bytes / GiB;
    return (g >= 100 ? String(Math.round(g)) : g.toFixed(1)) + " GiB";
  }
  function fmtCount(n) {
    if (n < 100) return String(n);
    return Number(n.toPrecision(3)).toLocaleString("en-US");
  }
  function fmtGBRead(bytes) {
    var gb = bytes / 1e9;
    if (gb >= 100) return String(Math.round(gb));
    if (gb >= 10) return gb.toFixed(1);
    return gb.toFixed(2);
  }
  function setBasis(root, sel, fraction) {
    var el = root.querySelector(sel);
    if (el) el.style.flexBasis = (Math.max(0, Math.min(1, fraction)) * 100).toFixed(3) + "%";
  }
  function tokensLabel(n) { return n.toLocaleString("en-US") + " tokens"; }

  /* ---------- widget 5: fill the GPU ---------- */

  function memoryFill(root) {
    var slider = root.querySelector('input[type="range"]');
    var fitsBlock = root.querySelector('[data-out="fits"]');
    var nofit = root.querySelector('[data-out="nofit"]');
    var verdict = root.querySelector('[data-out="verdict"]');

    function render() {
      var gpu = byId(D.gpus, checkedValue(root, "mf-gpu"));
      var model = byId(D.models, checkedValue(root, "mf-model"));
      var prec = byId(D.precisions, checkedValue(root, "mf-prec"));
      var over = Number(checkedValue(root, "mf-over"));
      if (!gpu || !model || !prec || !slider) return;

      var len = sliderToTokens(Number(slider.value));
      setText(root, '[data-val="len"]', tokensLabel(len));
      slider.setAttribute("aria-valuetext", tokensLabel(len));

      var b = kvRoom(gpu, model, prec, over);
      if (!b.fits) {
        fitsBlock.hidden = true;
        nofit.hidden = false;
        nofit.textContent = model.name + "'s weights in " + prec.name + " take " + fmtGiB(b.weights) +
          ". With " + fmtGiB(b.over) + " of overhead they don't fit in the " + gpu.name + "'s " +
          gpu.memoryGB + " GiB. Choose smaller weights, a bigger GPU, or split the model across " +
          "several GPUs (Lesson 0.4).";
        return;
      }
      fitsBlock.hidden = false;
      nofit.hidden = true;

      setBasis(root, '[data-seg="weights"]', b.weights / b.cap);
      setBasis(root, '[data-seg="over"]', b.over / b.cap);
      setBasis(root, '[data-seg="kv"]', b.room / b.cap);
      setText(root, '[data-val="cap"]', gpu.memoryGB + " GiB");
      setText(root, '[data-val="weights"]', fmtGiB(b.weights));
      setText(root, '[data-val="over"]', fmtGiB(b.over));
      setText(root, '[data-val="kv"]', fmtGiB(b.room));

      var perTok = kvPerToken(model);
      var convs = Math.floor(b.tokens / len);
      setText(root, '[data-val="room"]', fmtGiB(b.room));
      setText(root, '[data-val="tokens"]', fmtCount(b.tokens));
      setText(root, '[data-val="convs"]', String(convs));
      setText(root, '[data-val="pertok"]', Math.round(perTok / 1024) + " KiB");

      var maxLen = model.config.maxLen;
      var need = fmtGiB(maxLen * perTok);
      verdict.textContent = "";
      var lead = document.createElement("strong");
      lead.textContent = convs >= 1
        ? convs + (convs === 1 ? " conversation" : " conversations") + " of " + tokensLabel(len) +
          (convs === 1 ? " fits at once." : " fit at once.")
        : "Not even one conversation of " + tokensLabel(len) + " fits.";
      verdict.appendChild(lead);
      verdict.appendChild(document.createTextNode(
        b.tokens >= maxLen
          ? " vLLM would start with its default maximum length of " + tokensLabel(maxLen) +
            ": one conversation that long needs " + need + "."
          : " vLLM would refuse to start with its default maximum length of " + tokensLabel(maxLen) +
            ", which needs " + need + " for one conversation, until you lower the maximum to about " +
            fmtCount(b.tokens) + " tokens."));
    }

    root.addEventListener("input", render);
    root.addEventListener("change", render);
    render();
  }

  /* ---------- widget 6: what each decode step reads ---------- */

  function stepReads(root) {
    var slider = root.querySelector('input[type="range"]');
    var model = byId(D.models, root.getAttribute("data-model") || "qwen3-8b");
    var prec = byId(D.precisions, "bf16");
    var over = Number(root.getAttribute("data-overhead") || 2.5);
    var c = model.config;
    var weightsRead = model.readParams * D.bytesPerParam;            // as in Lesson 0.1
    var perTok = kvPerToken(model);
    var verdict = root.querySelector('[data-out="verdict"]');

    function render(e) {
      var gpu = byId(D.gpus, checkedValue(root, "sr-gpu"));
      var len = Number(checkedValue(root, "sr-len"));
      if (!gpu || !len || !slider) return;

      var maxUsers = Math.max(1, Math.floor(kvRoom(gpu, model, prec, over).tokens / len));
      slider.max = String(maxUsers);
      // A new GPU or length starts full; the slider then explores smaller batches.
      if (!e || e.target !== slider) slider.value = String(maxUsers);
      var users = Math.min(maxUsers, Math.max(1, Number(slider.value)));

      var label = users + (users === 1 ? " user" : " users") + (users === maxUsers ? " (the most that fit)" : "");
      setText(root, '[data-val="users"]', label);
      slider.setAttribute("aria-valuetext", label);

      var kvRead = users * len * perTok;
      var total = weightsRead + kvRead;
      var memMs = total / (gpu.bandwidthGBs * 1e9) * 1e3;
      var flops = users * (2 * model.readParams + 4 * c.heads * c.headDim * c.layers * len);
      var cmpMs = flops / (gpu.bf16TFLOPS * 1e12) * 1e3;
      var stepMs = Math.max(memMs, cmpMs);
      var plain = step(gpu, model, users);                            // Lesson 0.1: weights only

      setBasis(root, '[data-seg="weights"]', weightsRead / total);
      setBasis(root, '[data-seg="kv"]', kvRead / total);
      setText(root, '[data-val="wread"]', fmtGBRead(weightsRead) + " GB");
      setText(root, '[data-val="kvread"]', fmtGBRead(kvRead) + " GB");
      setText(root, '[data-val="total"]', fmtGBRead(total));
      setText(root, '[data-val="step"]', fmtMs(stepMs));
      setText(root, '[data-val="each"]', "~" + fmtRate(1000 / stepMs));
      setText(root, '[data-val="all"]', "~" + fmtRate(users * 1000 / stepMs));

      verdict.textContent = "";
      var lead = document.createElement("strong");
      lead.textContent = "The KV cache is " + Math.round(kvRead / total * 100) + "% of what each step reads.";
      verdict.appendChild(lead);
      verdict.appendChild(document.createTextNode(
        " Ignoring it, as Lesson 0.1's batching explorer does, would predict " + fmtMs(plain.stepMs) +
        " ms per step and ~" + fmtRate(plain.totalRate) + " tokens/s in total."));
    }

    root.addEventListener("input", render);
    root.addEventListener("change", render);
    render();
  }

  /* ---------- GPUs talking (Lesson 0.4) ----------
     time of one exchange = fixed delay + bytes each GPU sends / link speed each way.
     The fixed delay is the reader's guess; link speeds come from LAB_DATA.links. */

  function fmtTime(us) {
    if (us < 100) return us.toFixed(1) + " µs";
    if (us < 1000) return Math.round(us) + " µs";
    if (us < 1e6) return fmtMs(us / 1000) + " ms";
    return (us / 1e6).toFixed(1) + " s";
  }
  function fmtBytes(b) {
    if (b < 1048576) { var k = b / 1024; return (k < 10 ? k.toFixed(1) : String(Math.round(k))) + " KiB"; }
    var m = b / 1048576; return (m < 10 ? m.toFixed(1) : String(Math.round(m))) + " MiB";
  }

  /* ---------- widget 7: one exchange, delay or size? ---------- */

  function exchangeTime(root) {
    var slider = root.querySelector('input[type="range"]');
    var model = byId(D.models, root.getAttribute("data-model") || "qwen3-32b");
    var perToken = model.config.hidden * D.bytesPerParam;     // one vector of the stream
    var exchanges = 2 * model.config.layers;                  // two per layer
    var verdict = root.querySelector('[data-out="verdict"]');

    function render() {
      var link = byId(D.links, checkedValue(root, "et-link"));
      var delay = Number(checkedValue(root, "et-delay"));
      if (!link || !slider) return;
      var tokens = sliderToTokens(Number(slider.value));
      var label = tokens.toLocaleString("en-US") + (tokens === 1 ? " token" : " tokens");
      setText(root, '[data-val="tokens"]', label);
      slider.setAttribute("aria-valuetext", label);

      var bytes = tokens * perToken;                          // two GPUs: each sends the full vector once
      var moveUs = bytes / (link.eachWayGBs * 1e9) * 1e6;
      var totalUs = delay + moveUs;
      var share = delay / totalUs;

      setBasis(root, '[data-seg="wait"]', share);
      setBasis(root, '[data-seg="move"]', 1 - share);
      setText(root, '[data-val="wait"]', fmtTime(delay));
      setText(root, '[data-val="move"]', fmtTime(moveUs));
      setText(root, '[data-val="bytes"]', fmtBytes(bytes));
      setText(root, '[data-val="one"]', fmtTime(totalUs));
      setText(root, '[data-val="all"]', fmtTime(totalUs * exchanges));

      verdict.textContent = "";
      var lead = document.createElement("strong");
      lead.textContent = share >= 0.5
        ? "The fixed delay is " + Math.round(share * 100) + "% of this exchange, so its size barely matters."
        : "Moving the data is " + Math.round((1 - share) * 100) + "% of this exchange, so the link's speed matters most.";
      verdict.appendChild(lead);
      verdict.appendChild(document.createTextNode(
        " All " + exchanges + " exchanges in one pass through " + model.name + " take " + fmtTime(totalUs * exchanges) + "."));
    }

    root.addEventListener("input", render);
    root.addEventListener("change", render);
    render();
  }

  /* ---------- widget 8: four A30s or one H100? ---------- */

  function splitCompare(root) {
    var model = byId(D.models, root.getAttribute("data-model") || "qwen3-32b");
    var a30 = byId(D.gpus, "a30"), h100 = byId(D.gpus, "h100");
    var pcie = byId(D.links, "pcie4"), net = byId(D.links, "net25");
    var readBytes = model.readParams * D.bytesPerParam;
    var S = model.config.hidden * D.bytesPerParam;            // one user's vector per exchange
    var L = model.config.layers;
    var verdict = root.querySelector('[data-out="verdict"]');
    var h100Ms = readBytes / (h100.bandwidthGBs * 1e9) * 1e3;

    function exUs(delayUs, gpus, link) {                      // one all-reduce, one user
      return delayUs + 2 * (gpus - 1) / gpus * S / (link.eachWayGBs * 1e9) * 1e6;
    }

    function render() {
      var layout = checkedValue(root, "sc-layout");
      var dIn = Number(checkedValue(root, "sc-in"));
      var dNet = Number(checkedValue(root, "sc-net"));
      var quarterMs = readBytes / 4 / (a30.bandwidthGBs * 1e9) * 1e3;
      var r = { read: quarterMs, ex: 0, nIn: 0, nNet: 0 };

      if (layout === "h100") {
        r.read = h100Ms;
      } else if (layout === "tp4") {
        r.nIn = 2 * L;
        r.ex = r.nIn * exUs(dIn, 4, pcie) / 1e3;
      } else if (layout === "tp2pp2") {
        r.read = 2 * quarterMs;                                 // the two stages take turns
        r.nIn = 2 * L;                                          // 64 in each stage
        r.nNet = 1;                                             // one hand-off between machines
        r.ex = (r.nIn * exUs(dIn, 2, pcie) + (dNet + 2 * S / (net.eachWayGBs * 1e9) * 1e6)) / 1e3;
      } else {                                                  // tensor 4 across two machines
        r.nNet = 2 * L;
        r.ex = r.nNet * exUs(dNet, 4, net) / 1e3;
      }
      var stepMs = r.read + r.ex;

      setBasis(root, '[data-seg="read"]', r.read / stepMs);
      setBasis(root, '[data-seg="ex"]', r.ex / stepMs);
      setText(root, '[data-val="read"]', fmtMs(r.read) + " ms");
      setText(root, '[data-val="ex"]', r.ex > 0 ? fmtMs(r.ex) + " ms" : "none");
      setText(root, '[data-val="step"]', fmtMs(stepMs));
      setText(root, '[data-val="rate"]', "~" + fmtRate(1000 / stepMs));
      setText(root, '[data-val="nin"]', String(r.nIn));
      setText(root, '[data-val="nnet"]', String(r.nNet));

      verdict.textContent = "";
      var lead = document.createElement("strong");
      var h100Rate = "~" + fmtRate(1000 / h100Ms) + " tokens/s";
      if (layout === "h100") {
        lead.textContent = "The reference: one GPU, no exchanges, " + h100Rate + " for one user.";
        verdict.appendChild(lead);
        return;
      }
      var faster = stepMs < h100Ms;
      lead.textContent = "~" + fmtRate(1000 / stepMs) + " tokens/s for one user: " +
        (faster ? "faster" : "slower") + " than one H100 (" + h100Rate + ").";
      verdict.appendChild(lead);
      var note = "";
      if (layout === "tp4") {
        var tieUs = (h100Ms - quarterMs) * 1e3 / (2 * L) - (exUs(0, 4, pcie));   // delay at which the two match
        note = " The two tie when each exchange takes about " + Math.round(tieUs) + "\u00a0µs.";
      }
      else if (layout === "tp2pp2") note = " The two stages take turns, so every token waits for both stages' reading, " +
        "and more users don't change that while reading weights sets the pace.";
      else note = " Every one of the " + r.nNet + " exchanges waits on the network.";
      verdict.appendChild(document.createTextNode(note));
    }

    root.addEventListener("change", render);
    render();
  }

  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll('[data-widget="token-clock"]').forEach(tokenClock);
    document.querySelectorAll('[data-widget="batch-explorer"]').forEach(batchExplorer);
    document.querySelectorAll('[data-widget="param-map"]').forEach(paramMap);
    document.querySelectorAll('[data-widget="prompt-growth"]').forEach(promptGrowth);
    document.querySelectorAll('[data-widget="memory-fill"]').forEach(memoryFill);
    document.querySelectorAll('[data-widget="step-reads"]').forEach(stepReads);
    document.querySelectorAll('[data-widget="exchange-time"]').forEach(exchangeTime);
    document.querySelectorAll('[data-widget="split-compare"]').forEach(splitCompare);
  });

  window.LabWidgets = { step: step, fmtMs: fmtMs, fmtRate: fmtRate, countParams: countParams,
                        weightBytes: weightBytes, kvPerToken: kvPerToken, kvRoom: kvRoom };
})();
