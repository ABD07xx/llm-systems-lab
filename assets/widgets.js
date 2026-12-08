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
      weightsGB: model.totalParams * D.bytesPerParam / 1e9,
      fits: model.totalParams * D.bytesPerParam / 1e9 < gpu.memoryGB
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

  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll('[data-widget="token-clock"]').forEach(tokenClock);
    document.querySelectorAll('[data-widget="batch-explorer"]').forEach(batchExplorer);
  });

  window.LabWidgets = { step: step, fmtMs: fmtMs, fmtRate: fmtRate };
})();
