/* LLM Systems Lab — page behaviour shared by every page.
   Theme toggle, mobile contents drawer, "you are here" in the contents,
   and pop-up definitions for glossary terms. No dependencies. */
(function () {
  "use strict";

  var root = document.documentElement;
  var STORAGE_KEY = "lab-theme";

  function storedTheme() {
    try { return localStorage.getItem(STORAGE_KEY); } catch (e) { return null; }
  }
  function storeTheme(value) {
    try { localStorage.setItem(STORAGE_KEY, value); } catch (e) { /* private mode: ignore */ }
  }
  function currentTheme() {
    var set = root.getAttribute("data-theme");
    if (set) return set;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  /* Apply a saved or requested theme as early as possible. ?theme=dark|light wins. */
  (function applyInitialTheme() {
    var param = null;
    try { param = new URLSearchParams(window.location.search).get("theme"); } catch (e) { /* old browser */ }
    var theme = param === "dark" || param === "light" ? param : storedTheme();
    if (theme === "dark" || theme === "light") root.setAttribute("data-theme", theme);
  })();

  function initThemeToggle() {
    var button = document.querySelector("[data-theme-toggle]");
    if (!button) return;
    function label() {
      button.textContent = currentTheme() === "dark" ? "Light mode" : "Dark mode";
    }
    label();
    button.addEventListener("click", function () {
      var next = currentTheme() === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      storeTheme(next);
      label();
    });
  }

  function initNavToggle() {
    var button = document.querySelector("[data-nav-toggle]");
    if (!button) return;
    button.addEventListener("click", function () {
      var open = document.body.classList.toggle("nav-open");
      button.setAttribute("aria-expanded", open ? "true" : "false");
    });
    document.querySelectorAll(".rail a").forEach(function (link) {
      link.addEventListener("click", function () {
        document.body.classList.remove("nav-open");
        button.setAttribute("aria-expanded", "false");
      });
    });
  }

  /* Highlight the section currently being read in the "On this page" list. */
  function initScrollSpy() {
    var links = Array.prototype.slice.call(document.querySelectorAll(".rail [data-spy] a"));
    if (!links.length || !("IntersectionObserver" in window)) return;
    var byId = {};
    links.forEach(function (a) { byId[a.getAttribute("href").slice(1)] = a; });
    var visible = {};
    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) { visible[e.target.id] = e.isIntersecting; });
      var first = null;
      links.forEach(function (a) {
        var id = a.getAttribute("href").slice(1);
        if (!first && visible[id]) first = a;
      });
      if (first) {
        links.forEach(function (a) { a.classList.toggle("is-active", a === first); });
      }
    }, { rootMargin: "0px 0px -65% 0px" });
    Object.keys(byId).forEach(function (id) {
      var section = document.getElementById(id);
      if (section) observer.observe(section);
    });
  }

  /* Glossary terms: <span class="term" title="definition">word</span>.
     Without scripts the browser's own title tooltip still works. */
  function initTerms() {
    var terms = document.querySelectorAll(".term[title]");
    if (!terms.length) return;
    var tip = document.createElement("div");
    tip.className = "tip";
    tip.setAttribute("role", "tooltip");
    tip.id = "term-tip";
    tip.hidden = true;
    document.body.appendChild(tip);

    function show(el) {
      tip.textContent = el.getAttribute("data-def");
      tip.hidden = false;
      var r = el.getBoundingClientRect();
      var top = window.scrollY + r.bottom + 8;
      var left = window.scrollX + r.left;
      var maxLeft = window.scrollX + document.documentElement.clientWidth - tip.offsetWidth - 12;
      tip.style.top = top + "px";
      tip.style.left = Math.max(12, Math.min(left, maxLeft)) + "px";
      el.setAttribute("aria-describedby", "term-tip");
    }
    function hide(el) {
      tip.hidden = true;
      if (el) el.removeAttribute("aria-describedby");
    }
    terms.forEach(function (el) {
      el.setAttribute("data-def", el.getAttribute("title"));
      el.removeAttribute("title");
      el.setAttribute("tabindex", "0");
      el.addEventListener("mouseenter", function () { show(el); });
      el.addEventListener("mouseleave", function () { hide(el); });
      el.addEventListener("focus", function () { show(el); });
      el.addEventListener("blur", function () { hide(el); });
    });
    document.addEventListener("keydown", function (e) { if (e.key === "Escape") hide(); });
  }

  document.addEventListener("DOMContentLoaded", function () {
    initThemeToggle();
    initNavToggle();
    initScrollSpy();
    initTerms();
  });
})();
