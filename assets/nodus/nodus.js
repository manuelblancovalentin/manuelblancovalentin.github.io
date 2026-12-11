/* Nodus-only progressive enhancement. Content, navigation and examples work without JavaScript. */
(function () {
  "use strict";
  const root = document.querySelector(".nodus-page");
  if (!root) return;
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
  const announce = root.querySelector("[data-nd-announcement]");
  let announceTimer;
  function say(message) {
    announce.textContent = message;
    announce.classList.add("is-visible");
    clearTimeout(announceTimer);
    announceTimer = setTimeout(function () { announce.classList.remove("is-visible"); }, 2400);
  }

  root.querySelectorAll("[data-nd-copy]").forEach(function (button) {
    button.addEventListener("click", async function () {
      const target = document.getElementById(button.dataset.ndCopy);
      const value = target.textContent.trim();
      try {
        if (navigator.clipboard && window.isSecureContext) {
          await navigator.clipboard.writeText(value);
        } else {
          const field = document.createElement("textarea");
          field.value = value;
          field.style.cssText = "position:fixed;left:-9999px;top:0";
          root.appendChild(field);
          field.select();
          const copied = document.execCommand("copy");
          field.remove();
          button.focus({preventScroll: true});
          if (!copied) throw new Error("Copy not available");
        }
        say("Copied to clipboard");
      } catch (_) {
        const selection = window.getSelection();
        const range = document.createRange();
        range.selectNodeContents(target);
        selection.removeAllRanges();
        selection.addRange(range);
        say("Command selected. Press Ctrl+C or ⌘C to copy.");
      }
    });
  });

  root.querySelectorAll("[data-nd-install]").forEach(function (button) {
    button.addEventListener("click", function () {
      root.querySelectorAll("[data-nd-install]").forEach(function (tab) {
        const active = tab === button;
        tab.classList.toggle("is-active", active);
        tab.setAttribute("aria-pressed", String(active));
      });
      root.querySelectorAll("[data-nd-install-panel]").forEach(function (panel) {
        panel.hidden = panel.dataset.ndInstallPanel !== button.dataset.ndInstall;
      });
    });
  });

  const demoButtons = root.querySelectorAll("[data-nd-demo]");
  const panels = root.querySelectorAll("[data-nd-panel]");
  const terminal = root.querySelector("[data-nd-terminal]");
  const commandLabel = root.querySelector("[data-nd-demo-command]");
  const videos = root.querySelectorAll("video");
  const visibleVideos = new Set();
  const pausedByVisitor = new WeakSet();
  function syncDemoPlayback() {
    videos.forEach(function (video) {
      if (document.hidden || video.closest("[data-nd-panel]").hidden || !visibleVideos.has(video)) {
        video.pause();
      } else if (!reduce.matches && !pausedByVisitor.has(video)) {
        video.muted = true;
        video.play().catch(function () {});
      }
    });
  }
  demoButtons.forEach(function (button) {
    button.addEventListener("click", function () {
      demoButtons.forEach(function (tab) {
        const active = tab === button;
        tab.classList.toggle("is-active", active);
        tab.setAttribute("aria-pressed", String(active));
      });
      panels.forEach(function (panel) {
        const active = panel.dataset.ndPanel === button.dataset.ndDemo;
        panel.hidden = !active;
        panel.classList.toggle("is-active", active);
        const video = panel.querySelector("video");
        video.pause();
        if (active) {
          video.currentTime = 0;
          pausedByVisitor.delete(video);
        }
      });
      terminal.dataset.ndActiveDemo = button.dataset.ndDemo;
      commandLabel.textContent = button.dataset.ndDemo === "cli" ? "nodus submit · ls · tree · logs" : "nodus watch";
      syncDemoPlayback();
    });
  });
  const visibilityObserver = new IntersectionObserver(function (entries) {
    entries.forEach(function (entry) {
      if (entry.isIntersecting) visibleVideos.add(entry.target);
      else visibleVideos.delete(entry.target);
    });
    syncDemoPlayback();
  }, {threshold: 0.05});
  videos.forEach(function (video) { visibilityObserver.observe(video); });
  videos.forEach(function (video) {
    function togglePlayback() {
      if (video.paused) {
        pausedByVisitor.delete(video);
        video.play().catch(function () {});
      } else {
        pausedByVisitor.add(video);
        video.pause();
      }
    }
    function labelPlayback() {
      video.setAttribute("aria-label", (video.paused ? "Play " : "Pause ") + video.dataset.ndRecording + " animation");
    }
    video.addEventListener("click", togglePlayback);
    video.addEventListener("keydown", function (event) {
      if (event.key === " " || event.key === "Enter") {
        event.preventDefault();
        togglePlayback();
      }
    });
    video.addEventListener("play", labelPlayback);
    video.addEventListener("pause", labelPlayback);
  });
  document.addEventListener("visibilitychange", function () {
    root.classList.toggle("nd-motion-paused", document.hidden);
    syncDemoPlayback();
  });

  const documentation = root.querySelector(".nd-docs-article");
  if (documentation) {
    documentation.querySelectorAll("pre, table").forEach(function (region) { region.tabIndex = 0; });
  }

  const hero = root.querySelector("[data-nd-hero]");
  if (!hero) return;
  const depth = root.querySelector("[data-nd-depth]");
  const strands = Array.from(root.querySelectorAll("[data-nd-strands] path"));
  const initial = strands.map(function (path) {
    return path.getAttribute("d").match(/-?\d+(?:\.\d+)?/g).map(Number);
  });
  let heroVisible = true;
  let frame = 0;
  let pointerX = 0;
  let pointerY = 0;
  const clamp = function (n) { return Math.max(0, Math.min(1, n)); };
  function draw() {
    frame = 0;
    if (reduce.matches || !heroVisible || document.hidden) return;
    const rect = hero.getBoundingClientRect();
    const progress = clamp(-rect.top / Math.max(1, rect.height * 0.9));
    const eased = progress * progress * (3 - 2 * progress);
    depth.style.transform = "translate3d(" + pointerX.toFixed(2) + "px," + pointerY.toFixed(2) + "px,0)";
    strands.forEach(function (path, index) {
      const offset = (index % 3 - 1) * 8;
      const branch = index < 6 ? 0 : 1;
      // Cubic + smooth cubic, from the original knot-inspired curve to a quiet graph connection.
      const target = [-100, 680 + offset, 220, 680 + offset, 450, 730 + offset, 720, 730 + offset, 1180, 730 + offset, 1580, 680 + branch * 65 + offset];
      const values = initial[index].map(function (start, i) { return (start + (target[i] - start) * eased).toFixed(1); });
      path.setAttribute("d", "M" + values[0] + " " + values[1] + "C" + values.slice(2, 8).join(" ") + "S" + values.slice(8).join(" "));
    });
  }
  function schedule() { if (!frame && !reduce.matches && heroVisible) frame = requestAnimationFrame(draw); }
  const heroObserver = new IntersectionObserver(function (entries) {
    heroVisible = entries[0].isIntersecting;
    hero.classList.toggle("nd-out-of-view", !heroVisible);
    if (heroVisible) schedule();
  });
  heroObserver.observe(hero);
  window.addEventListener("scroll", schedule, {passive: true});
  window.addEventListener("resize", schedule, {passive: true});
  if (window.matchMedia("(hover:hover) and (pointer:fine)").matches) {
    hero.addEventListener("pointermove", function (event) {
      const rect = hero.getBoundingClientRect();
      pointerX = ((event.clientX - rect.left) / rect.width - 0.5) * 12;
      pointerY = ((event.clientY - rect.top) / rect.height - 0.5) * 12;
      schedule();
    }, {passive: true});
    hero.addEventListener("pointerleave", function () { pointerX = 0; pointerY = 0; schedule(); });
  }
  reduce.addEventListener("change", function () {
    if (reduce.matches) {
      depth.style.transform = "";
      strands.forEach(function (path, i) {
        const v = initial[i];
        path.setAttribute("d", "M" + v[0] + " " + v[1] + "C" + v.slice(2, 8).join(" ") + "S" + v.slice(8).join(" "));
      });
      videos.forEach(function (video) { video.pause(); });
    } else schedule();
    syncDemoPlayback();
  });
  // Enhanced in-page navigation respects reduced motion; native anchors remain the fallback.
  root.querySelectorAll('a[href^="#"]').forEach(function (link) {
    link.addEventListener("click", function (event) {
      const target = document.querySelector(link.getAttribute("href"));
      if (!target) return;
      event.preventDefault();
      target.scrollIntoView({behavior: reduce.matches ? "instant" : "smooth", block: "start"});
      history.replaceState(null, "", link.getAttribute("href"));
      if (link.classList.contains("nd-skip")) {
        target.tabIndex = -1;
        target.focus({preventScroll: true});
      }
    });
  });
})();
