/* WorldRUA project page. Progressive enhancement only: the page reads fine without this file. */
(function () {
  "use strict";
  var reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
  var narrow = window.matchMedia("(max-width: 720px)");
  var $ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };

  /* ── nav: hairline once scrolled, current section ── */
  var nav = document.querySelector(".nav");
  var onScroll = function () { nav.classList.toggle("stuck", window.scrollY > 8); };
  onScroll();
  window.addEventListener("scroll", onScroll, { passive: true });

  var links = $(".nav nav a");
  if ("IntersectionObserver" in window) {
    var spy = new IntersectionObserver(function (es) {
      es.forEach(function (e) {
        if (!e.isIntersecting) return;
        links.forEach(function (a) {
          if (a.getAttribute("href") === "#" + e.target.id) a.setAttribute("aria-current", "true");
          else a.removeAttribute("aria-current");
        });
      });
    }, { rootMargin: "-45% 0px -50% 0px" });
    $("main section").forEach(function (sec) { spy.observe(sec); });   // sections without a nav link clear the highlight
  }

  /* ── reveal on scroll: headings and blocks below the hero rise in as they arrive ── */
  $("main section:not(.hero) h2, .bridge, .fcopy > *, .loop-cap, .tabs, .moment .stage, .moment .story, .harness .sub, .closer-copy .actions, .closer-copy .paper, .bib").forEach(function (el) { el.classList.add("reveal"); });
  $(".reveal").forEach(function (el) {
    var sibs = Array.prototype.filter.call(el.parentNode.children, function (x) { return x.classList.contains("reveal"); });
    el.style.setProperty("--rd", Math.min(sibs.indexOf(el), 4));
  });
  var reveals = $(".reveal");
  if ("IntersectionObserver" in window && !reduce.matches) {
    var ro = new IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add("in"); ro.unobserve(e.target); } });
    }, { rootMargin: "0px 0px -8% 0px", threshold: 0.12 });
    reveals.forEach(function (el) { ro.observe(el); });
  } else {
    reveals.forEach(function (el) { el.classList.add("in"); });
  }

  /* ── clips: looping, muted, play only while on screen; pause button; no autoplay under reduced motion ── */
  var clips = $("[data-clip]").map(function (root) {
    var c = { root: root, wide: root.querySelector(".v-wide"), tall: root.querySelector(".v-tall"), btn: root.querySelector(".clip-toggle"), seen: false, userPaused: false };
    c.active = function () { return narrow.matches ? c.tall : c.wide; };
    c.other = function () { return narrow.matches ? c.wide : c.tall; };
    c.sync = function () {
      var v = c.active(), o = c.other();
      if (!o.paused) o.pause();
      var want = c.seen && !c.userPaused && !reduce.matches && !root.closest("[hidden]");
      if (want) { var p = v.play(); if (p && p.catch) p.catch(function () { v.controls = true; }); }
      else if (!v.paused) v.pause();
      c.btn.setAttribute("aria-pressed", String(c.userPaused));
      c.btn.querySelector(".lbl").textContent = c.userPaused ? "Play" : "Pause";
    };
    [c.wide, c.tall].forEach(function (v) {
      v.muted = true;
      if (!reduce.matches) v.controls = false;
      v.addEventListener("click", function () { if (!v.controls) { c.userPaused = !c.userPaused; c.sync(); } });
    });
    if (!reduce.matches) c.btn.hidden = false;
    c.btn.addEventListener("click", function () { c.userPaused = !c.userPaused; c.sync(); });
    return c;
  });
  if ("IntersectionObserver" in window) {
    var vo = new IntersectionObserver(function (es) {
      es.forEach(function (e) {
        var c = clips.filter(function (k) { return k.root === e.target; })[0];
        c.seen = e.isIntersecting; c.sync();
      });
    }, { threshold: 0.3 });
    clips.forEach(function (c) { vo.observe(c.root); });
  } else {
    clips.forEach(function (c) { c.seen = true; c.sync(); });
  }
  var resync = function () { clips.forEach(function (c) { c.sync(); }); };
  if (narrow.addEventListener) { narrow.addEventListener("change", resync); reduce.addEventListener("change", resync); }
  document.addEventListener("visibilitychange", function () { if (!document.hidden) resync(); });

  /* ── tabs (the four runs): the selected clip plays through, then the next one takes over ── */
  $("[role=tablist]").forEach(function (list) {
    var tabs = $("[role=tab]", list);
    var select = function (tab, focus) {
      tabs.forEach(function (t) {
        var on = t === tab;
        t.setAttribute("aria-selected", String(on));
        t.tabIndex = on ? 0 : -1;
        var panel = document.getElementById(t.getAttribute("aria-controls"));
        panel.hidden = !on;
        if (on) { t.style.setProperty("--p", 0); $("video", panel).forEach(function (v) { if (v.readyState > 0) v.currentTime = 0; }); }
      });
      if (focus) tab.focus();
      resync();
    };
    tabs.forEach(function (t, i) {
      t.addEventListener("click", function () { select(t); });
      t.addEventListener("keydown", function (e) {
        var k = e.key, n = tabs.length, j = -1;
        if (k === "ArrowRight" || k === "ArrowDown") j = (i + 1) % n;
        else if (k === "ArrowLeft" || k === "ArrowUp") j = (i + n - 1) % n;
        else if (k === "Home") j = 0;
        else if (k === "End") j = n - 1;
        if (j >= 0) { e.preventDefault(); select(tabs[j], true); }
      });
    });
    tabs.forEach(function (t, i) {
      $("video", document.getElementById(t.getAttribute("aria-controls"))).forEach(function (v) {
        var fill = function () { if (v.duration) t.style.setProperty("--p", (v.currentTime / v.duration).toFixed(4)); };
        var tick = function () { fill(); if (!v.paused && !v.ended) requestAnimationFrame(tick); };
        v.addEventListener("play", function () { requestAnimationFrame(tick); });
        v.addEventListener("timeupdate", fill);
        if (!reduce.matches) {
          v.loop = false;
          v.addEventListener("ended", function () { if (t.getAttribute("aria-selected") === "true") select(tabs[(i + 1) % tabs.length]); });
        }
      });
    });
    select(tabs.filter(function (t) { return t.getAttribute("aria-selected") === "true"; })[0] || tabs[0]);
  });

  /* ── results: agent-model switch. Numbers are the published README tables, [OpenRUA, WorldRUA]. ── */
  var DATA = {
    opus:     { rt_mean: [74.0, 90.6], rt_rand: [65.6, 84.8], lp_succ: [63.6, 82.0], rt_min: [20.0, 8.0], lp_min: [31.1, 9.8],  lp_steps: [4452, 966],  lp_calls: [106.5, 25.8] },
    deepseek: { rt_mean: [33.0, 77.0], rt_rand: [30.0, 73.6], lp_succ: [46.6, 71.4], rt_min: [24.3, 9.5], lp_min: [35.5, 12.9], lp_steps: [5061, 1061], lp_calls: [111.6, 54.9] }
  };
  var fmt = function (v, metric, unit) {
    var s = metric === "lp_steps" ? Math.round(v).toLocaleString("en-US") : v.toFixed(1);
    return s + unit;
  };
  var seg = $(".seg button");
  seg.forEach(function (b) {
    b.addEventListener("click", function () {
      seg.forEach(function (x) { x.setAttribute("aria-pressed", String(x === b)); });
      var d = DATA[b.dataset.model];
      $(".pair[data-metric]").forEach(function (p) {
        var m = p.dataset.metric, max = parseFloat(p.dataset.max), unit = p.dataset.unit, v = d[m];
        var set = function (row, val) {
          row.querySelector("i").style.setProperty("--w", (val / max * 100).toFixed(1) + "%");
          row.querySelector("b").textContent = fmt(val, m, unit);
        };
        set(p.querySelector(".them"), v[0]); set(p.querySelector(".us"), v[1]);
      });
    });
  });

  /* ── captions: each clip narrates itself, on the panel the reader should be watching ── */
  $("[data-captions]").forEach(function (root) {
    var caps = JSON.parse(root.dataset.captions), el = root.querySelector(".cap"), cur = -2;
    var show = function (v) {
      var t = v.currentTime, k = -1;
      for (var i = 0; i < caps.length; i++) if (t >= caps[i][0]) k = i;
      if (k === cur) return;
      cur = k;
      if (k < 0) { el.hidden = true; return; }
      el.hidden = false; el.dataset.side = caps[k][1]; el.textContent = caps[k][2];
      el.classList.remove("pop"); void el.offsetWidth; el.classList.add("pop");
    };
    $("video", root).forEach(function (v) {
      var tick = function () { show(v); if (!v.paused && !v.ended) requestAnimationFrame(tick); };
      v.addEventListener("play", function () { requestAnimationFrame(tick); });
      v.addEventListener("timeupdate", function () { show(v); });
      v.addEventListener("seeked", function () { show(v); });
    });
  });

  /* ── under the hero film: light the verb the film is in (look, rehearse, act), and draw the film's rhythm as a
     strip of coloured segments with a playhead. Clicking the strip seeks. ── */
  $("[data-loopbar]").forEach(function (bar) {
    var marks = JSON.parse(bar.dataset.phases), total = parseFloat(bar.dataset.duration);
    var verbs = $(".verbs li", bar), track = bar.querySelector(".track"), head = track.querySelector(".head");
    var root = bar.parentNode.querySelector("[data-clip]"), vids = $("video", root), last = null, segs = [];
    marks.forEach(function (m, i) {
      var end = i + 1 < marks.length ? marks[i + 1][0] : total, el = document.createElement("span");
      el.dataset.phase = m[1]; el.style.setProperty("--f", (end - m[0]).toFixed(2));
      track.insertBefore(el, head); segs.push(el);
    });
    track.classList.add("ready");
    var show = function (v) {
      var t = v.currentTime, k = 0;
      for (var i = 0; i < marks.length; i++) if (t >= marks[i][0]) k = i;
      track.style.setProperty("--p", Math.max(0, Math.min(1, t / (v.duration || total))).toFixed(4));
      if (k === last) return;
      last = k; bar.classList.add("live");
      verbs.forEach(function (li) { li.classList.toggle("on", li.dataset.phase === marks[k][1]); });
      segs.forEach(function (el, i) { el.classList.toggle("past", i <= k); });
    };
    vids.forEach(function (v) {
      var tick = function () { show(v); if (!v.paused && !v.ended) requestAnimationFrame(tick); };
      v.addEventListener("play", function () { requestAnimationFrame(tick); });
      v.addEventListener("timeupdate", function () { show(v); });
      v.addEventListener("seeked", function () { show(v); });
    });
    var seek = function (e) {
      var r = track.getBoundingClientRect(), v = vids.filter(function (x) { return x.offsetParent !== null; })[0] || vids[0];
      var d = v.duration || total;
      v.currentTime = Math.max(0, Math.min(d - 0.05, (e.clientX - r.left) / r.width * d));
    };
    track.addEventListener("pointerdown", function (e) { track.setPointerCapture(e.pointerId); seek(e); });
    track.addEventListener("pointermove", function (e) { if (e.buttons) seek(e); });
  });

  /* ── the loop: an orb walks look → model → rehearse, goes back to look once ("in doubt"), then on to act ── */
  $("[data-cycle]").forEach(function (root) {
    var orb = root.querySelector(".orb"), els = $("[data-i]", root);
    var P = [[200, 50], [350, 200], [200, 350], [50, 200]];
    var LEGS = [[0, 1], [1, 2], [2, 0, 1], [0, 1], [1, 2], [2, 3], [3, 0]];   // third entry marks the look-again path
    var TRAVEL = 1300, DWELL = 900, leg = 0, t0 = 0, raf = 0, onscreen = false, last = -1;
    var set = function (i, doubt) {
      root.classList.toggle("doubt", !!doubt);
      if (i === last) return;
      last = i; root.classList.add("live");
      els.forEach(function (e) { e.classList.toggle("on", +e.dataset.i === i); });
    };
    var place = function (x, y) { orb.setAttribute("cx", x.toFixed(1)); orb.setAttribute("cy", y.toFixed(1)); };
    var frame = function (t) {
      raf = 0;
      if (!t0) t0 = t;
      var e = t - t0, L = LEGS[leg], a = L[0], b = L[1];
      if (e >= TRAVEL + DWELL) { leg = (leg + 1) % LEGS.length; t0 = t; e = 0; L = LEGS[leg]; a = L[0]; b = L[1]; }
      var k = Math.min(1, e / TRAVEL); k = k * k * (3 - 2 * k);
      if (L[2]) place(P[a][0] + (P[b][0] - P[a][0]) * k, P[a][1] + (P[b][1] - P[a][1]) * k);
      else {
        var th = (a * 90 + ((b - a + 4) % 4) * 90 * k) * Math.PI / 180;
        place(200 + 150 * Math.sin(th), 200 - 150 * Math.cos(th));
      }
      set(k < 0.5 ? a : b, L[2] && e < TRAVEL + DWELL * 0.6);
      if (onscreen && !reduce.matches) raf = requestAnimationFrame(frame); else t0 = 0;
    };
    var start = function () { if (!raf && onscreen && !reduce.matches) raf = requestAnimationFrame(frame); };
    els.forEach(function (el) {
      var i = +el.dataset.i;
      var pick = function () {
        for (var n = 0; n < LEGS.length; n++) if (LEGS[n][0] === i) { leg = n; break; }
        t0 = 0; place(P[i][0], P[i][1]); set(i, false); start();
      };
      el.addEventListener("click", pick);
    });
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (es) { onscreen = es[0].isIntersecting; start(); }, { threshold: 0.2 }).observe(root);
    } else { onscreen = true; start(); }
  });

  /* ── scroll progress ── */
  var bar = document.querySelector(".progress i");
  if (bar) {
    var tick = false;
    var prog = function () {
      tick = false;
      var max = document.documentElement.scrollHeight - window.innerHeight;
      bar.style.setProperty("--p", max > 0 ? (window.scrollY / max).toFixed(4) : 0);
    };
    window.addEventListener("scroll", function () { if (!tick) { tick = true; requestAnimationFrame(prog); } }, { passive: true });
    prog();
  }

  /* ── count-up: each number runs once, when it scrolls into view (the markup already holds the final value) ── */
  if (!reduce.matches && "IntersectionObserver" in window) {
    var run = function (el) {
      var end = parseFloat(el.dataset.count), dec = parseInt(el.dataset.dec || "0", 10), t0 = null, dur = 1300;
      var step = function (t) {
        if (t0 === null) t0 = t;
        var k = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - k, 4);
        el.textContent = (end * e).toFixed(dec);
        if (k < 1) requestAnimationFrame(step); else el.textContent = end.toFixed(dec);
      };
      el.textContent = (0).toFixed(dec);
      requestAnimationFrame(step);
    };
    var co = new IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting) { co.unobserve(e.target); run(e.target); } });
    }, { threshold: 0.6 });
    $("[data-count]").forEach(function (el) { co.observe(el); });
  }

  /* ── a soft light follows the pointer across the cards ── */
  if (window.matchMedia("(hover: hover)").matches) {
    $(".pillar").forEach(function (el) {
      el.classList.add("spot");
      el.addEventListener("pointermove", function (e) {
        var r = el.getBoundingClientRect();
        el.style.setProperty("--mx", (e.clientX - r.left).toFixed(0) + "px");
        el.style.setProperty("--my", (e.clientY - r.top).toFixed(0) + "px");
      });
      el.addEventListener("pointerleave", function () { el.style.setProperty("--mx", "-400px"); el.style.setProperty("--my", "-400px"); });
    });
  }

  /* ── lens: the reader's pointer is the camera, and the arm follows it.
     The arm is the robot's own sweep from the microwave film (52 film frames, cut out by site-build/render_lens.py):
     each row is [atlas x, y, w, h, frame x, y, camera x, y, fingertip x, y] in the 916x688 frame. ── */
  var ARM = [[0,0,75,81,299,0,335,11,335,12],[77,0,100,81,285,0,338,11,338,12],[179,0,204,80,173,0,275,11,274,12],[385,0,264,106,114,0,324,80,355,100],[651,0,304,133,68,0,300,93,347,124],[957,0,333,153,40,0,271,102,339,143],[1292,0,332,166,32,0,260,109,333,157],[1626,0,335,174,29,0,254,114,330,165],[0,176,335,181,28,0,249,118,328,173],[337,176,338,190,25,0,242,122,328,181],[677,176,338,206,24,0,229,131,327,197],[1017,176,333,228,28,0,227,152,346,212],[1352,176,330,250,32,0,223,169,328,241],[1684,176,326,269,37,0,221,188,337,257],[0,447,324,280,41,0,222,198,339,267],[326,447,323,285,43,0,224,203,340,271],[651,447,323,285,43,0,224,203,340,271],[976,447,323,285,43,0,224,203,340,271],[1301,447,326,279,41,0,222,197,339,266],[1629,447,328,265,38,0,222,184,337,254],[0,734,333,244,33,0,230,164,331,236],[335,734,336,215,28,0,224,134,334,205],[673,734,340,194,25,0,238,124,330,185],[1015,734,337,180,26,0,249,117,328,171],[1354,734,333,174,32,0,254,113,332,165],[1689,734,328,177,43,0,266,115,338,168],[0,980,320,182,63,0,280,117,352,173],[322,980,307,187,92,0,301,120,369,178],[631,980,288,192,133,0,328,122,393,184],[921,980,263,199,192,0,366,125,425,190],[1186,980,233,203,264,0,420,128,465,195],[1421,980,251,203,296,0,477,129,512,194],[1674,980,215,200,390,0,523,112,562,191],[0,1185,173,194,485,0,588,113,607,186],[175,1185,171,186,533,0,632,105,647,177],[348,1185,171,177,571,0,667,96,681,168],[521,1185,176,168,596,0,693,87,708,159],[699,1185,179,161,615,0,715,83,727,152],[880,1185,182,154,627,0,730,79,742,146],[1064,1185,183,152,634,0,738,78,750,143],[1249,1185,183,154,637,0,739,79,752,146],[1434,1185,183,163,636,0,734,82,751,155],[1619,1185,182,176,637,0,735,95,752,167],[1803,1185,181,192,637,0,735,111,752,184],[0,1381,179,213,637,0,734,132,750,204],[181,1381,199,237,614,0,732,156,748,228],[382,1381,201,258,608,0,729,177,744,249],[585,1381,198,273,606,0,725,192,741,265],[785,1381,196,284,605,0,722,203,737,275],[983,1381,193,290,605,0,720,209,735,282],[1178,1381,193,293,604,0,719,212,734,284],[1373,1381,193,293,604,0,719,212,734,284]];
  $("[data-lens]").forEach(function (fig) {
    var stage = fig.querySelector(".lens-stage"), lines = $(".lens-ray line", fig), camEl = fig.querySelector(".lens-cam");
    var cv = fig.querySelector(".lens-arm-cv"), still = fig.querySelector(".lens-arm"), ctx = cv.getContext && cv.getContext("2d");
    var FIRST = 16, START = 16, N = ARM.length, W = 916, H = 688;
    // where each pose is looking: a little beyond the fingertips, along the hand
    var AIM = ARM.map(function (f) {
      var dx = f[8] - f[6], dy = f[9] - f[7], L = Math.hypot(dx, dy);
      if (L < 20) { dx = 0; dy = 1; L = 1; }
      return [f[8] + dx / L * 110, f[9] + dy / L * 110];
    });
    var cur = { x: 0.46, y: 0.47 }, tgt = { x: 0.46, y: 0.47 }, user = false, idleAt = 0, onscreen = false, raf = 0;
    var idx = START, goal = START, drawn = -1, k = 1, atlas = null, ready = false, prev = 0;
    var path = [[0.30, 0.46], [0.78, 0.55], [0.52, 0.32], [0.15, 0.50], [0.64, 0.60]];
    var cost = function (i, px, py) { var dx = AIM[i][0] - px, dy = AIM[i][1] - py; return Math.sqrt(dx * dx + 0.5 * dy * dy); };
    var choose = function () {
      var px = tgt.x * W, py = tgt.y * H, best = goal, bc = cost(goal, px, py) - 14;        // stay put unless clearly better
      for (var i = FIRST; i < N; i++) { var c = cost(i, px, py); if (c < bc) { bc = c; best = i; } }
      goal = best;
    };
    var put = function () {
      var i0 = Math.floor(idx), i1 = Math.min(N - 1, i0 + 1), u = idx - i0;
      var cx = ARM[i0][6] + (ARM[i1][6] - ARM[i0][6]) * u, cy = ARM[i0][7] + (ARM[i1][7] - ARM[i0][7]) * u;
      fig.style.setProperty("--x", (cur.x * 100).toFixed(2) + "%");
      fig.style.setProperty("--y", (cur.y * 100).toFixed(2) + "%");
      fig.style.setProperty("--cx", (cx / W * 100).toFixed(2) + "%");
      fig.style.setProperty("--cy", (cy / H * 100).toFixed(2) + "%");
      fig.style.setProperty("--k", k.toFixed(3));
      camEl.classList.toggle("flip", cx / W * stage.clientWidth < 136);   // no room on the left: label goes right
      lines.forEach(function (l) {
        l.setAttribute("x1", cx.toFixed(1)); l.setAttribute("y1", cy.toFixed(1));
        l.setAttribute("x2", (cur.x * W).toFixed(1)); l.setAttribute("y2", (cur.y * H).toFixed(1));
      });
      var n = Math.round(idx);
      if (ready && n !== drawn) {
        var f = ARM[n]; drawn = n;
        ctx.clearRect(0, 0, W, H);
        ctx.drawImage(atlas, f[0], f[1], f[2], f[3], f[4], f[5], f[2], f[3]);
      }
    };
    var load = function () {
      if (atlas || !ctx) return;
      atlas = new Image();
      atlas.onload = function () { ready = true; cv.hidden = false; still.hidden = true; put(); };
      atlas.src = still.getAttribute("src").replace("lens-arm-still", "lens-arm");
    };
    var loop = function (t) {
      raf = 0;
      var dt = Math.min(50, prev ? t - prev : 16); prev = t;
      if (!user && !reduce.matches && t > idleAt) {
        var i = Math.floor(t / 2300) % path.length;
        tgt.x = path[i][0]; tgt.y = path[i][1];
      }
      var e = user ? 0.35 : 0.06;
      cur.x += (tgt.x - cur.x) * e; cur.y += (tgt.y - cur.y) * e;
      choose();
      var d = goal - idx, lim = reduce.matches ? N : dt * 0.052;                // about 52 film frames a second at most
      idx += Math.max(-lim, Math.min(lim, d * 0.3));
      if (Math.abs(goal - idx) < 0.02) idx = goal;
      var settle = 1 - Math.min(1, Math.abs(goal - idx) / 9);
      k += ((0.5 + 0.5 * settle) - k) * 0.25;                                  // the view opens up once the camera has arrived
      put();
      if (onscreen) raf = requestAnimationFrame(loop); else prev = 0;
    };
    var start = function () { if (!raf && onscreen) raf = requestAnimationFrame(loop); };
    var aim = function (e) {
      var r = stage.getBoundingClientRect();
      tgt.x = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
      tgt.y = Math.min(1, Math.max(0, (e.clientY - r.top) / r.height));
      user = true; start();
    };
    stage.addEventListener("pointermove", aim);
    stage.addEventListener("pointerdown", aim);
    var rest = function () { user = false; idleAt = performance.now() + 1600; };
    stage.addEventListener("pointerleave", rest);
    stage.addEventListener("pointercancel", rest);
    stage.addEventListener("pointerup", function (e) { if (e.pointerType !== "mouse") rest(); });
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (es) { onscreen = es[0].isIntersecting; if (onscreen) load(); start(); }, { threshold: 0.15, rootMargin: "200px 0px" }).observe(stage);
    } else { onscreen = true; load(); start(); }
    put();
  });

  /* ── feature 2: fade between the model after one glance and the model at the end of the task ── */
  $("[data-cmp]").forEach(function (fig) {
    var input = fig.querySelector("input"), auto = !reduce.matches, onscreen = false, raf = 0, t0 = 0;
    var set = function (v) { fig.style.setProperty("--t", (v / 100).toFixed(3)); fig.style.setProperty("--tp", v.toFixed(1) + "%"); };
    var stop = function () { auto = false; };
    input.addEventListener("input", function () { stop(); set(+input.value); });
    input.addEventListener("pointerdown", stop);
    input.addEventListener("keydown", stop);
    var tick = function (t) {
      raf = 0;
      if (!auto || !onscreen) { t0 = 0; return; }
      if (!t0) t0 = t;
      var ph = ((t - t0) % 6400) / 6400;                 // hold the glance, fade in, hold the end, fade back
      var v = ph < 0.2 ? 0 : ph < 0.44 ? (ph - 0.2) / 0.24 : ph < 0.82 ? 1 : 1 - (ph - 0.82) / 0.18;
      v = v * v * (3 - 2 * v) * 100;
      input.value = v; set(v);
      raf = requestAnimationFrame(tick);
    };
    var start = function () { if (!raf && auto && onscreen) raf = requestAnimationFrame(tick); };
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (es) { onscreen = es[0].isIntersecting; start(); }, { threshold: 0.35 }).observe(fig);
    } else { onscreen = true; start(); }
    set(+input.value);
  });

  /* ── copy BibTeX ── */
  $(".copy").forEach(function (b) {
    if (!navigator.clipboard) return;
    b.hidden = false;
    b.addEventListener("click", function () {
      navigator.clipboard.writeText(document.querySelector(b.dataset.copy).textContent.trim()).then(function () {
        b.textContent = "Copied"; setTimeout(function () { b.textContent = "Copy"; }, 1600);
      }).catch(function () { b.textContent = "Select the text to copy"; });
    });
  });
})();

/* ── hero backdrop: a test-tube scene as a cloud of points, behind the title.
   One hand lowers a tube into the rack; the other hand's wrist camera looks at the slot. A pulse runs down the line
   of sight, and when it reaches the slot a ripple spreads through the scene. Points, colours and framing: hero-cloud.js. ── */
(function () {
  "use strict";
  var cv = document.querySelector(".hero-cloud"), D = window.HERO_CLOUD;
  if (!cv || !D || !cv.getContext) return;
  var ctx = cv.getContext("2d"), hero = cv.parentNode, film = hero.querySelector(".hero-film"), lede = hero.querySelector(".lede");
  var still = window.matchMedia("(prefers-reduced-motion: reduce)");

  // points: x y z (metres about the scene centre), surface normal, group (how each group is drawn: D.groups)
  var bin = atob(D.data), u = D.unit, N = D.n, i, g, l;
  var X = new Float32Array(N), Y = new Float32Array(N), Z = new Float32Array(N), G = new Uint8Array(N);
  var NX = new Float32Array(N), NY = new Float32Array(N), NZ = new Float32Array(N);
  var RND = new Float32Array(N), OX = new Float32Array(N), OY = new Float32Array(N), OZ = new Float32Array(N);
  var CONE = new Float32Array(N), DH = new Float32Array(N), ARC = new Float32Array(N), ST = D.stride || 10;
  var i16 = function (o) { var v = bin.charCodeAt(o) | (bin.charCodeAt(o + 1) << 8); return v > 32767 ? v - 65536 : v; };
  var i8 = function (o) { var v = bin.charCodeAt(o); return (v > 127 ? v - 256 : v) / 127; };
  var cam = D.cam, hook = D.hook, GR = D.groups, NG = GR.length;      // NG is also the index of the "lit" bucket
  var cd = [hook[0] - cam[0], hook[1] - cam[1], hook[2] - cam[2]], cl = Math.hypot(cd[0], cd[1], cd[2]);
  cd = [cd[0] / cl, cd[1] / cl, cd[2] / cl];
  var TAN = Math.tan(14 * Math.PI / 180), seed = 7;
  var rnd = function () { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  for (i = 0; i < N; i++) {
    var o = i * ST;
    X[i] = i16(o) * u; Y[i] = i16(o + 2) * u; Z[i] = i16(o + 4) * u; G[i] = bin.charCodeAt(o + 9);
    ARC[i] = ST > 10 ? bin.charCodeAt(o + 10) * 0.004 : 9;                              // metres along the arm from the fingertips
    NX[i] = i8(o + 6); NY[i] = i8(o + 7); NZ[i] = i8(o + 8);
    RND[i] = rnd();
    var a = rnd() * 6.283, b = Math.acos(2 * rnd() - 1), r = 0.1 + 0.34 * rnd();
    OX[i] = r * Math.sin(b) * Math.cos(a); OY[i] = r * Math.sin(b) * Math.sin(a); OZ[i] = r * Math.cos(b);
    var px = X[i] - cam[0], py = Y[i] - cam[1], pz = Z[i] - cam[2], t = px * cd[0] + py * cd[1] + pz * cd[2];
    var perp = Math.sqrt(Math.max(0, px * px + py * py + pz * pz - t * t));
    CONE[i] = (t > 0.03 && t < cl + 0.12 && perp < t * TAN + 0.008 && !GR[G[i]].eye) ? t : -1;
    DH[i] = Math.hypot(X[i] - hook[0], Y[i] - hook[1], Z[i] - hook[2]);
  }
  // the arms as triangles: drawn solid at the hand, breaking up into wire and then points toward the base
  var MS = D.mesh, NV = 0, NF = 0, VX, VY, VZ, SX, SY, SZ, FA, FB, FC, FARC, FG, FNX, FNY, FNZ, FCX, FCY, FCZ, FR, FO = [], FAL, FWI, FSH, LNX, LNY, LNZ, FAR;
  if (MS) {
    NV = MS.nv; NF = MS.nf; bin = atob(MS.v);
    VX = new Float32Array(NV); VY = new Float32Array(NV); VZ = new Float32Array(NV);
    SX = new Float32Array(NV); SY = new Float32Array(NV); SZ = new Float32Array(NV);
    for (i = 0; i < NV; i++) { VX[i] = i16(i * 6) * u; VY[i] = i16(i * 6 + 2) * u; VZ[i] = i16(i * 6 + 4) * u; }
    bin = atob(MS.f);
    var u16 = function (o) { return bin.charCodeAt(o) | (bin.charCodeAt(o + 1) << 8); };
    FA = new Uint16Array(NF); FB = new Uint16Array(NF); FC = new Uint16Array(NF); FARC = new Float32Array(NF); FG = new Uint8Array(NF);
    FNX = new Float32Array(NF); FNY = new Float32Array(NF); FNZ = new Float32Array(NF); FR = new Float32Array(NF); FAR = new Float32Array(NF);
    FCX = new Float32Array(NF); FCY = new Float32Array(NF); FCZ = new Float32Array(NF);
    FAL = new Float32Array(NF); FWI = new Float32Array(NF); FSH = new Uint16Array(NF);
    for (i = 0; i < NF; i++) {
      var a0i = FA[i] = u16(i * 8), b0i = FB[i] = u16(i * 8 + 2), c0i = FC[i] = u16(i * 8 + 4);
      FARC[i] = bin.charCodeAt(i * 8 + 6) * 0.004; FG[i] = bin.charCodeAt(i * 8 + 7); FR[i] = rnd();
      var e1x = VX[b0i] - VX[a0i], e1y = VY[b0i] - VY[a0i], e1z = VZ[b0i] - VZ[a0i], e2x = VX[c0i] - VX[a0i], e2y = VY[c0i] - VY[a0i], e2z = VZ[c0i] - VZ[a0i];
      var nnx = e1y * e2z - e1z * e2y, nny = e1z * e2x - e1x * e2z, nnz = e1x * e2y - e1y * e2x, nl = Math.hypot(nnx, nny, nnz) || 1;
      FNX[i] = nnx / nl; FNY[i] = nny / nl; FNZ[i] = nnz / nl;
      FCX[i] = (VX[a0i] + VX[b0i] + VX[c0i]) / 3; FCY[i] = (VY[a0i] + VY[b0i] + VY[c0i]) / 3; FCZ[i] = (VZ[a0i] + VZ[b0i] + VZ[c0i]) / 3;
      FAR[i] = nl;
    }
    // light each triangle by the average direction of the faces around its corners that lie within about 40 degrees of it:
    // the facets of a rounded part then shade as one curved surface, while real edges stay crisp
    var VF = []; for (i = 0; i < NV; i++) VF.push([]);
    for (i = 0; i < NF; i++) { VF[FA[i]].push(i); VF[FB[i]].push(i); VF[FC[i]].push(i); }
    LNX = new Float32Array(NF); LNY = new Float32Array(NF); LNZ = new Float32Array(NF);
    for (i = 0; i < NF; i++) {
      var bx = 0, by = 0, bz = 0, cs = [FA[i], FB[i], FC[i]];
      for (var ck = 0; ck < 3; ck++) for (var nbs = VF[cs[ck]], nk = 0; nk < nbs.length; nk++) {
        var nj = nbs[nk];
        if (FNX[i] * FNX[nj] + FNY[i] * FNY[nj] + FNZ[i] * FNZ[nj] > 0.76) { bx += FNX[nj] * FAR[nj]; by += FNY[nj] * FAR[nj]; bz += FNZ[nj] * FAR[nj]; }
      }
      var bl = Math.hypot(bx, by, bz) || 1;
      LNX[i] = bx / bl; LNY[i] = by / bl; LNZ[i] = bz / bl;
    }
    VF = null;
  }
  bin = null;
  // a triangle's colour: graphite lit from above, with an edge light in its arm's own colour (16 light levels x 8 edge levels x arm)
  var SHADE = {}, shade = function (grp, dl, rl) {
    var key = grp * 128 + dl * 8 + rl, c = SHADE[key];
    if (!c) {
      var ac = GR[grp].rgb.split(","), dv = dl / 15, rv = rl / 7, base = [150, 162, 184], out = [];
      for (var ci = 0; ci < 3; ci++) out.push(Math.min(255, Math.round(9 + (base[ci] * 0.72 + ac[ci] * 0.28) * (0.07 + 0.93 * dv) * 0.86 + ac[ci] * rv * 0.8)));
      c = SHADE[key] = "rgb(" + out.join(",") + ")";
    }
    return c;
  };
  var byDepth = function (p, q) { return SZ[FA[q]] - SZ[FA[p]]; };
  var WIRE = [[], [], []].map(function () { var w = []; for (var wl = 0; wl < 6; wl++) w.push([]); return w; });

  var RGB = GR.map(function (x) { return x.rgb; }).concat(["236,245,255"]);
  // dust hanging in the air, for depth: each mote drifts slowly upward and comes round again
  var MOTES = 150, MX = new Float32Array(MOTES), MY = new Float32Array(MOTES), MZ = new Float32Array(MOTES), MP = new Float32Array(MOTES);
  for (i = 0; i < MOTES; i++) { MX[i] = -0.75 + 1.5 * rnd(); MY[i] = -0.6 + 1.1 * rnd(); MZ[i] = rnd(); MP[i] = rnd(); }
  var LV = 8, bucket = [], glow = [], floor = [[], [], [], []];
  for (g = 0; g <= NG; g++) { bucket.push([]); for (l = 0; l < LV; l++) bucket[g].push([]); }
  // soft dots for the halo of the bright points
  var sprite = function (rgb) {
    var c = document.createElement("canvas"); c.width = c.height = 48;
    var x = c.getContext("2d"), gr = x.createRadialGradient(24, 24, 0, 24, 24, 24);
    gr.addColorStop(0, "rgba(" + rgb + ",.9)"); gr.addColorStop(0.25, "rgba(" + rgb + ",.32)"); gr.addColorStop(1, "rgba(" + rgb + ",0)");
    x.fillStyle = gr; x.fillRect(0, 0, 48, 48); return c;
  };
  var SPR = GR.map(function (x) { return x.halo ? sprite(x.rgb) : null; }).concat([sprite("190,220,255")]);

  var W = 0, H = 0, dpr = 1, filmTop = 0, ledeTop = 0, wide = true, mx = 0, my = 0, sx = 0, sy = 0;
  var size = function () {
    var hr = hero.getBoundingClientRect();
    filmTop = film ? film.getBoundingClientRect().top - hr.top + 60 : 460;       // the canvas starts 60px above the hero
    ledeTop = lede ? lede.getBoundingClientRect().top - hr.top + 60 : filmTop * 0.5;
    W = hero.clientWidth; H = Math.round(filmTop + 190);
    wide = W >= 860;
    dpr = Math.min(2, window.devicePixelRatio || 1);
    cv.style.height = H + "px"; cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
  };

  var T0 = 0, raf = 0, onscreen = true, forced = null, last = 0;
  var V = cv.view = D.view, VM = cv.viewM = D.viewM;                                   // desktop framing, one-column framing
  var ease = function (v) { v = v < 0 ? 0 : v > 1 ? 1 : v; return 1 - Math.pow(1 - v, 3); };
  var draw = function (now) {
    raf = 0;
    if (!T0) T0 = now;
    if (forced === null && now - last < 30 && !still.matches) { raf = requestAnimationFrame(draw); return; }   // about 30 frames a second is plenty for this
    last = now;
    var t = forced !== null ? forced : still.matches ? 60 : (now - T0) / 1000;
    sx += (mx - sx) * 0.05; sy += (my - sy) * 0.05;
    var v = wide ? V : VM;
    // camera: a slow sway around the scene, nudged by the pointer
    var az = v.az + 0.17 * Math.sin(t * 0.2) + sx * 0.14, el = v.el + 0.035 * Math.sin(t * 0.16) - sy * 0.05, R = v.R;
    var ex = v.tx + R * Math.sin(az) * Math.cos(el), ey = v.ty + R * Math.cos(az) * Math.cos(el), ez = v.tz + R * Math.sin(el);
    var fx = v.tx - ex, fy = v.ty - ey, fz = v.tz - ez, fl = Math.hypot(fx, fy, fz); fx /= fl; fy /= fl; fz /= fl;
    var rx = fy, ry = -fx, rl = Math.hypot(rx, ry); rx /= rl; ry /= rl;                // right = forward x up
    var ux = ry * fz, uy = -rx * fz, uz = rx * fy - ry * fx;                           // up = right x forward
    var F = wide ? filmTop * v.f : Math.min(W * v.f, (filmTop - 60) * 4.2), cx = wide ? W * v.cx : Math.max(W * v.cx, W - F * 0.21), cy = (wide ? filmTop : ledeTop) * v.cy;
    var proj = function (x, y, z) {
      var dx = x - ex, dy = y - ey, dz = z - ez, zc = dx * fx + dy * fy + dz * fz;
      return [cx + F * (dx * rx + dy * ry) / zc, cy - F * (dx * ux + dy * uy + dz * uz) / zc, zc];
    };
    // keep the text readable: dim on the title's side, and fade out toward the film
    var fadeY0 = filmTop - 104, fadeY1 = filmTop - 34;                                 // the points end above the film's labels
    var mask = function (x, y) {
      var m = y > fadeY0 ? Math.max(0, 1 - (y - fadeY0) / (fadeY1 - fadeY0)) : 1;
      if (wide) { var s = (x / W - 0.32) / 0.22; return m * (0.16 + 0.84 * (s < 0 ? 0 : s > 1 ? 1 : s * s * (3 - 2 * s))); }
      var b = (y - ledeTop + 46) / 56;                                                 // one column: strong behind the title, faint behind the paragraph
      return m * (0.9 - 0.68 * (b < 0 ? 0 : b > 1 ? 1 : b)) * (0.45 + 0.55 * Math.min(1, Math.max(0, x / W * 1.6)));
    };
    // the look: a pulse leaves the camera, reaches the hook, and a ripple spreads from there
    var cyc = t % 4.6, front = cyc / 1.2 * cl, ring = (cyc - 1.2) * 0.42;
    var seen = cyc > 1.2 ? Math.exp(-(cyc - 1.2) / 1.7) : 0;
    var intro = ease((t - 0.2) / 1.6);

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    ctx.globalCompositeOperation = "lighter";

    // the table plane, as a grid running off into the dark
    var q0, q1, gz = D.table, STEP = 0.1, EXT = 1.4, k, ox = v.tx - (v.tx % STEP), oy = v.ty - (v.ty % STEP);
    for (k = 0; k < 4; k++) floor[k].length = 0;
    for (var gi = -EXT; gi <= EXT + 1e-6; gi += STEP) for (var gj = -EXT; gj < EXT - 1e-6; gj += STEP) for (var dir = 0; dir < 2; dir++) {
      var x0 = dir ? gj : gi, y0 = dir ? gi : gj, x1 = dir ? gj + STEP : gi, y1 = dir ? gi : gj + STEP;
      var dc = Math.hypot((x0 + x1) / 2, (y0 + y1) / 2);
      if (dc > EXT) continue;
      q0 = proj(x0 + ox, y0 + oy, gz); q1 = proj(x1 + ox, y1 + oy, gz);
      if (q0[2] < 0.15 || q1[2] < 0.15 || (q0[1] > H && q1[1] > H) || (wide && q0[0] < W * 0.24 && q1[0] < W * 0.24)) continue;
      floor[3 - Math.min(3, (dc / 0.36) | 0)].push(q0[0], q0[1], q1[0], q1[1]);
    }
    ctx.lineWidth = 1;
    for (k = 0; k < 4; k++) {
      var fk = floor[k]; ctx.strokeStyle = "rgba(96,132,205," + ((0.04 + 0.07 * k) * intro * (wide ? 1 : 0.6)).toFixed(3) + ")"; ctx.beginPath();
      for (var fi = 0; fi < fk.length; fi += 4) { ctx.moveTo(fk[fi], fk[fi + 1]); ctx.lineTo(fk[fi + 2], fk[fi + 3]); }
      ctx.stroke();
    }

    for (g = 0; g <= NG; g++) for (l = 0; l < LV; l++) bucket[g][l].length = 0;
    glow.length = 0;
    // how far up each arm the solid part reaches: it grows from the fingertips after the points have gathered, then breathes a little
    var solidTo = MS ? MS.solid * ease((t - 1.5) / 2.2) - 0.06 * (1 - ease((t - 1.5) / 2.2)) + 0.012 * Math.sin(t * 0.5) : -1;
    for (i = 0; i < N; i++) {
      k = ease((t - 0.15 - DH[i] * 1.4 - RND[i] * 0.5) / 1.5);                         // the model resolves outward from the hook
      if (k <= 0) continue;
      var q = 1 - k, p = proj(X[i] + OX[i] * q, Y[i] + OY[i] * q, Z[i] + OZ[i] * q);
      if (p[2] < 0.12 || p[0] < -20 || p[0] > W + 20 || p[1] < -20 || p[1] > fadeY1) continue;
      g = G[i];
      if (!wide && !GR[g].solid && (i & 1)) continue;                                    // small screens draw half of the fainter points
      var m = mask(p[0], p[1]);
      if (MS && GR[g].arm) { var pa = (ARC[i] - solidTo + 0.05) / 0.16; if (pa <= 0) continue; if (pa < 1) m *= pa * pa * (3 - 2 * pa); }   // points give way to the solid arm
      if (m < 0.02) continue;
      // rim light: a surface seen edge-on glows, one seen face-on is nearly dark, so every part shows as its outline
      var gr = GR[g], ndv = Math.abs(NX[i] * fx + NY[i] * fy + NZ[i] * fz), rim = 1 - ndv; rim = Math.pow(rim, 1.6) * (gr.solid ? 0.75 : 1.05) + (gr.solid ? 0.3 : 0.13);
      var al = gr.base * k * rim * (0.82 + 0.18 * Math.sin(t * 1.7 + RND[i] * 6.283));
      al *= Math.max(0.4, Math.min(1.2, 1.95 - p[2] / R));                              // nearer is brighter
      var lit = 0, soft = 0;                                                            // lit: a flash; soft: stays a little brighter
      if (CONE[i] >= 0) {
        var d = (CONE[i] - front) / 0.028; lit = Math.exp(-d * d);
        if (front > CONE[i]) soft = 0.3 * seen;
      }
      if (ring > 0) { var e = (DH[i] - ring) / 0.026; lit = Math.max(lit, 0.8 * Math.exp(-e * e) * Math.max(0, 1 - ring / 0.75)); }
      if (gr.solid && DH[i] < 0.1) soft = Math.max(soft, 0.22);                         // what was just looked at stays sharp
      var sz = Math.max(1, Math.min(3.2, F * 0.0023 / p[2])) * (gr.solid ? 0.85 : 1);
      if (lit > 0.4) {
        al = Math.min(1, al + lit * 0.7) * m; bucket[NG][Math.min(LV - 1, (al * LV) | 0)].push(p[0], p[1], sz * (1 + lit * 0.5));
        if (wide && RND[i] < 0.22) glow.push(p[0], p[1], sz * (6 + 7 * lit), al * 0.4, NG);
      } else {
        al = Math.min(1, al + lit * 0.5 + soft) * m; if (al < 0.02) continue;
        bucket[g][Math.min(LV - 1, (al * LV) | 0)].push(p[0], p[1], sz);
        if (wide && gr.halo && RND[i] < gr.halo) glow.push(p[0], p[1], sz * 8, al * 0.28, g);
      }
      // the floor is glossy: what stands close above it shows again below, fainter the higher it is
      var hgt = Z[i] - gz;
      if (wide && hgt < 0.42 && (gr.solid || (i & 1))) {
        var ra = al * 0.3 * (1 - hgt / 0.42);
        if (ra > 0.03) {
          var p2 = proj(X[i] + OX[i] * q, Y[i] + OY[i] * q, gz - hgt - OZ[i] * q);
          if (p2[1] < fadeY1) { ra *= mask(p2[0], p2[1]) / (m || 1); if (ra > 0.03) bucket[g][Math.min(LV - 1, (ra * LV) | 0)].push(p2[0], p2[1], sz); }
        }
      }
    }
    // dust
    for (i = 0; i < MOTES; i++) {
      var mz = gz + 0.02 + ((MZ[i] + t * 0.012 * (0.5 + MP[i])) % 1) * 0.6;
      var pm = proj(MX[i] + 0.02 * Math.sin(t * 0.3 + MP[i] * 6.283), MY[i], mz);
      if (pm[2] < 0.2 || pm[1] > fadeY1 || pm[0] < 0 || pm[0] > W) continue;
      var ma = 0.34 * intro * mask(pm[0], pm[1]) * (0.5 + 0.5 * Math.sin(t * 0.9 + MP[i] * 40));
      if (ma > 0.03) bucket[0][Math.min(LV - 1, (ma * LV) | 0)].push(pm[0], pm[1], Math.max(1, Math.min(2.6, F * 0.0026 / pm[2])));
    }

    // where the pulse lands, a ring runs out across the floor
    if (ring > 0 && ring < 0.9) {
      for (var rk = 0; rk < 2; rk++) {
        var rr0 = ring - rk * 0.09, rs = Math.max(0, 1 - rr0 / 0.9) * (rk ? 0.4 : 0.85) * (wide ? 1 : 0.5);
        if (rr0 <= 0.01 || rs <= 0.02) continue;
        ctx.strokeStyle = "rgba(141,182,255," + rs.toFixed(3) + ")"; ctx.lineWidth = rk ? 1 : 1.6; ctx.beginPath();
        var open = false;
        for (var ai = 0; ai <= 72; ai++) {
          var an = ai / 72 * 6.283, pr = proj(hook[0] + rr0 * Math.cos(an), hook[1] + rr0 * Math.sin(an), gz);
          if (pr[2] < 0.2 || pr[1] > fadeY1 + 40 || mask(pr[0], pr[1]) < 0.3) { open = false; continue; }
          if (open) ctx.lineTo(pr[0], pr[1]); else { ctx.moveTo(pr[0], pr[1]); open = true; }
        }
        ctx.stroke();
      }
    }
    // halos, then the points that lie behind the arms
    for (var j = 0; j < glow.length; j += 5) { ctx.globalAlpha = glow[j + 3]; var gs = glow[j + 2]; ctx.drawImage(SPR[glow[j + 4]], glow[j] - gs / 2, glow[j + 1] - gs / 2, gs, gs); }
    ctx.globalAlpha = 1;
    var dots = function (over) {
      for (g = 0; g <= NG; g++) {
        if ((g === NG || !!GR[g].over) !== over) continue;
        for (l = 0; l < LV; l++) {
          var bk = bucket[g][l], n3 = bk.length;
          if (!n3) continue;
          ctx.fillStyle = "rgba(" + RGB[g] + "," + ((l + 0.6) / LV).toFixed(3) + ")";
          ctx.beginPath();
          for (j = 0; j < n3; j += 3) { var w = bk[j + 2]; ctx.rect(bk[j] - w / 2, bk[j + 1] - w / 2, w, w); }
          ctx.fill();
        }
      }
    };
    dots(false);
    // the arms: solid and lit near the hand, a ragged edge of tiles, then bare wire, then (above) points
    if (MS && solidTo > -0.05) {
      for (i = 0; i < NV; i++) { var pv = proj(VX[i], VY[i], VZ[i]); SX[i] = pv[0]; SY[i] = pv[1]; SZ[i] = pv[2]; }
      var lx = -0.42 * rx + 0.62 * ux - 0.5 * fx, ly = -0.42 * ry + 0.62 * uy - 0.5 * fy, lz = 0.62 * uz - 0.5 * fz, ll = Math.hypot(lx, ly, lz);
      lx /= ll; ly /= ll; lz /= ll;
      FO.length = 0;
      for (g = 0; g < 3; g++) for (l = 0; l < 6; l++) WIRE[g][l].length = 0;
      for (i = 0; i < NF; i++) {
        var fa = FARC[i], af = (solidTo + MS.ragged * (FR[i] - 0.5) - fa) / 0.035;
        var aw = Math.min(1, (fa - solidTo + MS.ragged * 0.6) / 0.07) * (1 - (fa - solidTo) / MS.wire);
        if (af <= 0 && aw <= 0) continue;
        var ia = FA[i], ib = FB[i], ic = FC[i];
        if (SZ[ia] < 0.12 || SZ[ib] < 0.12 || SZ[ic] < 0.12) continue;
        var ccx = (SX[ia] + SX[ib] + SX[ic]) / 3, ccy = (SY[ia] + SY[ib] + SY[ic]) / 3;
        if (ccx < -40 || ccx > W + 40 || ccy < -40 || ccy > fadeY1) continue;
        var vdx = FCX[i] - ex, vdy = FCY[i] - ey, vdz = FCZ[i] - ez, vl = Math.hypot(vdx, vdy, vdz), nv = (FNX[i] * vdx + FNY[i] * vdy + FNZ[i] * vdz) / vl;
        if (nv > 0.02) continue;                                                        // faces the other way
        var fm = mask(ccx, ccy);
        if (fm < 0.02) continue;
        if (aw > 0.02) {
          var wb = WIRE[FG[i]][Math.min(5, (aw * fm * 6) | 0)];
          wb.push(SX[ia], SY[ia], SX[ib], SY[ib], SX[ic], SY[ic]);
        }
        if (af <= 0) continue;
        var dif = Math.max(0, LNX[i] * lx + LNY[i] * ly + LNZ[i] * lz), rimf = Math.pow(Math.max(0, 1 + (LNX[i] * vdx + LNY[i] * vdy + LNZ[i] * vdz) / vl), 2.6);
        FSH[i] = FG[i] * 128 + Math.min(15, (dif * 16) | 0) * 8 + Math.min(7, (rimf * 8) | 0);
        FAL[i] = Math.min(1, af) * fm * (wide ? 1 : 0.62);                              // behind the title on one-column screens: keep it quieter
        FO.push(i);
      }
      FO.sort(byDepth);
      ctx.globalCompositeOperation = "source-over";
      for (j = 0; j < FO.length; j++) {
        i = FO[j];
        var ja = FA[i], jb = FB[i], jc = FC[i], tx = (SX[ja] + SX[jb] + SX[jc]) / 3, ty = (SY[ja] + SY[jb] + SY[jc]) / 3, key = FSH[i];
        ctx.globalAlpha = FAL[i]; ctx.fillStyle = shade(key >> 7, (key >> 3) & 15, key & 7);
        ctx.beginPath();                                                                // grown a touch about its centre, so no seams show between neighbours
        ctx.moveTo(SX[ja] + (SX[ja] - tx) * 0.07, SY[ja] + (SY[ja] - ty) * 0.07); ctx.lineTo(SX[jb] + (SX[jb] - tx) * 0.07, SY[jb] + (SY[jb] - ty) * 0.07); ctx.lineTo(SX[jc] + (SX[jc] - tx) * 0.07, SY[jc] + (SY[jc] - ty) * 0.07);
        ctx.fill();
      }
      ctx.globalAlpha = 1; ctx.globalCompositeOperation = "lighter"; ctx.lineWidth = 0.7;
      for (g = 1; g < 3; g++) for (l = 0; l < 6; l++) {
        var wk = WIRE[g][l];
        if (!wk.length) continue;
        ctx.strokeStyle = "rgba(" + RGB[g] + "," + (0.07 + 0.075 * l).toFixed(3) + ")"; ctx.beginPath();
        for (j = 0; j < wk.length; j += 6) { ctx.moveTo(wk[j], wk[j + 1]); ctx.lineTo(wk[j + 2], wk[j + 3]); ctx.lineTo(wk[j + 4], wk[j + 5]); ctx.closePath(); }
        ctx.stroke();
      }
    }
    dots(true);
    // the cone of sight
    var a0 = proj(cam[0], cam[1], cam[2]), a1 = proj(hook[0], hook[1], hook[2]);
    var ddx = a1[0] - a0[0], ddy = a1[1] - a0[1], dl = Math.hypot(ddx, ddy) || 1, nx = -ddy / dl, ny = ddx / dl;
    var k0 = ease((t - 0.7) / 1.2) * Math.min(1, mask(a1[0], a1[1]) * 1.6), hw = dl * 0.25, ext = 1.2;
    if (k0 > 0.01) {
      var grad = ctx.createLinearGradient(a0[0], a0[1], a0[0] + ddx * ext, a0[1] + ddy * ext);
      grad.addColorStop(0, "rgba(61,125,255," + (0.6 * k0) + ")"); grad.addColorStop(0.7, "rgba(61,125,255," + (0.17 * k0) + ")"); grad.addColorStop(1, "rgba(61,125,255,0)");
      ctx.fillStyle = grad; ctx.beginPath(); ctx.moveTo(a0[0], a0[1]);
      ctx.lineTo(a0[0] + ddx * ext + nx * hw * ext, a0[1] + ddy * ext + ny * hw * ext);
      ctx.lineTo(a0[0] + ddx * ext - nx * hw * ext, a0[1] + ddy * ext - ny * hw * ext); ctx.closePath(); ctx.fill();
      var fr = Math.min(1, front / cl);
      if (cyc < 1.2) {                                                                  // the pulse itself
        ctx.strokeStyle = "rgba(236,245,255," + (0.9 * k0) + ")"; ctx.lineWidth = 1.8; ctx.beginPath();
        ctx.moveTo(a0[0] + ddx * fr + nx * hw * fr, a0[1] + ddy * fr + ny * hw * fr); ctx.lineTo(a0[0] + ddx * fr - nx * hw * fr, a0[1] + ddy * fr - ny * hw * fr); ctx.stroke();
      }
      ctx.strokeStyle = "rgba(255,255,255," + (0.8 * k0) + ")"; ctx.lineWidth = 1.4; ctx.setLineDash([2, 7]); ctx.lineDashOffset = -t * 14;
      ctx.beginPath(); ctx.moveTo(a0[0], a0[1]); ctx.lineTo(a1[0], a1[1]); ctx.stroke(); ctx.setLineDash([]);
      var after = cyc > 1.2 ? Math.min(1, (cyc - 1.2) / 1.0) : -1;
      ctx.strokeStyle = "rgba(141,182,255," + (0.9 * k0) + ")"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(a1[0], a1[1], 13, 0, 6.283); ctx.stroke();
      if (after >= 0 && after < 1) { ctx.strokeStyle = "rgba(141,182,255," + (0.85 * (1 - after) * k0) + ")"; ctx.beginPath(); ctx.arc(a1[0], a1[1], 13 + 44 * after, 0, 6.283); ctx.stroke(); }
      ctx.drawImage(SPR[NG], a0[0] - 22, a0[1] - 22, 44, 44);
      ctx.fillStyle = "rgba(255,255,255," + k0 + ")"; ctx.beginPath(); ctx.arc(a0[0], a0[1], 3, 0, 6.283); ctx.fill();
      ctx.strokeStyle = "rgba(61,125,255," + k0 + ")"; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.arc(a0[0], a0[1], 7, 0, 6.283); ctx.stroke();
    }
    ctx.globalCompositeOperation = "source-over";
    if (forced === null && onscreen && !still.matches && !document.hidden) raf = requestAnimationFrame(draw);
  };
  var start = function () { if (!raf) raf = requestAnimationFrame(draw); };
  cv.drawAt = function (sec) { forced = sec; size(); if (sec === null) start(); else draw(0); };   // hold one frame at a given time (null resumes), for checking
  size();
  window.addEventListener("resize", function () { size(); start(); });
  window.addEventListener("pointermove", function (e) { if (e.pointerType === "mouse") { mx = e.clientX / window.innerWidth - 0.5; my = e.clientY / window.innerHeight - 0.5; } }, { passive: true });
  document.addEventListener("visibilitychange", start);
  if ("IntersectionObserver" in window) new IntersectionObserver(function (es) { onscreen = es[0].isIntersecting; if (onscreen) start(); }).observe(cv);
  if (still.addEventListener) still.addEventListener("change", start);
  window.addEventListener("load", function () { size(); start(); });
  start();
})();

/* Real-robot photo strip: scrolls by itself; touch, drag, wheel or keys take over, and it resumes after a short rest. */
(function () {
  var view = document.querySelector('[data-rr]'); if (!view) return;
  var track = view.querySelector('.rr-track'), copy = track.cloneNode(true);
  var still = window.matchMedia('(prefers-reduced-motion: reduce)');
  if (still.matches) return;
  [].forEach.call(copy.children, function (li) { li.setAttribute('aria-hidden', 'true'); [].forEach.call(li.querySelectorAll('img'), function (i) { i.alt = ''; }); });
  var span = 0; while (copy.firstChild) track.appendChild(copy.firstChild);
  var SPEED = 38, REST = 2600, pos = 0, last = 0, holdUntil = 0, seen = false, raf = 0, down = null;
  function measure() { span = track.scrollWidth / 2; }
  function wrap() { if (!span) return; if (view.scrollLeft >= span) view.scrollLeft -= span; else if (view.scrollLeft <= 0) view.scrollLeft += span; }
  function hold() { holdUntil = performance.now() + REST; }
  function tick(t) {
    raf = seen ? requestAnimationFrame(tick) : 0;
    var dt = Math.min(64, t - last); last = t;
    if (down || t < holdUntil) { wrap(); pos = view.scrollLeft; return; }
    pos += SPEED * dt / 1000; if (span && pos >= span) pos -= span;
    view.scrollLeft = pos;
  }
  ['touchstart', 'touchmove', 'touchend', 'wheel', 'keydown'].forEach(function (e) { view.addEventListener(e, hold, { passive: true }); });
  view.addEventListener('pointerdown', function (e) { hold(); if (e.pointerType !== 'mouse' || e.button) return; down = { x: e.clientX, s: view.scrollLeft }; view.setPointerCapture(e.pointerId); view.classList.add('drag'); });
  view.addEventListener('pointermove', function (e) { if (!down) return; view.scrollLeft = down.s - (e.clientX - down.x); if (span && (view.scrollLeft <= 0 || view.scrollLeft >= span)) { wrap(); down = { x: e.clientX, s: view.scrollLeft }; } });
  ['pointerup', 'pointercancel'].forEach(function (n) { view.addEventListener(n, function () { if (!down) return; down = null; view.classList.remove('drag'); hold(); }); });
  window.addEventListener('resize', measure); measure();
  new IntersectionObserver(function (es) { seen = es[es.length - 1].isIntersecting; if (seen && !raf) { measure(); last = performance.now(); pos = view.scrollLeft; raf = requestAnimationFrame(tick); } }, { rootMargin: '80px' }).observe(view);
})();
