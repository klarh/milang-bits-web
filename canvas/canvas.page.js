// canvas (milang-bits-web): 2-D drawing as values. The program sends a
// frame's drawing as a list of operations (records, by their tags) and
// this draws them on a <canvas> it made, in the canvas's own units (its
// width and height, whatever its size on the screen).
//
// - canvas.open (id; width; height; parent; fit; background): the canvas,
//   made if there is none, in the element parent (or milang-page, or the
//   body); fit "contain" scales it to fit its parent's width and the window
//   (keeping its shape), "none" keeps it at width x height.
// - canvas.draw (id; ops): the operations, drawn from scratch.
// - canvas.frames (id; name; on): when on, a "frame" message (name; t; dt)
//   before each repaint, the next only after the program has drawn (or
//   sent canvas.skip): a slow program gets fewer frames, not a queue.
// - canvas.pointer (id; name): pointer events on it as "pointer" messages
//   (name; type; x; y; buttons; pointerId), x and y in its units.
const canvases = new Map();   // id -> { el, ctx, w, h, frames, waiting, last }
const images = new Map();     // src -> Image

const parentOf = (p) => (p && document.getElementById(p)) || document.getElementById("milang-page") || document.body;

const resize = (c) => {
  const dpr = window.devicePixelRatio || 1;
  let cssW = c.w, cssH = c.h;
  if (c.fit === "contain") {
    const avail = Math.max(1, c.el.parentElement ? c.el.parentElement.clientWidth : window.innerWidth);
    const s = Math.min(avail / c.w, (window.innerHeight - 8) / c.h);
    cssW = Math.max(1, Math.floor(c.w * s)); cssH = Math.max(1, Math.floor(c.h * s));
  }
  c.el.style.width = cssW + "px"; c.el.style.height = cssH + "px";
  c.el.width = Math.round(cssW * dpr); c.el.height = Math.round(cssH * dpr);
  c.scale = (cssW * dpr) / c.w;
  if (c.lastOps) draw(c, c.lastOps);
};

const open = (d) => {
  let c = canvases.get(d.id);
  if (!c) {
    let el = document.getElementById(d.id);
    if (!el) { el = document.createElement("canvas"); el.id = d.id; parentOf(d.parent).appendChild(el); }
    el.style.display = "block"; el.style.touchAction = "none";
    c = { el, ctx: el.getContext("2d"), frames: null, waiting: false, last: 0 };
    canvases.set(d.id, c);
    window.addEventListener("resize", () => resize(c));
  }
  c.w = d.width || 300; c.h = d.height || 150; c.fit = d.fit || "contain";
  c.background = d.background || "";
  if (c.background) c.el.style.background = c.background;
  resize(c);
  return c;
};

const css = (p) => (typeof p === "string" ? p : "#000");

// a paint: Color css, Linear x0 y0 x1 y1 stops, Radial x0 y0 r0 x1 y1 r1 stops
const paint = (ctx, p) => {
  switch (p && p.$tag) {
    case "Color": return p.css;
    case "Linear": { const g = ctx.createLinearGradient(p.x0, p.y0, p.x1, p.y1); stops(g, p.stops); return g; }
    case "Radial": { const g = ctx.createRadialGradient(p.x0, p.y0, p.r0, p.x1, p.y1, p.r1); stops(g, p.stops); return g; }
    default: return css(p);
  }
};
const stops = (g, ss) => { for (const s of ss || []) g.addColorStop(Math.min(1, Math.max(0, s.at)), s.color); };

// a shape, as a path
const path = (ctx, s) => {
  ctx.beginPath();
  switch (s.$tag) {
    case "Rect": ctx.rect(s.x, s.y, s.w, s.h); break;
    case "RoundRect": ctx.roundRect(s.x, s.y, s.w, s.h, s.r); break;
    case "Circle": ctx.arc(s.x, s.y, Math.max(0, s.r), 0, 2 * Math.PI); break;
    case "Ellipse": ctx.ellipse(s.x, s.y, Math.max(0, s.rx), Math.max(0, s.ry), 0, 0, 2 * Math.PI); break;
    case "Arc": ctx.arc(s.x, s.y, Math.max(0, s.r), s.a0, s.a1); break;
    case "Line": ctx.moveTo(s.x1, s.y1); ctx.lineTo(s.x2, s.y2); break;
    case "Poly": {
      const p = s.points;
      for (let i = 0; i + 1 < p.length; i += 2) (i ? ctx.lineTo(p[i], p[i + 1]) : ctx.moveTo(p[i], p[i + 1]));
      if (s.closed) ctx.closePath();
      break;
    }
    default: throw new Error("canvas: not a shape: " + JSON.stringify(s));
  }
};

const op = (ctx, o) => {
  switch (o.$tag) {
    case "Clear": {
      ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0);
      if (o.color) { ctx.fillStyle = o.color; ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height); }
      else ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
      ctx.restore(); break;
    }
    case "Fill": ctx.fillStyle = paint(ctx, o.paint); path(ctx, o.shape); ctx.fill(); break;
    case "Stroke":
      ctx.strokeStyle = paint(ctx, o.paint); ctx.lineWidth = o.width; ctx.lineCap = "round"; ctx.lineJoin = "round";
      path(ctx, o.shape); ctx.stroke(); break;
    case "Text":
      ctx.fillStyle = paint(ctx, o.paint); ctx.font = o.font; ctx.textAlign = o.align; ctx.textBaseline = "middle";
      ctx.fillText(String(o.text), o.x, o.y); break;
    case "Image": {
      let im = images.get(o.src);
      if (!im) { im = new Image(); im.src = o.src; images.set(o.src, im); }
      if (im.complete && im.naturalWidth) ctx.drawImage(im, o.x, o.y, o.w, o.h);
      break;
    }
    case "Group": ops(ctx, o.ops); break;
    case "Translate": ctx.save(); ctx.translate(o.x, o.y); ops(ctx, o.ops); ctx.restore(); break;
    case "Rotate": ctx.save(); ctx.rotate(o.angle); ops(ctx, o.ops); ctx.restore(); break;
    case "Scale": ctx.save(); ctx.scale(o.sx, o.sy); ops(ctx, o.ops); ctx.restore(); break;
    case "Alpha": ctx.save(); ctx.globalAlpha *= o.alpha; ops(ctx, o.ops); ctx.restore(); break;
    case "Blend": ctx.save(); ctx.globalCompositeOperation = o.mode; ops(ctx, o.ops); ctx.restore(); break;
    case "Clip": ctx.save(); path(ctx, o.shape); ctx.clip(); ops(ctx, o.ops); ctx.restore(); break;
    case "Shadow":
      ctx.save(); ctx.shadowColor = o.color; ctx.shadowBlur = o.blur; ctx.shadowOffsetX = o.dx; ctx.shadowOffsetY = o.dy;
      ops(ctx, o.ops); ctx.restore(); break;
    default: throw new Error("canvas: not an operation: " + JSON.stringify(o));
  }
};
const ops = (ctx, list) => { for (const o of list || []) op(ctx, o); };

const draw = (c, list) => {
  c.lastOps = list;
  const ctx = c.ctx;
  ctx.setTransform(c.scale, 0, 0, c.scale, 0, 0);
  ctx.globalAlpha = 1; ctx.globalCompositeOperation = "source-over";
  ops(ctx, list);
};

const get = (id) => canvases.get(id) || open({ id });

milang.on("canvas.open", (d) => { open(d); });
milang.on("canvas.draw", (d) => { const c = get(d.id); draw(c, d.ops); c.waiting = false; });
milang.on("canvas.skip", (d) => { get(d.id).waiting = false; });

// frames: one at a time, the next after the program answers
const tick = (id) => (now) => {
  const c = canvases.get(id);
  if (!c || !c.frames) return;
  if (!c.waiting) {
    const t = now / 1000, dt = c.last ? t - c.last : 0;
    c.last = t; c.waiting = true;
    milang.post("frame", { name: c.frames, t, dt });
  }
  requestAnimationFrame(tick(id));
};
milang.on("canvas.frames", (d) => {
  const c = get(d.id);
  const was = c.frames;
  c.frames = d.on ? d.name : null;
  if (d.on && !was) { c.waiting = false; c.last = 0; requestAnimationFrame(tick(d.id)); }
});

// pointers, in the canvas's units
milang.on("canvas.pointer", (d) => {
  const c = get(d.id);
  if (c.pointer) { c.pointer = d.name; return; }
  c.pointer = d.name;
  // (moves: the latest, once a repaint; others flush it first)
  let moved = null;
  const flush = () => { if (moved) { milang.post("pointer", moved); moved = null; } };
  const send = (e) => {
    const r = c.el.getBoundingClientRect();
    const x = (e.clientX - r.left) * c.w / Math.max(1, r.width), y = (e.clientY - r.top) * c.h / Math.max(1, r.height);
    if (e.type === "pointerdown") { try { c.el.setPointerCapture(e.pointerId); } catch (_) {} e.preventDefault(); }
    const m = { name: c.pointer, type: e.type, x, y, buttons: e.buttons, pointerId: e.pointerId };
    if (e.type === "pointermove") {
      if (!moved) requestAnimationFrame(flush);
      moved = m;
    } else { flush(); milang.post("pointer", m); }
  };
  for (const t of ["pointerdown", "pointermove", "pointerup", "pointercancel"]) c.el.addEventListener(t, send);
  c.el.addEventListener("contextmenu", (e) => e.preventDefault());
});
