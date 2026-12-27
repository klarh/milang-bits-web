// idiomorph (milang-bits): the page's handler for "idiomorph.morph" (id;
// html): the element id's contents become html, morphed (idiomorph.js,
// loaded before this, in the same scope): only what differs changes. The
// element is made, at the end of #milang-page or the body, if there is none.
//
// The focused input (one with an id) keeps what is typed in it while the
// view only echoes it back (a value typed there lately); a value the
// program sets that was not typed (clearing it after a submit) is put in.

const typed = new WeakMap();   // input -> the values typed in it lately
document.addEventListener("input", (e) => {
  const el = e.target;
  if (!(el instanceof Element) || !("value" in el)) return;
  const seen = typed.get(el) || [];
  seen.push(String(el.value));
  if (seen.length > 64) seen.shift();
  typed.set(el, seen);
});

milang.on("idiomorph.morph", (d) => {
  const id = String(d.id), html = String(d.html);
  let el = document.getElementById(id);
  if (!el) {
    el = document.createElement("div");
    el.id = id;
    (document.getElementById("milang-page") || document.body).append(el);
  }
  // (the value the view gives the focused input, if it is in the view)
  const active = document.activeElement;
  let keep = true;
  if (active && active.id && "value" in active && el.contains(active)) {
    const t = document.createElement("template");
    t.innerHTML = html;
    const next = t.content.getElementById(active.id);
    if (next && next.hasAttribute("value")) {
      const v = next.getAttribute("value");
      const seen = typed.get(active) || [];
      if (v !== active.value && !seen.includes(v)) {
        keep = false;
        typed.set(active, []);
      }
    }
  }
  Idiomorph.morph(el, html, { morphStyle: "innerHTML", ignoreActiveValue: keep, restoreFocus: true });
});
