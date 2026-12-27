// events (milang-bits): DOM events as messages to the program, each
// (kind = "event"; data = (type; name; id; value; key; form)).
//
// - data-on-EVENT="name" on an element: an EVENT on it (or inside it) is
//   the message, with that name;
// - events.listen (target; event; name) from the program: target a CSS
//   selector (matched as the event bubbles), "window" or "document".
//
// value: the element's value (inputs, selects, textareas; a checkbox's
// checked, as "true" or "false"); key: the key, for key events; form: on a
// submit, the form's fields (name: value). A submit does not reload the page.

const types = ["click", "dblclick", "input", "change", "submit", "keydown", "keyup", "focusin", "focusout"];
const subs = [];   // (target; event; name) from listen

const send = (e, el, name) => {
  let value = "";
  if (el && "value" in el) value = el.type === "checkbox" || el.type === "radio" ? String(el.checked) : String(el.value);
  const form = {};
  if (e.type === "submit" && el instanceof HTMLFormElement) {
    e.preventDefault();
    for (const [k, v] of new FormData(el)) form[k] = typeof v === "string" ? v : v.name;
  }
  milang.post("event", { type: e.type, name, id: (el && el.id) || "", value, key: e.key || "", form });
};

const onDocument = (e) => {
  const attr = "data-on-" + e.type;
  const el = e.target instanceof Element ? e.target.closest("[" + attr + "]") : null;
  if (el) send(e, el, el.getAttribute(attr));
  for (const s of subs) {
    if (s.event !== e.type || s.target === "window" || s.target === "document") continue;
    const m = e.target instanceof Element ? e.target.closest(s.target) : null;
    if (m) send(e, m, s.name);
  }
};
for (const t of types) document.addEventListener(t, onDocument);

const listeners = new Map();   // ("window"/"document", event, name) -> handler
const key = (s) => s.target + "\n" + s.event + "\n" + s.name;
milang.on("events.listen", (s) => {
  if (s.target === "window" || s.target === "document") {
    if (listeners.has(key(s))) return;
    const f = (e) => send(e, e.target instanceof Element ? e.target : null, s.name);
    listeners.set(key(s), f);
    (s.target === "window" ? window : document).addEventListener(s.event, f);
  } else {
    if (!types.includes(s.event)) { types.push(s.event); document.addEventListener(s.event, onDocument); }
    if (!subs.some((x) => key(x) === key(s))) subs.push(s);
  }
});
milang.on("events.unlisten", (s) => {
  const f = listeners.get(key(s));
  if (f) { (s.target === "window" ? window : document).removeEventListener(s.event, f); listeners.delete(key(s)); }
  const i = subs.findIndex((x) => key(x) === key(s));
  if (i >= 0) subs.splice(i, 1);
});
