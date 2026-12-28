// keys (milang-bits-web): keys pressed and released on the page, as "key"
// messages (name; type "down" or "up"; code; key): code the key's place
// ("KeyW", "ArrowLeft", "Space": the same on any layout), key what it
// types ("w", "ArrowLeft", " "). A held key's repeats are not sent, and
// when the window loses focus each held key is released. The keys in
// prevent (arrows and space, unless given) do not scroll the page, except
// in a text field.
let name = null, prevent = [];
const held = new Set();
const typing = (e) => e.target instanceof HTMLElement && (e.target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName));
const post = (type, code, key) => milang.post("key", { name, type, code, key });
window.addEventListener("keydown", (e) => {
  if (name === null || typing(e)) return;
  if (prevent.includes(e.code)) e.preventDefault();
  if (e.repeat || held.has(e.code)) return;
  held.add(e.code); post("down", e.code, e.key);
});
window.addEventListener("keyup", (e) => {
  if (name === null || !held.has(e.code)) return;
  held.delete(e.code); post("up", e.code, e.key);
});
window.addEventListener("blur", () => { for (const c of held) post("up", c, ""); held.clear(); });
milang.on("keys.listen", (d) => { name = d.name; prevent = d.prevent; });
milang.on("keys.stop", () => { name = null; held.clear(); });
