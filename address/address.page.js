// address (milang-bits-web): the page's address. "address.read" (name)
// answers with an "address" message (name; href; query: [(key; value)]);
// "address.set" (query: [(key; value)]) makes those the address's query,
// in place (history.replaceState: no reload, no new history entry; only
// when it differs); "address.copy" (name) puts the address on the
// clipboard and answers with "address.copied" (name; ok).
const queryOf = () => [...new URLSearchParams(window.location.search)].map(([key, value]) => ({ key, value }));
milang.on("address.read", (d) => milang.post("address", { name: d.name, href: window.location.href, query: queryOf() }));
milang.on("address.set", (d) => {
  const q = new URLSearchParams(d.query.map((p) => [p.key, p.value])).toString();
  const url = window.location.pathname + (q ? "?" + q : "") + window.location.hash;
  if (url !== window.location.pathname + window.location.search + window.location.hash) history.replaceState(history.state, "", url);
});
milang.on("address.copy", (d) => {
  const done = (ok) => milang.post("address.copied", { name: d.name, ok });
  if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(window.location.href).then(() => done(true), () => done(false));
  else done(false);
});
