// node chrome.mjs URL CASE.json: open URL in headless Chrome (the DevTools
// protocol, no packages), run the case's steps, print the result as JSON.
//
// CASE.json: { steps: [JS expressions, each run until it gives true, in
// order], final: a JS expression, its value the result, seconds }.
// Printed: { done: all steps ran, final, errors: what the page and its
// workers threw or logged as errors }. An expression may give a promise.
// WebGL2 is SwiftShader's (software), so no GPU is needed; WebGPU needs
// the machine's (gpu).
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

// (node chrome.mjs URL CASE.json gpu: on the machine's GPU (Vulkan), for
// WebGPU, which SwiftShader's canvases do not keep working)
const [url, caseFile, mode] = process.argv.slice(2);
const gpuFlags = mode === "gpu"
  ? ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=vulkan", "--disable-vulkan-surface"]
  : ["--enable-unsafe-swiftshader", "--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader"];
const c = JSON.parse(readFileSync(caseFile, "utf8"));
const profile = mkdtempSync(join(tmpdir(), "milang-chrome-"));
const chrome = spawn(process.env.CHROME || "google-chrome-stable",
  ["--headless=new", ...gpuFlags, "--no-first-run", "--user-data-dir=" + profile,
   "--remote-debugging-port=0", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const quit = (code) => { chrome.kill(); setTimeout(() => { rmSync(profile, { recursive: true, force: true }); process.exit(code); }, 300); };

const wsUrl = await new Promise((resolve) => {
  let buf = "";
  chrome.stderr.on("data", (d) => { buf += d; const m = buf.match(/DevTools listening on (ws:\/\/\S+)/); if (m) resolve(m[1]); });
});
const port = new URL(wsUrl).port;
const page = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => (ws.onopen = r));

let id = 0;
const pending = new Map(), errors = [];
const raw = (msg) => ws.send(JSON.stringify(msg));
ws.onmessage = (e) => {
  const m = JSON.parse(e.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m.result); pending.delete(m.id); }
  if (m.method === "Runtime.exceptionThrown")
    errors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
  if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error")
    errors.push(m.params.args.map((a) => a.value ?? a.description).join(" "));
  if (m.method === "Target.attachedToTarget") {   // (the program's workers: their errors too)
    const sessionId = m.params.sessionId;
    raw({ id: 1e6 + ++id, method: "Runtime.enable", sessionId });
    raw({ id: 1e6 + ++id, method: "Target.setAutoAttach", params: { autoAttach: true, waitForDebuggerOnStart: false, flatten: true }, sessionId });
    raw({ id: 1e6 + ++id, method: "Runtime.runIfWaitingForDebugger", sessionId });
  }
};
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); raw({ id: i, method, params }); });
const evaluate = async (expression) => (await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true })).result.value;

await send("Runtime.enable");
await send("Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: false, flatten: true });
await send("Page.enable");
await send("Page.navigate", { url });

const steps = [...(c.steps || [])];
const until = Date.now() + (c.seconds || 20) * 1000;
while (steps.length && Date.now() < until) {
  await new Promise((r) => setTimeout(r, 100));
  if ((await evaluate(steps[0])) === true) steps.shift();
}
await new Promise((r) => setTimeout(r, 200));
const final = c.final ? await evaluate(c.final) : null;
// (SHOT=file.png: the page as it is then, too)
if (process.env.SHOT) writeFileSync(process.env.SHOT, Buffer.from((await send("Page.captureScreenshot", { format: "png" })).data, "base64"));
console.log(JSON.stringify({ done: steps.length === 0, left: steps.length, final, errors }));
ws.close();
quit(0);
