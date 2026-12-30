// scene3d-web (milang-bits-web): scene3d's scenes, drawn with WebGPU where
// the browser has it and WebGL2 otherwise (or as scene.open's backend
// asks). Meshes are sent once; each frame sends what to draw: a camera, a
// light, fog and items (a mesh with a place, turn, scale and colour).
//
// - scene.open (id; width; height; parent; fit; backend): the canvas, made
//   if there is none; when its backend is ready, a "scene.ready" message
//   (id; backend; error): backend "webgpu", "webgl2" or "none".
// - scene.mesh (id; name; positions; normals; colors; indices): flat
//   lists, xyz (rgb) a vertex; no normals: computed; no colours: white.
// - scene.draw (id; frame): frame (camera; light; fog; clear; items).
// - scene.frames, scene.pointer: as the canvas package's ("frame" and
//   "pointer" messages).
// An item with shade (wgsl; glsl; n; extras; uniforms) is drawn with a
// fragment stage of its own: mg_shade(Surface) from the shader package
// gives its colour (vec3 or vec4: n), and Surface has the vertex stage's
// extras after its own fields. An item with vert (wgsl; glsl; rty; whole;
// outs; uniforms) has a vertex stage of its own: mg_vertex(Vertex) gives
// the clip position (whole: it is that vec4), or a struct of it (mclip)
// and outs (name; id; std; wgsl; glsl; flat): pos, normal, color in place
// of the usual (std), and extras, passed on (x<id>). Uniforms (name; ty;
// val) are each frame's; one pipeline (program) is made for each pair.
// Compute (WebGPU only): scene.buffer (id; name; layout; data) keeps a
// buffer of elements laid out as layout (k: f, i, v, m, s; n; fields:
// name, l) says; scene.run (id; kernel; from; out; n) runs kernel
// (wgsl: mg_kernel(i32) reading mgb_<id> buffers; ins; out; outTy;
// uniforms) for n elements into buffer out; scene.read (id; name) posts
// "scene.data" (id; name; data; error).
// An item with inst (name; layout; ty; decls; pos) is drawn once for each
// element of buffer name (WebGPU only): at the element's pos (pos: its
// WGSL, of e), or as its vert says, given the element and its index.
// A frame's blend: "alpha" (unless given), or "add" / "subtract": each
// item's colour (times its alpha) added to (taken from) what is there,
// with no depth test, so overlaps build up: densities projected through
// the view (black clear for add, white for subtract), as plato's
// additive rendering.
// Runs are encoded as they come and submitted together, before anything
// else the GPU does (a draw, a read, a buffer written or remade). Where
// the device has timestamps, each run is timed: scene.timing (id; name)
// posts "scene.times" (id; name; times: (label; ms; runs; total;
// perFrame) each; frames; drawMs) for the runs since the last, by their
// kernel's label ("kernel" unless given): ms over the runs timed, total
// all of them (one goes untimed while the timestamps' buffers are all in
// use), perFrame the label's ms a frame (the timed runs' mean times total
// over frames, the draws); drawMs, a draw's, a frame. Chrome rounds timestamps to 100 us, at each end
// independently, so a sum over many runs is fair and one run is not.
// For tests: window.milangScene.pixel(id, x, y) draws the last frame again
// and gives the pixel at x y (the canvas's units) as "r,g,b,a".
// window.milangScene.wgsl(label): the WGSL of the last kernel made with
// that label.
const scenes = new Map();
// (each label's last kernel's WGSL, for tests: milangScene.wgsl(label))
const wgsls = new Map();
const parentOf = (p) => (p && document.getElementById(p)) || document.getElementById("milang-page") || document.body;

// ── matrices (column-major) ──
const mul = (a, b) => {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s;
  }
  return o;
};
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const lookAt = (eye, target, up) => {
  const z = norm(sub(eye, target)), x = norm(cross(up, z)), y = cross(z, x);
  return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
};
// (depth 0 to 1 for WebGPU, -1 to 1 for WebGL)
const perspective = (fovDeg, aspect, near, far, zeroToOne) => {
  const f = 1 / Math.tan((fovDeg * Math.PI) / 360), nf = 1 / (near - far);
  return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, zeroToOne ? far * nf : (far + near) * nf, -1,
                           0, 0, zeroToOne ? far * near * nf : 2 * far * near * nf, 0]);
};
// (a camera with ortho > 0: orthographic, ortho the view's half-height)
const orthographic = (half, aspect, near, far, zeroToOne) => {
  const nf = 1 / (near - far);
  return new Float32Array([1 / (half * aspect), 0, 0, 0, 0, 1 / half, 0, 0, 0, 0, zeroToOne ? nf : 2 * nf, 0,
                           0, 0, zeroToOne ? near * nf : (far + near) * nf, 1]);
};
// place * yaw (y) * pitch (x) * roll (z) * scale
const model = (p, r, s) => {
  const [cy, sy, cx, sx, cz, sz] = [Math.cos(r[0]), Math.sin(r[0]), Math.cos(r[1]), Math.sin(r[1]), Math.cos(r[2]), Math.sin(r[2])];
  const Ry = [cy, 0, -sy, 0, 0, 1, 0, 0, sy, 0, cy, 0, 0, 0, 0, 1];
  const Rx = [1, 0, 0, 0, 0, cx, sx, 0, 0, -sx, cx, 0, 0, 0, 0, 1];
  const Rz = [cz, sz, 0, 0, -sz, cz, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  const S = [s[0], 0, 0, 0, 0, s[1], 0, 0, 0, 0, s[2], 0, 0, 0, 0, 1];
  const T = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, p[0], p[1], p[2], 1];
  return mul(mul(mul(mul(T, Ry), Rx), Rz), S);
};

// (each item's uniforms: 128 floats, 512 bytes)
//   mvp 0, model 16, color 32, light 36 (dir, lit), lightColor 40 (rgb,
//   ambient), fog 44 (rgb, on), fogRange 48 (near, far), eye 52, view 56,
//   proj 72
const UFLOATS = 128;
const uniforms = (fr, it, cam) => {
  const u = new Float32Array(UFLOATS), m = model(it.pos, it.rot, it.scale);
  u.set(mul(cam.vp, m), 0); u.set(m, 16); u.set(cam.view, 56); u.set(cam.proj, 72);
  u.set(it.color.length === 4 ? it.color : [...it.color, 1], 32);
  const L = fr.light, F = fr.fog;
  u.set([...norm(L.dir), it.lit ? 1 : 0], 36);
  u.set([...L.color, L.ambient], 40);
  u.set([...F.color, F.far > F.near ? 1 : 0], 44);
  u.set([F.near, F.far, 0, 0], 48);
  u.set([...fr.camera.eye, 0], 52);
  return u;
};
const camOf = (fr, aspect, zeroToOne) => {
  const c = fr.camera, view = lookAt(c.eye, c.target, c.up), proj = c.ortho > 0 ? orthographic(c.ortho, aspect, c.near, c.far, zeroToOne) : perspective(c.fov, aspect, c.near, c.far, zeroToOne);
  return { view, proj, vp: mul(proj, view) };
};

// a mesh's arrays, normals computed (each vertex: its faces' normals)
// when none are given, colours white
const meshArrays = (d) => {
  const pos = new Float32Array(d.positions), n = pos.length / 3, idx = new Uint32Array(d.indices);
  let nor = new Float32Array(d.normals);
  if (nor.length !== pos.length) {
    nor = new Float32Array(pos.length);
    for (let i = 0; i + 2 < idx.length; i += 3) {
      const [a, b, c] = [idx[i], idx[i + 1], idx[i + 2]];
      const pa = [pos[a * 3], pos[a * 3 + 1], pos[a * 3 + 2]];
      const fn = cross(sub([pos[b * 3], pos[b * 3 + 1], pos[b * 3 + 2]], pa), sub([pos[c * 3], pos[c * 3 + 1], pos[c * 3 + 2]], pa));
      for (const v of [a, b, c]) for (let k = 0; k < 3; k++) nor[v * 3 + k] += fn[k];
    }
    for (let v = 0; v < n; v++) { const q = norm([nor[v * 3], nor[v * 3 + 1], nor[v * 3 + 2]]); nor.set(q, v * 3); }
  }
  let col = new Float32Array(d.colors);
  if (col.length !== pos.length) col = new Float32Array(pos.length).fill(1);
  return { pos, nor, col, idx };
};

// ── an item's own stages: their uniforms' layout (WGSL's, for a uniform
// buffer) and values, and a key for its pipeline ──
const UTYPES = { float: ["f32", 4, 4, 1], int: ["i32", 4, 4, 1], vec2: ["vec2f", 8, 8, 2], vec3: ["vec3f", 16, 12, 3], vec4: ["vec4f", 16, 16, 4],
                 mat2: ["mat2x2f", 8, 16, 4], mat3: ["mat3x3f", 16, 48, 12], mat4: ["mat4x4f", 16, 64, 16] };
const ownOf = (it) => [...(it.vert ? it.vert.uniforms : []), ...(it.shade ? it.shade.uniforms : [])];
const stagesKey = (it) => (it.inst ? it.inst.ty + ":" + it.inst.pos + "|" : "") + (it.vert ? it.vert.wgsl : "") + "|" + (it.shade ? it.shade.wgsl + "|" + it.shade.n : "") + "|" +
  ownOf(it).map((u) => u.name + ":" + u.ty).join(",");
const extrasOf = (vert) => (vert ? vert.outs.filter((o) => !o.std) : []);
const layoutOf = (own) => {
  let off = 0;
  const fields = own.map((u) => {
    const t = UTYPES[u.ty];
    if (!t) throw new Error("scene: a uniform of type " + u.ty);
    off = Math.ceil(off / t[1]) * t[1];
    const f = { name: u.name, ty: u.ty, wgsl: t[0], off, n: t[3] };
    off += t[2];
    return f;
  });
  const size = Math.ceil(off / 16) * 16;
  if (size > 256) throw new Error("scene: an item's own uniforms take more than 256 bytes");
  return { fields, size };
};
const packInto = (f32, base, own) => {
  const i32 = new Int32Array(f32.buffer);
  layoutOf(own).fields.forEach((f, k) => {
    const v = own[k].val, at = base + f.off / 4;
    if (f.ty === "int") i32[at] = v; else if (f.n === 1) f32[at] = v;
    else if (f.ty === "mat3") for (let c = 0; c < 3; c++) f32.set(v.slice(3 * c, 3 * c + 3), at + 4 * c);
    else f32.set(v, at);
  });
};

// ── buffers' elements: their layout (WGSL's, in storage), packed and
// unpacked ──
const roundUp = (x, a) => Math.ceil(x / a) * a;
const storeOf = (L) => {
  if (L.k === "f" || L.k === "i" || L.k === "u") return { align: 4, size: 4 };
  if (L.k === "v") return { align: L.n === 2 ? 8 : 16, size: L.n * 4 };
  if (L.k === "m") { const c = storeOf({ k: "v", n: L.n }); return { align: c.align, size: roundUp(c.size, c.align) * L.n, col: roundUp(c.size, c.align) }; }
  let off = 0, align = 4;
  const fields = L.fields.map((f) => {
    const st = storeOf(f.l);
    off = roundUp(off, st.align); align = Math.max(align, st.align);
    const at = off; off += st.size;
    return { name: f.name, l: f.l, at };
  });
  return { align, size: roundUp(off, align), fields };
};
const strideOf = (L) => { const st = storeOf(L); return roundUp(st.size, st.align); };
// (what two layouts' bytes have in common: their kinds, not their names)
const sigOf = (L) => L.k === "s" ? "s(" + L.fields.map((f) => sigOf(f.l)).join(",") + ")" : L.k + L.n + (L.e && L.e !== "f" ? L.e : "");
const VEC = ["x", "y", "z", "w"];
const packEl = (L, v, f32, i32, at) => {
  if (L.k === "f") f32[at / 4] = v;
  else if (L.k === "i" || L.k === "u") i32[at / 4] = v | 0;
  else if (L.k === "v") {
    const xs = Array.isArray(v) ? v : Object.values(v);
    if (L.e && L.e !== "f") for (let k = 0; k < L.n; k++) i32[at / 4 + k] = xs[k] | 0;
    else for (let k = 0; k < L.n; k++) f32[at / 4 + k] = xs[k];
  }
  else if (L.k === "m") { const st = storeOf(L); for (let c = 0; c < L.n; c++) packEl({ k: "v", n: L.n }, v["c" + c], f32, i32, at + c * st.col); }
  else for (const f of storeOf(L).fields) packEl(f.l, v[f.name], f32, i32, at + f.at);
};
const unpackEl = (L, f32, i32, at) => {
  if (L.k === "f") return f32[at / 4];
  if (L.k === "i") return i32[at / 4];
  if (L.k === "u") return i32[at / 4] >>> 0;
  if (L.k === "v") {
    const o = {};
    for (let k = 0; k < L.n; k++) o[VEC[k]] = L.e === "i" ? i32[at / 4 + k] : L.e === "u" ? i32[at / 4 + k] >>> 0 : f32[at / 4 + k];
    return o;
  }
  if (L.k === "m") { const st = storeOf(L), o = {}; for (let c = 0; c < L.n; c++) o["c" + c] = unpackEl({ k: "v", n: L.n }, f32, i32, at + c * st.col); return o; }
  const o = {};
  for (const f of storeOf(L).fields) o[f.name] = unpackEl(f.l, f32, i32, at + f.at);
  return o;
};

// ── WebGPU ──
const WGSL_U = `
struct U { mvp: mat4x4f, model: mat4x4f, color: vec4f, light: vec4f, lightColor: vec4f, fog: vec4f, fogRange: vec4f, eye: vec4f,
           view: mat4x4f, proj: mat4x4f };
@group(0) @binding(0) var<uniform> u: U;
`;
const wgslVO = (extras) => "struct VO { @builtin(position) pos: vec4f, @location(0) n: vec3f, @location(1) c: vec4f, @location(2) w: vec3f" +
  extras.map((e, i) => ", @location(" + (3 + i) + ") " + (e.flat ? "@interpolate(flat) " : "") + "x" + e.id + ": " + e.wgsl).join("") + " };\n";
const wgslOwn = (own) => {
  const lay = layoutOf(own);
  return lay.fields.length ? "struct MgU { " + lay.fields.map((f) => "u_" + f.name + ": " + f.wgsl + ",").join(" ") + " }\n" +
    "@group(1) @binding(0) var<uniform> mgu: MgU;\n" : "";
};
// (an item's vertex and fragment stages: its own, or the usual)
const wgslOf = (it) => {
  const vert = it.vert, shade = it.shade, own = wgslOwn(ownOf(it)), vo = wgslVO(extrasOf(vert));
  const outs = vert ? (vert.whole ? "  o.pos = r;\n" : "  o.pos = r.mclip;\n" + vert.outs.map((o) =>
    "  o." + (o.std ? { pos: "w", normal: "n", color: "c" }[o.name] : "x" + o.id) + " = r.m" + o.id + ";\n").join("")) : "";
  const inst = it.inst;
  const insts = inst ? (vert ? "" : inst.decls + "\n") + "@group(2) @binding(0) var<storage, read> mgi: array<" + inst.ty + ">;\n" : "";
  const placed = inst && !vert && inst.pos ? "  let e = mgi[ii];\n  o.w = o.w + " + inst.pos + ";\n  o.pos = u.proj * (u.view * vec4f(o.w, 1.0));\n" : "";
  const vs = WGSL_U + vo + insts + (vert ? own + vert.wgsl : "") + `
@vertex fn vs(@location(0) p: vec3f, @location(1) n: vec3f, @location(2) c: vec3f, @builtin(vertex_index) vi: u32,
              @builtin(instance_index) ii: u32) -> VO {
  var o: VO;
  o.pos = u.mvp * vec4f(p, 1.0);
  o.n = (u.model * vec4f(n, 0.0)).xyz;
  o.c = vec4f(c, 1.0) * u.color;
  o.w = (u.model * vec4f(p, 1.0)).xyz;
` + placed + (vert ? "  let r = mg_vertex(Vertex(p, n, o.c, i32(vi), u.model, u.view, u.proj, u.eye.xyz" +
    (inst ? ", mgi[ii], i32(ii)" : "") + "));\n" + outs : "") + `  return o;
}`;
  const fog = `
fn mg_fog(c: vec3f, w: vec3f) -> vec3f {
  var rgb = c;
  if (u.fog.w > 0.5) {
    let f = clamp((distance(w, u.eye.xyz) - u.fogRange.x) / max(u.fogRange.y - u.fogRange.x, 0.001), 0.0, 1.0);
    rgb = mix(rgb, u.fog.rgb, f);
  }
  return rgb;
}
`;
  const fs = WGSL_U + vo + fog + (shade ? own + shade.wgsl + `
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let s = Surface(i.w, normalize(i.n), i.c, u.eye.xyz, normalize(u.light.xyz), u.lightColor.rgb, u.lightColor.w` +
    shade.extras.map((id) => ", i.x" + id).join("") + `);
  let o = mg_shade(s);
  return ` + (shade.n === 4 ? "vec4f(mg_fog(o.rgb, i.w), o.a);" : "vec4f(mg_fog(o, i.w), i.c.a);") + `
}` : `
@fragment fn fs(i: VO) -> @location(0) vec4f {
  var rgb = i.c.rgb;
  if (u.light.w > 0.5) {
    let l = max(dot(normalize(i.n), -normalize(u.light.xyz)), 0.0);
    rgb = rgb * (vec3f(u.lightColor.w) + l * u.lightColor.rgb);
  }
  return vec4f(mg_fog(rgb, i.w), i.c.a);
}`);
  return { vs, fs };
};

// (samples a pixel, WebGPU: 4, the one count besides 1 every device has)
const SAMPLES = 4;
const initWebGPU = async (s) => {
  if (!navigator.gpu) throw new Error("no WebGPU");
  // (asked again if there is none at first: a browser may have none for
  // a moment while its GPU process starts)
  let adapter = null;
  for (let i = 0; i < 6 && !adapter; i++) {
    if (i) await new Promise((r) => setTimeout(r, 300));
    adapter = await navigator.gpu.requestAdapter();
  }
  if (!adapter) throw new Error("no WebGPU adapter");
  // (buffers as large as the adapter allows, not the defaults' 128 MB)
  const timed = adapter.features.has("timestamp-query");
  const device = await adapter.requestDevice({ requiredFeatures: timed ? ["timestamp-query"] : [], requiredLimits: {
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } });
  device.addEventListener("uncapturederror", (e) => console.error("scene (webgpu): " + e.error.message));
  device.lost.then((info) => { if (info.reason !== "destroyed") console.error("scene (webgpu): device lost: " + info.message); });
  const ctx = s.el.getContext("webgpu");
  if (!ctx) throw new Error("no WebGPU context");
  const format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: "opaque" });
  // (a first frame, cleared and shown: some implementations, SwiftShader's
  // among them, lose the device once a canvas presents, and WebGL2 serves)
  const enc = device.createCommandEncoder();
  enc.beginRenderPass({ colorAttachments: [{ view: ctx.getCurrentTexture().createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 },
                                             loadOp: "clear", storeOp: "store" }] }).end();
  device.queue.submit([enc.finish()]);
  await new Promise((r) => requestAnimationFrame(r));
  await Promise.race([device.queue.onSubmittedWorkDone(),
                      new Promise((_, no) => setTimeout(() => no(new Error("timed out")), 3000))])
    .catch((e) => { throw new Error("WebGPU canvas unusable: " + (e.message || e)); });
  const moduleOf = (code) => {
    const m = device.createShaderModule({ code });
    m.getCompilationInfo().then((info) => {
      const errs = info.messages.filter((x) => x.type === "error");
      if (errs.length) console.error("scene (webgpu): a shader: " + errs.map((x) => x.lineNum + ": " + x.message).join("; ") + "\n" + code);
    });
    return m;
  };
  const layout = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
                                                            buffer: { type: "uniform", hasDynamicOffset: true } }] });
  const layout1 = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
                                                             buffer: { type: "uniform", hasDynamicOffset: true } }] });
  // (an instanced item's: its buffer, group 2; group 1 empty if it has
  // no uniforms of its own)
  const layout2 = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } }] });
  const layoutNone = device.createBindGroupLayout({ entries: [] });
  const bindNone = device.createBindGroup({ layout: layoutNone, entries: [] });
  const instBinds = new WeakMap();
  const instBind = (buf) => {
    if (!instBinds.has(buf)) instBinds.set(buf, device.createBindGroup({ layout: layout2, entries: [{ binding: 0, resource: { buffer: buf } }] }));
    return instBinds.get(buf);
  };
  const pipelines = new Map();
  const pipeline = (fmt, it, blend) => {
    const key = fmt + "|" + blend + "|" + stagesKey(it);
    if (!pipelines.has(key)) {
      const over = blend === "add" || blend === "subtract", op = blend === "subtract" ? "reverse-subtract" : "add";
      const vb = (loc) => ({ arrayStride: 12, attributes: [{ shaderLocation: loc, offset: 0, format: "float32x3" }] });
      const code = wgslOf(it);
      const own = ownOf(it).length;
      pipelines.set(key, device.createRenderPipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: it.inst ? [layout, own ? layout1 : layoutNone, layout2] : own ? [layout, layout1] : [layout] }),
        vertex: { module: moduleOf(code.vs), entryPoint: "vs", buffers: [vb(0), vb(1), vb(2)] },
        fragment: { module: moduleOf(code.fs), entryPoint: "fs", targets: [{ format: fmt, blend: over ? {
          color: { srcFactor: "src-alpha", dstFactor: "one", operation: op }, alpha: { srcFactor: "one", dstFactor: "one", operation: "add" } } : {
          color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
          alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" } } }] },
        primitive: { topology: "triangle-list", cullMode: "none" },
        depthStencil: { format: "depth24plus", depthWriteEnabled: !over, depthCompare: over ? "always" : "less" },
        multisample: { count: SAMPLES },
      }));
    }
    return pipelines.get(key);
  };
  const bufs = new Map();
  // (runs encoded into one encoder, submitted by flush; with timestamps,
  // a pair of queries a run (and a draw), resolved at each flush into a
  // readback buffer (a few, in turn), their sums kept by label)
  let enc0 = null, ubs = [], slots = [];
  const QN = 2048, qset = timed ? device.createQuerySet({ type: "timestamp", count: QN }) : null;
  const qres = timed ? device.createBuffer({ size: QN * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) : null;
  const qback = timed ? [0, 1, 2].map(() => ({ buf: device.createBuffer({ size: QN * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), busy: false })) : [];
  // (sums: each label's timed runs' ms and count, and all its runs, timed
  // or not (a run goes untimed while every readback buffer is in use);
  // frames: all draws. A label's time a frame: ms / runs * total / frames)
  let sums = new Map(), drawMs = 0, drawn = 0, frames = 0;
  const slot = (label) => {
    if (label === "draw") frames++;
    else { const o = sums.get(label) || { ms: 0, runs: 0, total: 0 }; o.total++; sums.set(label, o); }
    if (!timed || slots.length * 2 + 2 > QN || !qback.some((b) => !b.busy)) return undefined;
    slots.push(label);
    const k = slots.length - 1;
    return { querySet: qset, beginningOfPassWriteIndex: 2 * k, endOfPassWriteIndex: 2 * k + 1 };
  };
  const encoder = () => enc0 || (enc0 = device.createCommandEncoder());
  const flush = () => {
    if (!enc0) return;
    const enc = enc0, used = slots, done = ubs;
    enc0 = null; ubs = []; slots = [];
    let back = null;
    if (used.length) {
      back = qback.find((b) => !b.busy);
      enc.resolveQuerySet(qset, 0, used.length * 2, qres, 0);
      enc.copyBufferToBuffer(qres, 0, back.buf, 0, used.length * 16);
      back.busy = true;
    }
    device.queue.submit([enc.finish()]);
    for (const b of done) b.destroy();
    if (back) back.buf.mapAsync(GPUMapMode.READ, 0, used.length * 16).then(() => {
      const t = new BigInt64Array(back.buf.getMappedRange(0, used.length * 16));
      used.forEach((label, k) => {
        const ms = Number(t[2 * k + 1] - t[2 * k]) / 1e6;
        if (!(ms >= 0 && ms < 1e4)) return;
        if (label === "draw") { drawMs += ms; drawn++; return; }
        const o = sums.get(label) || { ms: 0, runs: 0, total: 0 };
        o.ms += ms; o.runs++; sums.set(label, o);
      });
      back.buf.unmap(); back.busy = false;
    }, () => { back.busy = false; });
  };
  const times = () => {
    const out = { times: [...sums].map(([label, o]) => ({ label, ms: o.ms, runs: o.runs, total: o.total, perFrame: o.runs && frames ? o.ms / o.runs * o.total / frames : 0 })),
      frames, drawMs: drawn ? drawMs / drawn * frames : 0, timed };
    sums = new Map(); drawMs = 0; drawn = 0; frames = 0;
    return out;
  };
  let ubuf = null, ubufSize = 0, bind = null, ubuf1 = null, bind1 = null, depth = null;
  // (frames are drawn SAMPLES times a pixel, then resolved into the target:
  // edges antialiased, as WebGL2's canvas does; a colour target for each
  // format drawn to, the size of the last)
  const msaa = new Map();
  const msaaOf = (fmt, w, h) => {
    const old = msaa.get(fmt);
    if (old && old.width === w && old.height === h) return old;
    if (old) old.destroy();
    const t = device.createTexture({ size: [w, h], format: fmt, sampleCount: SAMPLES, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    msaa.set(fmt, t);
    return t;
  };
  const meshes = new Map();
  const buffer = (data, usage) => {
    const b = device.createBuffer({ size: Math.max(4, data.byteLength), usage: usage | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(b, 0, data);
    return b;
  };
  const render = (fr, view, fmt, w, h) => {
    if (!depth || depth.width !== w || depth.height !== h) {
      if (depth) depth.destroy();
      depth = device.createTexture({ size: [w, h], format: "depth24plus", sampleCount: SAMPLES, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    }
    const items = fr.items.filter((it) => meshes.has(it.mesh) && (!it.inst || bufs.has(it.inst.name)));
    // (each item's: 512 bytes of the usual, 256 of its own)
    const need = Math.max(1, items.length) * 512;
    if (need > ubufSize) {
      if (ubuf) ubuf.destroy();
      ubufSize = Math.max(need, ubufSize * 2);
      ubuf = device.createBuffer({ size: ubufSize, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      bind = device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: ubuf, size: 512 } }] });
      if (ubuf1) ubuf1.destroy();
      ubuf1 = device.createBuffer({ size: ubufSize / 2, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      bind1 = device.createBindGroup({ layout: layout1, entries: [{ binding: 0, resource: { buffer: ubuf1, size: 256 } }] });
    }
    const cam = camOf(fr, s.w / s.h, true), all = new Float32Array(items.length * UFLOATS), own = new Float32Array(items.length * 64);
    items.forEach((it, i) => { all.set(uniforms(fr, it, cam), i * UFLOATS); if (ownOf(it).length) packInto(own, i * 64, ownOf(it)); });
    if (items.length) { device.queue.writeBuffer(ubuf, 0, all); device.queue.writeBuffer(ubuf1, 0, own); }
    const enc = encoder();
    const c = fr.clear;
    const pass = enc.beginRenderPass({ timestampWrites: slot("draw"),
      colorAttachments: [{ view: msaaOf(fmt, w, h).createView(), resolveTarget: view, clearValue: { r: c[0], g: c[1], b: c[2], a: 1 },
                           loadOp: "clear", storeOp: "discard" }],
      depthStencilAttachment: { view: depth.createView(), depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" },
    });
    items.forEach((it, i) => {
      const m = meshes.get(it.mesh);
      pass.setPipeline(pipeline(fmt, it, fr.blend || "alpha"));
      pass.setBindGroup(0, bind, [i * 512]);
      if (ownOf(it).length) pass.setBindGroup(1, bind1, [i * 256]);
      else if (it.inst) pass.setBindGroup(1, bindNone);
      if (it.inst) pass.setBindGroup(2, instBind(bufs.get(it.inst.name).buf));
      pass.setVertexBuffer(0, m.pos); pass.setVertexBuffer(1, m.nor); pass.setVertexBuffer(2, m.col);
      pass.setIndexBuffer(m.idx, "uint32");
      pass.drawIndexed(m.count, it.inst ? bufs.get(it.inst.name).n : 1);
    });
    pass.end();
    return enc;
  };
  // ── compute ──
  const kernels = new Map();
  const STORE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST | GPUBufferUsage.VERTEX;
  const keep = (name, L, n, data) => {
    const old = bufs.get(name), stride = strideOf(L), size = Math.max(16, n * stride);
    if (size > device.limits.maxStorageBufferBindingSize || size > device.limits.maxBufferSize)
      throw new Error("scene: buffer " + name + " would be " + size + " bytes, more than this device's " +
        Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize));
    let buf = old && old.buf.size === size ? old.buf : null;
    if (!buf || data) flush();
    if (!buf) { if (old) old.buf.destroy(); buf = device.createBuffer({ size, usage: STORE }); }
    if (data) device.queue.writeBuffer(buf, 0, data);
    bufs.set(name, { buf, layout: L, n, stride, sig: sigOf(L) });
    return buf;
  };
  const kernelWgsl = (k) => {
    const own = layoutOf(k.uniforms), last = k.ins.length + 1;
    return k.ins.map((b, j) => "@group(0) @binding(" + j + ") var<storage, read> mgb_" + b.id + ": array<" + b.ty + ">;\n").join("") +
      "@group(0) @binding(" + k.ins.length + ") var<storage, read_write> mg_out: array<" + k.outTy + ">;\n" +
      (own.fields.length ? "struct MgU { " + own.fields.map((f) => "u_" + f.name + ": " + f.wgsl + ",").join(" ") + " }\n" +
        "@group(0) @binding(" + last + ") var<uniform> mgu: MgU;\n" : "") + k.wgsl + "\n" + (k.main || `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * 64u;
  if (i >= arrayLength(&mg_out)) { return; }` + k.ins.map((b) => `
  _ = arrayLength(&mgb_` + b.id + `);`).join("") + `
  mg_out[i] = mg_kernel(i32(i));
}`);
  };
  const kernelOf = (k) => {
    const key = k.wgsl + "|" + (k.main || "") + "|" + k.ins.map((b) => b.ty).join(",") + "|" + k.outTy + "|" + k.uniforms.map((u) => u.name + ":" + u.ty).join(",");
    if (!kernels.has(key)) {
      const code = kernelWgsl(k);
      wgsls.set(k.label || "kernel", code);
      kernels.set(key, device.createComputePipeline({ layout: "auto", compute: { module: moduleOf(code), entryPoint: "main" } }));
    }
    return kernels.get(key);
  };
  const run = (d) => {
    const k = d.kernel, ins = k.ins.map((b) => {
      const name = d.from[b.name], have = bufs.get(name);
      if (!have) throw new Error("no buffer " + name + " (for " + b.name + ")");
      if (have.sig !== sigOf(b.layout)) throw new Error("buffer " + name + " holds " + have.sig + ", not the " + sigOf(b.layout) + " " + b.name + " is");
      if (name === d.out) throw new Error("buffer " + name + " is read and written by one run: run two in turn");
      return have.buf;
    });
    const out = keep(d.out, k.out, d.n, null), pipe = kernelOf(k), entries = ins.map((b, j) => ({ binding: j, resource: { buffer: b } }));
    entries.push({ binding: ins.length, resource: { buffer: out } });
    // (its uniforms: a buffer for this run, gone once it has run)
    let ub = null;
    if (k.uniforms.length) {
      const lay = layoutOf(k.uniforms), f32 = new Float32Array(Math.max(4, lay.size / 4));
      packInto(f32, 0, k.uniforms);
      ub = buffer(f32, GPUBufferUsage.UNIFORM);
      entries.push({ binding: ins.length + 1, resource: { buffer: ub } });
    }
    const pass = encoder().beginComputePass({ timestampWrites: slot(k.label || "kernel") });
    pass.setPipeline(pipe);
    pass.setBindGroup(0, device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries }));
    // (past maxComputeWorkgroupsPerDimension workgroups, rows of them; a
    // reducing kernel's, an element a workgroup)
    const groups = Math.ceil(d.n / (k.per || 64)), maxG = device.limits.maxComputeWorkgroupsPerDimension;
    const gx = Math.min(groups, maxG), gy = Math.ceil(groups / gx);
    if (gy > maxG) throw new Error("scene.run: " + d.n + " elements are more than a dispatch can have");
    pass.dispatchWorkgroups(gx, gy);
    pass.end();
    if (ub) ubs.push(ub);
  };
  const read = async (d) => {
    const b = bufs.get(d.name);
    if (!b) return { error: "no buffer " + d.name };
    const size = b.n * b.stride, out = device.createBuffer({ size: Math.max(16, size), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = encoder();
    if (size) enc.copyBufferToBuffer(b.buf, 0, out, 0, size);
    flush();
    await out.mapAsync(GPUMapMode.READ);
    const bytes = out.getMappedRange().slice(0), f32 = new Float32Array(bytes), i32 = new Int32Array(bytes);
    out.unmap(); out.destroy();
    const data = [];
    for (let i = 0; i < b.n; i++) data.push(unpackEl(b.layout, f32, i32, i * b.stride));
    return { data };
  };
  return {
    name: "webgpu",
    buffer: (d) => {
      const n = d.data.length, stride = strideOf(d.layout), bytes = new ArrayBuffer(Math.max(16, n * stride));
      const f32 = new Float32Array(bytes), i32 = new Int32Array(bytes);
      d.data.forEach((v, i) => packEl(d.layout, v, f32, i32, i * stride));
      keep(d.name, d.layout, n, bytes);
    },
    run, read, times,
    mesh: (d) => {
      flush();
      const a = meshArrays(d), old = meshes.get(d.name);
      if (old) for (const b of [old.pos, old.nor, old.col, old.idx]) b.destroy();
      meshes.set(d.name, { pos: buffer(a.pos, GPUBufferUsage.VERTEX), nor: buffer(a.nor, GPUBufferUsage.VERTEX),
                           col: buffer(a.col, GPUBufferUsage.VERTEX), idx: buffer(a.idx, GPUBufferUsage.INDEX), count: a.idx.length });
    },
    draw: (fr) => {
      const tex = ctx.getCurrentTexture();
      render(fr, tex.createView(), format, tex.width, tex.height);
      flush();
    },
    pixel: async (fr, px, py) => {
      const w = s.el.width, h = s.el.height;
      const tex = device.createTexture({ size: [w, h], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
      const enc = render(fr, tex.createView(), "rgba8unorm", w, h);
      const out = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      enc.copyTextureToBuffer({ texture: tex, origin: [px, py] }, { buffer: out, bytesPerRow: 256 }, [1, 1]);
      flush();
      await out.mapAsync(GPUMapMode.READ);
      const v = [...new Uint8Array(out.getMappedRange(), 0, 4)];
      out.unmap(); out.destroy(); tex.destroy();
      return v.join(",");
    },
  };
};

// ── WebGL2 ──
const glslOwn = (own) => own.map((u) => "uniform " + u.ty + " mgu_" + u.name + ";\n").join("");
const glslVary = (dir, extras) => extras.map((e) => (e.flat ? "flat " : "") + dir + " " + e.glsl + " x" + e.id + ";\n").join("");
// (an item's vertex and fragment shaders: its own, or the usual)
const glslOf = (it) => {
  const vert = it.vert, shade = it.shade, own = glslOwn(ownOf(it)), extras = extrasOf(vert);
  const outs = vert ? (vert.whole ? "  gl_Position = r;\n" : "  gl_Position = r.mclip;\n" + vert.outs.map((o) =>
    "  " + (o.std ? { pos: "v_w", normal: "v_n", color: "v_c" }[o.name] : "x" + o.id) + " = r.m" + o.id + ";\n").join("")) : "";
  const vs = `#version 300 es
layout(location = 0) in vec3 p; layout(location = 1) in vec3 n; layout(location = 2) in vec3 c;
uniform mat4 u_mvp, u_model, u_view, u_proj; uniform vec4 u_color, u_eye;
out vec3 v_n; out vec4 v_c; out vec3 v_w;
` + glslVary("out", extras) + (vert ? own + vert.glsl : "") + `
void main() {
  gl_Position = u_mvp * vec4(p, 1.0);
  v_n = (u_model * vec4(n, 0.0)).xyz; v_c = vec4(c, 1.0) * u_color; v_w = (u_model * vec4(p, 1.0)).xyz;
` + (vert ? "  " + vert.rty + " r = mg_vertex(Vertex(p, n, v_c, gl_VertexID, u_model, u_view, u_proj, u_eye.xyz));\n" + outs : "") + `}`;
  const fs = `#version 300 es
precision highp float;
in vec3 v_n; in vec4 v_c; in vec3 v_w;
` + glslVary("in", extras) + `uniform vec4 u_light, u_lightColor, u_fog, u_fogRange, u_eye;
out vec4 o;
vec3 mg_fog(vec3 c) {
  vec3 rgb = c;
  if (u_fog.w > 0.5) {
    float f = clamp((distance(v_w, u_eye.xyz) - u_fogRange.x) / max(u_fogRange.y - u_fogRange.x, 0.001), 0.0, 1.0);
    rgb = mix(rgb, u_fog.rgb, f);
  }
  return rgb;
}
` + (shade ? own + shade.glsl + `
void main() {
  Surface s = Surface(v_w, normalize(v_n), v_c, u_eye.xyz, normalize(u_light.xyz), u_lightColor.rgb, u_lightColor.w` +
    shade.extras.map((id) => ", x" + id).join("") + `);
  ` + (shade.n === 4 ? "vec4 c = mg_shade(s); o = vec4(mg_fog(c.rgb), c.a);" : "o = vec4(mg_fog(mg_shade(s)), v_c.a);") + `
}` : `
void main() {
  vec3 rgb = v_c.rgb;
  if (u_light.w > 0.5) {
    float l = max(dot(normalize(v_n), -normalize(u_light.xyz)), 0.0);
    rgb = rgb * (vec3(u_lightColor.w) + l * u_lightColor.rgb);
  }
  o = vec4(mg_fog(rgb), v_c.a);
}`);
  return { vs, fs };
};

const initWebGL2 = (s) => {
  const gl = s.el.getContext("webgl2", { antialias: true });
  if (!gl) throw new Error("no WebGL2");
  const sh = (type, src) => {
    const x = gl.createShader(type); gl.shaderSource(x, src); gl.compileShader(x);
    if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(x));
    return x;
  };
  const programOf = (code, own) => {
    const prog = gl.createProgram();
    gl.attachShader(prog, sh(gl.VERTEX_SHADER, code.vs)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, code.fs)); gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    const loc = {}, mine = {};
    for (const n of ["mvp", "model", "color", "light", "lightColor", "fog", "fogRange", "eye", "view", "proj"]) loc[n] = gl.getUniformLocation(prog, "u_" + n);
    for (const u of own) mine[u.name] = gl.getUniformLocation(prog, "mgu_" + u.name);
    return { prog, loc, mine };
  };
  const plain = programOf(glslOf({}), []);
  const programs = new Map();
  const programFor = (it) => {
    if (!it.vert && !it.shade) return plain;
    const key = stagesKey(it);
    if (!programs.has(key)) {
      let p = null;
      const code = glslOf(it);
      try { p = programOf(code, ownOf(it)); }
      catch (e) { console.error("scene (webgl2): a shader: " + (e.message || e) + "\n" + code.vs + "\n" + code.fs); }
      programs.set(key, p);
    }
    return programs.get(key) || plain;
  };
  const meshes = new Map();
  const render = (fr) => {
    const c = fr.clear;
    gl.viewport(0, 0, s.el.width, s.el.height);
    gl.clearColor(c[0], c[1], c[2], 1); gl.clearDepth(1);
    const over = fr.blend === "add" || fr.blend === "subtract";
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(over ? gl.ALWAYS : gl.LESS); gl.depthMask(!over);
    gl.enable(gl.BLEND);
    if (over) { gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE, gl.ONE, gl.ONE); gl.blendEquation(fr.blend === "subtract" ? gl.FUNC_REVERSE_SUBTRACT : gl.FUNC_ADD); }
    else { gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.blendEquation(gl.FUNC_ADD); }
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.depthMask(!over);
    const cam = camOf(fr, s.w / s.h, false);
    for (const it of fr.items) {
      const m = meshes.get(it.mesh);
      if (!m) continue;
      if (it.inst && !s.warnedInst) { s.warnedInst = true; console.error("scene (webgl2): instances need WebGPU: each instanced item is drawn once"); }
      const P = programFor(it), loc = P.loc;
      gl.useProgram(P.prog);
      if (P !== plain) for (const v of ownOf(it)) {
        const l = P.mine[v.name];
        if (v.ty === "int") gl.uniform1i(l, v.val); else if (v.ty === "float") gl.uniform1f(l, v.val);
        else if (v.ty === "mat4") gl.uniformMatrix4fv(l, false, v.val);
        else if (v.ty === "mat3") gl.uniformMatrix3fv(l, false, v.val);
        else if (v.ty === "mat2") gl.uniformMatrix2fv(l, false, v.val);
        else gl["uniform" + v.ty.slice(3) + "fv"](l, v.val);
      }
      const u = uniforms(fr, it, cam);
      gl.uniformMatrix4fv(loc.mvp, false, u.subarray(0, 16)); gl.uniformMatrix4fv(loc.model, false, u.subarray(16, 32));
      gl.uniformMatrix4fv(loc.view, false, u.subarray(56, 72)); gl.uniformMatrix4fv(loc.proj, false, u.subarray(72, 88));
      gl.uniform4fv(loc.color, u.subarray(32, 36)); gl.uniform4fv(loc.light, u.subarray(36, 40));
      gl.uniform4fv(loc.lightColor, u.subarray(40, 44)); gl.uniform4fv(loc.fog, u.subarray(44, 48));
      gl.uniform4fv(loc.fogRange, u.subarray(48, 52)); gl.uniform4fv(loc.eye, u.subarray(52, 56));
      gl.bindVertexArray(m.vao);
      gl.drawElements(gl.TRIANGLES, m.count, gl.UNSIGNED_INT, 0);
    }
    gl.bindVertexArray(null);
  };
  return {
    name: "webgl2",
    buffer: () => {},
    run: () => { throw new Error("no compute on WebGL2"); },
    read: async () => ({ error: "no compute on WebGL2" }),
    mesh: (d) => {
      const a = meshArrays(d), old = meshes.get(d.name);
      if (old) { gl.deleteVertexArray(old.vao); for (const b of old.bufs) gl.deleteBuffer(b); }
      const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
      const bufs = [a.pos, a.nor, a.col].map((data, i) => {
        const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 0, 0);
        return b;
      });
      const ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, a.idx, gl.STATIC_DRAW);
      gl.bindVertexArray(null);
      meshes.set(d.name, { vao, bufs: [...bufs, ib], count: a.idx.length });
    },
    draw: render,
    pixel: async (fr, px, py) => {
      render(fr);
      const v = new Uint8Array(4);
      gl.readPixels(px, s.el.height - 1 - py, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, v);
      return [...v].join(",");
    },
  };
};

// ── the canvas, its frames and pointers ──
const resize = (s) => {
  const dpr = window.devicePixelRatio || 1;
  let cssW = s.w, cssH = s.h;
  if (s.fit === "contain") {
    const avail = Math.max(1, s.el.parentElement ? s.el.parentElement.clientWidth : window.innerWidth);
    const k = Math.min(avail / s.w, (window.innerHeight - 8) / s.h);
    cssW = Math.max(1, Math.floor(s.w * k)); cssH = Math.max(1, Math.floor(s.h * k));
  }
  s.el.style.width = cssW + "px"; s.el.style.height = cssH + "px";
  s.el.width = Math.round(cssW * dpr); s.el.height = Math.round(cssH * dpr);
  if (s.gfx && s.last) s.gfx.draw(s.last);
};

const open = (d) => {
  if (scenes.has(d.id)) return scenes.get(d.id);
  let el = document.getElementById(d.id);
  if (!el) { el = document.createElement("canvas"); el.id = d.id; parentOf(d.parent).appendChild(el); }
  el.style.display = "block"; el.style.touchAction = "none";
  const s = { el, w: d.width || 640, h: d.height || 360, fit: d.fit || "contain", gfx: null, last: null,
              frames: null, waiting: false, lastT: 0, pointer: null, listeners: [] };
  scenes.set(d.id, s);
  resize(s);
  window.addEventListener("resize", () => resize(s));
  const want = d.backend || "auto";
  s.q = (async () => {
    const errs = [];
    if (want !== "webgl2") { try { s.gfx = await initWebGPU(s); } catch (e) { errs.push(String(e.message || e)); } }
    // (a canvas keeps the kind of context it first gave: WebGL2 draws on a
    // new one in its place)
    if (!s.gfx && want !== "webgpu" && errs.length) {
      const el = document.createElement("canvas");
      el.id = s.el.id; el.style.cssText = s.el.style.cssText; el.width = s.el.width; el.height = s.el.height;
      s.el.replaceWith(el); s.el = el;
      for (const [t, f] of s.listeners) el.addEventListener(t, f);
    }
    if (!s.gfx && want !== "webgpu") { try { s.gfx = initWebGL2(s); } catch (e) { errs.push(String(e.message || e)); } }
    milang.post("scene.ready", { id: d.id, backend: s.gfx ? s.gfx.name : "none", error: errs.join("; ") });
  })();
  return s;
};
const later = (s, f) => { s.q = s.q.then(() => { if (s.gfx) return f(); }).catch((e) => console.error("scene: " + (e.stack || e))); };

milang.on("scene.open", (d) => { open(d); });
milang.on("scene.mesh", (d) => { const s = open(d); later(s, () => s.gfx.mesh(d)); });
milang.on("scene.draw", (d) => {
  const s = open(d);
  s.pending = d.frame;
  later(s, () => { if (s.pending) { s.last = s.pending; s.pending = null; s.gfx.draw(s.last); } s.waiting = false; });
  if (!s.gfx) s.waiting = false;
});
milang.on("scene.buffer", (d) => { const s = open(d); later(s, () => s.gfx.buffer(d)); });
milang.on("scene.run", (d) => { const s = open(d); later(s, () => s.gfx.run(d)); });
milang.on("scene.read", (d) => {
  const s = open(d);
  s.q = s.q.then(async () => {
    const r = s.gfx ? await s.gfx.read(d) : { error: "no backend" };
    milang.post("scene.data", { id: d.id, name: d.name, data: r.data || [], error: r.error || "" });
  }).catch((e) => milang.post("scene.data", { id: d.id, name: d.name, data: [], error: String(e.message || e) }));
});
milang.on("scene.skip", (d) => { open(d).waiting = false; });
milang.on("scene.timing", (d) => {
  const s = open(d);
  later(s, () => milang.post("scene.times", Object.assign({ id: d.id, name: d.name }, s.gfx.times ? s.gfx.times() : { times: [], frames: 0, drawMs: 0, timed: false })));
});

const tick = (id) => (now) => {
  const s = scenes.get(id);
  if (!s || !s.frames) return;
  if (!s.waiting) {
    const t = now / 1000, dt = s.lastT ? t - s.lastT : 0;
    s.lastT = t; s.waiting = true;
    milang.post("frame", { name: s.frames, t, dt });
  }
  requestAnimationFrame(tick(id));
};
milang.on("scene.frames", (d) => {
  const s = open(d), was = s.frames;
  s.frames = d.on ? d.name : null;
  if (d.on && !was) { s.waiting = false; s.lastT = 0; requestAnimationFrame(tick(d.id)); }
});
milang.on("scene.pointer", (d) => {
  const s = open(d);
  if (s.pointer) { s.pointer = d.name; return; }
  s.pointer = d.name;
  let moved = null;
  const flush = () => { if (moved) { milang.post("pointer", moved); moved = null; } };
  const send = (e) => {
    const r = s.el.getBoundingClientRect();
    const x = (e.clientX - r.left) * s.w / Math.max(1, r.width), y = (e.clientY - r.top) * s.h / Math.max(1, r.height);
    if (e.type === "pointerdown") { try { s.el.setPointerCapture(e.pointerId); } catch (_) {} e.preventDefault(); }
    const m = { name: s.pointer, type: e.type, x, y, buttons: e.buttons, pointerId: e.pointerId };
    if (e.type === "pointermove") { if (!moved) requestAnimationFrame(flush); moved = m; }
    else { flush(); milang.post("pointer", m); }
  };
  for (const t of ["pointerdown", "pointermove", "pointerup", "pointercancel"]) s.listeners.push([t, send]);
  s.listeners.push(["contextmenu", (e) => e.preventDefault()]);
  for (const [t, f] of s.listeners) s.el.addEventListener(t, f);
});

window.milangScene = {
  wgsl: (label) => wgsls.get(label),
  backend: (id) => { const s = scenes.get(id); return s && s.gfx ? s.gfx.name : null; },
  pixel: async (id, x, y) => {
    const s = scenes.get(id);
    if (!s || !s.gfx || !s.last) return null;
    await s.q;
    const k = s.el.width / s.w;
    return s.gfx.pixel(s.last, Math.floor(x * k), Math.floor(y * k));
  },
};
