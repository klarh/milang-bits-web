#!/usr/bin/env python3
"""milang-bits-web tests: programs built for the web, served over HTTP
(with the headers --threads workers needs), and driven in headless Chrome.

    python tests/run.py -m path/to/milang

Needs emcc, node and Chrome (google-chrome-stable, or CHROME=...); without
them it says so and passes. Each case builds a program with each threads
mode it names, runs its steps (JS, each run until it gives true) and
compares the final expression's value.
"""
import argparse, functools, http.server, json, os, shutil, subprocess, sys, tempfile, threading

ap = argparse.ArgumentParser()
ap.add_argument('-m', '--milang', default='milang')
ap.add_argument('-k', help='only cases whose name has this in it')
args = ap.parse_args()
milang = shutil.which(args.milang) or os.path.abspath(args.milang)
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
chrome = os.environ.get('CHROME', 'google-chrome-stable')
missing = [t for t in ('emcc', 'node', chrome) if not shutil.which(t)]
if missing:
    print('skipped: ' + ', '.join(missing) + ' not found')
    sys.exit(0)

js = lambda s: json.dumps(s)
click = lambda sel: '(() => { const e = document.querySelector(%s); if (!e) return false; e.click(); return true })()' % js(sel)
def typing(sel, text):
    # (one character at a time, an input event each: the view re-renders as it is typed)
    return ('(() => { const e = document.querySelector(%s); if (!e) return false; e.focus();'
            ' window.__t = (window.__t || 0); if (window.__t < %d) { e.value = %s.slice(0, ++window.__t);'
            ' e.dispatchEvent(new Event("input", {bubbles: true})); return false } window.__t = 0; return true })()') % (js(sel), len(text), js(text))
text_is = lambda sel, t: '(document.querySelector(%s)?.textContent ?? "").trim() === %s' % (js(sel), js(t))
count_is = lambda sel, n: 'document.querySelectorAll(%s).length === %d' % (js(sel), n)
run_js = lambda code: '(() => { %s; return true })()' % code

px = lambda x, y, id='c': ('(() => { const c = document.getElementById(%s); if (!c) return null;'
                           ' return [...c.getContext("2d").getImageData(%d, %d, 1, 1).data].join(",") })()') % (js(id), x, y)
scene_px_at = lambda sid, x, y, v: '(async () => window.milangScene && (await window.milangScene.pixel(%s, %d, %d)) === %s)()' % (js(sid), x, y, js(v))
# (within 1 of v in each channel: GPUs round halves either way)
scene_px_near = lambda sid, x, y, v: ('(async () => { if (!window.milangScene) return false; const p = (await window.milangScene.pixel(%s, %d, %d)).split(",").map(Number);'
    ' const w = %s.split(",").map(Number); return p.length === 4 && p.every((c, k) => Math.abs(c - w[k]) <= 1); })()') % (js(sid), x, y, js(v))
scene_px_is = lambda x, y, v: '(async () => window.milangScene && (await window.milangScene.pixel("s", %d, %d)) === %s)()' % (x, y, js(v))
key = lambda t, code: run_js('window.dispatchEvent(new KeyboardEvent(%s, {code: %s, key: %s}))' % (js(t), js(code), js(code)))
pointer = lambda t, x, y: run_js('const c = document.getElementById("c"), r = c.getBoundingClientRect();'
                                 ' c.dispatchEvent(new PointerEvent(%s, {clientX: r.left + %d, clientY: r.top + %d, bubbles: true, pointerId: 1}))' % (js(t), x, y))

CASES = [
    dict(name='counter', file='loom/examples/counter.mi', threads=['none', 'async'],
         steps=[click('button:last-child'), click('button:last-child'), click('button:first-child'), click('button:last-child'),
                text_is('span', '2')],
         final='document.querySelector("span").textContent.trim()', want='2'),
    dict(name='todo', file='loom/examples/todo.mi', threads=['none', 'async', 'workers'],
         steps=[typing('#draft', 'milk'),
                run_js('window.__kept = document.activeElement.id === "draft" && document.activeElement.value === "milk"'),
                run_js('document.querySelector("form").requestSubmit()'), count_is('li', 1),
                typing('#draft', 'eggs'), run_js('document.querySelector("form").requestSubmit()'), count_is('li', 2),
                click('li button'), count_is('li', 1)],
         final='JSON.stringify([window.__kept, document.getElementById("draft").value, document.activeElement.id,'
               ' [...document.querySelectorAll("li")].map(l => l.textContent)])',
         want=json.dumps([True, '', 'draft', ['eggs done']], separators=(',', ':'))),
    dict(name='fetch', file='loom/examples/fetch.mi', threads=['async', 'workers'], data={'data.json': '{"greeting": "hello"}'},
         steps=[click('button'), click('button:nth-child(2)'), click('button:nth-child(2)'),
                '(document.querySelector("pre")?.textContent ?? "").includes("greeting")'],
         final='document.querySelector("button:nth-child(2)").textContent + " " + document.querySelector("pre").textContent',
         want='clicked 2 {"greeting": "hello"}'),
    dict(name='clock', file='mailbox/examples/clock.mi', threads=['async', 'workers'], data={'data.json': '{"greeting": "hello"}'},
         steps=['(document.querySelector("p")?.textContent ?? "").startsWith("seconds: 1")',
                click('button'), click('button'), click('button:nth-child(3)'),
                '(document.querySelector("pre")?.textContent ?? "").includes("greeting")',
                '(document.querySelector("p")?.textContent ?? "").startsWith("seconds: 2")'],
         final='document.querySelector("button").textContent + " " + document.querySelector("pre").textContent',
         want='clicked 2 {"greeting": "hello"}'),
    dict(name='mailbox', file='tests/programs/mailbox.mi', threads=['async', 'workers'],
         steps=[text_is('#log', 'later;'), click('#b'), text_is('#log', 'later;click;posted after click;')],
         final='document.getElementById("log").textContent', want='later;click;posted after click;'),
    dict(name='knot-counter', file='knot/examples/counter.mi', threads=['none', 'async'],
         steps=[click('.knot-orr > div:nth-child(3) button'), click('.knot-orr > div:nth-child(3) button'),
                click('.knot-orr > div:nth-child(1) button'), '(document.getElementById("app")?.textContent ?? "").includes(" 1 ")'],
         final='document.getElementById("app").textContent', want='- 1 +'),
    dict(name='knot-greet', file='knot/examples/greet.mi', threads=['none', 'async'],
         steps=['!!document.querySelector("input[name=v]")',
                run_js('document.querySelector("input[name=v]").value = "Ann"; document.querySelector("form").requestSubmit()'),
                '(document.getElementById("app")?.textContent ?? "").includes("Hello, Ann!")',
                click('.knot-orr > div:nth-child(3) button'),
                text_is('#app', 'bye, Ann.')],
         final='document.getElementById("app").textContent', want='bye, Ann.'),
    dict(name='knot-effect', file='tests/programs/knot_effect.mi', threads=['none'],
         steps=['!!document.querySelector("input[type=checkbox]")', click('input[type=checkbox]'),
                text_is('#app', 'agreed True, argv 1')],
         final='document.getElementById("app").textContent', want='agreed True, argv 1'),
    # address: the query read, replaced in place, and the address copied
    dict(name='address', file='tests/programs/address.mi', threads=['none'], query='?a=1%202&z=9',
         steps=[text_is('#log', 'start:1 2:-:2'), 'window.location.search === "?b=x+y&n=1+2"', '!!document.getElementById("copied")'],
         final='document.getElementById("log").textContent + "|" + window.location.search', want='start:1 2:-:2|?b=x+y&n=1+2'),
    dict(name='listen', file='tests/programs/listen.mi', threads=['none'],
         steps=['!!document.getElementById("p")',
                run_js('document.getElementById("p").dispatchEvent(new MouseEvent("mouseover", {bubbles: true}))'),
                text_is('#log', 'over:mouseover::'),
                run_js('document.dispatchEvent(new KeyboardEvent("keydown", {key: "q", bubbles: true}))'),
                text_is('#log', 'key:keydown:q:'),
                run_js('const b = document.getElementById("box"); b.value = "v"; b.dispatchEvent(new Event("change", {bubbles: true}))'),
                text_is('#log', 'changed:change::v')],
         final='document.getElementById("log").textContent', want='changed:change::v'),
    dict(name='scene-webgpu', file='tests/programs/scene.mi', threads=['none'], query='?arg=webgpu', gpu=True, skip='ready:none',
         steps=['(document.getElementById("log")?.textContent ?? "").startsWith("ready:")', scene_px_is(100, 50, '255,0,0,255'),
                scene_px_is(75, 33, '0,255,0,255'), scene_px_is(5, 95, '0,0,255,255')],
         final='document.getElementById("log").textContent', want='ready:webgpu:'),
    dict(name='scene-webgl2', file='tests/programs/scene.mi', threads=['none', 'async'], query='?arg=webgl2',
         steps=['(document.getElementById("log")?.textContent ?? "").startsWith("ready:")', scene_px_is(100, 50, '255,0,0,255'),
                scene_px_is(75, 33, '0,255,0,255'), scene_px_is(5, 95, '0,0,255,255')],
         final='document.getElementById("log").textContent', want='ready:webgl2:'),
    # blend: added on black, taken from white; WebGPU's runs timed by label
    dict(name='blend-webgpu', file='tests/programs/blend.mi', threads=['none'], query='?arg=webgpu-add', gpu=True, skip='ready:none',
         steps=['(document.getElementById("log")?.textContent ?? "").startsWith("ready:")', scene_px_is(83, 50, '102,102,102,255'),
                scene_px_is(100, 50, '204,204,204,255'), scene_px_is(5, 50, '0,0,0,255'), '!!document.getElementById("times")'],
         final='document.getElementById("log").textContent + "|" + document.getElementById("times").textContent', want='ready:webgpu:|doubling:3;timed'),
    dict(name='blend-subtract-webgpu', file='tests/programs/blend.mi', threads=['none'], query='?arg=webgpu-subtract', gpu=True, skip='ready:none',
         steps=['(document.getElementById("log")?.textContent ?? "").startsWith("ready:")', scene_px_is(83, 50, '153,153,153,255'),
                scene_px_is(100, 50, '51,51,51,255'), scene_px_is(5, 50, '255,255,255,255')],
         final='document.getElementById("log").textContent', want='ready:webgpu:'),
    dict(name='blend-webgl2', file='tests/programs/blend.mi', threads=['none'], query='?arg=webgl2-add',
         steps=['(document.getElementById("log")?.textContent ?? "").startsWith("ready:")', scene_px_is(83, 50, '102,102,102,255'),
                scene_px_is(100, 50, '204,204,204,255')],
         final='document.getElementById("log").textContent', want='ready:webgl2:'),
    dict(name='scene-mesh-errors', file='tests/programs/scene_mesh_errors.mi', threads=['none'],
         steps=['(document.getElementById("log")?.textContent ?? "") !== ""'],
         final='document.getElementById("log").textContent',
         want='ok|scene.mesh t: colours (r g b; [] for white) are 3 numbers a vertex: 12 numbers for 3 vertices (9)'
              '|scene.mesh t: normals (x y z; [] to compute them) are 3 numbers a vertex: 3 numbers for 3 vertices (9)'
              '|scene.mesh t: indices are three a triangle: 2'),
    dict(name='shaded-webgpu', file='tests/programs/shaded.mi', threads=['none'], query='?arg=webgpu', gpu=True, skip='ready:none',
         steps=['(document.getElementById("log")?.textContent ?? "").startsWith("ready:")', scene_px_is(90, 50, '51,153,0,255'),
                scene_px_is(110, 50, '51,153,255,255'), scene_px_is(35, 50, '153,153,0,255'), scene_px_is(165, 50, '153,153,153,255')],
         final='document.getElementById("log").textContent', want='ready:webgpu:'),
    dict(name='fragment-webgpu', file='tests/programs/fragment.mi', threads=['none'], query='?arg=webgpu', gpu=True, skip='ready:none',
         steps=['(document.getElementById("log")?.textContent ?? "").startsWith("ready:")', scene_px_is(105, 50, '255,0,0,255'),
                scene_px_is(90, 50, '0,255,0,255'), scene_px_is(110, 35, '0,255,0,255'), scene_px_is(117, 50, '0,0,255,255')],
         final='document.getElementById("log").textContent', want='ready:webgpu:'),
    dict(name='fragment-webgl2', file='tests/programs/fragment.mi', threads=['none'], query='?arg=webgl2',
         steps=['(document.getElementById("log")?.textContent ?? "").startsWith("ready:")', scene_px_is(105, 50, '255,0,0,255'),
                scene_px_is(90, 50, '0,255,0,255'), scene_px_is(110, 35, '0,255,0,255'), scene_px_is(117, 50, '0,0,255,255')],
         final='document.getElementById("log").textContent', want='ready:webgl2:'),
    dict(name='meshes-webgpu', file='tests/programs/meshes.mi', threads=['none'], query='?arg=webgpu', gpu=True, skip='ready:none',
         steps=['(document.getElementById("log")?.textContent ?? "").startsWith("ready:")', scene_px_is(46, 50, '0,255,255,255'),
                scene_px_is(100, 50, '255,0,255,255'), scene_px_is(154, 50, '255,255,0,255'), '(async () => { if (!window.milangScene) return false; for (let y = 15; y < 32; y++) if ((await window.milangScene.pixel("s", 100, y)) !== "0,0,0,255") return true; return false; })()'],
         final='document.getElementById("log").textContent', want='ready:webgpu:'),
    dict(name='meshes-webgl2', file='tests/programs/meshes.mi', threads=['none'], query='?arg=webgl2',
         steps=['(document.getElementById("log")?.textContent ?? "").startsWith("ready:")', scene_px_is(46, 50, '0,255,255,255'),
                scene_px_is(100, 50, '255,0,255,255'), scene_px_is(154, 50, '255,255,0,255'), '(async () => { if (!window.milangScene) return false; for (let y = 15; y < 32; y++) if ((await window.milangScene.pixel("s", 100, y)) !== "0,0,0,255") return true; return false; })()'],
         final='document.getElementById("log").textContent', want='ready:webgl2:'),
    dict(name='textures-webgpu', file='tests/programs/textures.mi', threads=['none'], query='?arg=webgpu', gpu=True, skip='ready:none',
         steps=['(document.getElementById("log")?.textContent ?? "").startsWith("ready:")', scene_px_is(60, 50, '255,0,0,255'), scene_px_is(30, 50, '0,0,0,255'), scene_px_is(140, 50, '102,0,255,255'), scene_px_is(50, 85, '255,0,0,255'), scene_px_is(150, 85, '0,255,0,255'), scene_px_is(50, 95, '0,0,255,255'), scene_px_is(150, 95, '255,255,255,255')],
         final='document.getElementById("log").textContent', want='ready:webgpu:'),
    dict(name='textures-webgl2', file='tests/programs/textures.mi', threads=['none'], query='?arg=webgl2',
         steps=['(document.getElementById("log")?.textContent ?? "").startsWith("ready:")', scene_px_is(60, 50, '255,0,0,255'), scene_px_is(30, 50, '0,0,0,255'), scene_px_is(140, 50, '102,0,255,255'), scene_px_is(50, 85, '255,0,0,255'), scene_px_is(150, 85, '0,255,0,255'), scene_px_is(50, 95, '0,0,255,255'), scene_px_is(150, 95, '255,255,255,255')],
         final='document.getElementById("log").textContent', want='ready:webgl2:'),
    dict(name='shaded-webgl2', file='tests/programs/shaded.mi', threads=['none', 'async'], query='?arg=webgl2',
         steps=['(document.getElementById("log")?.textContent ?? "").startsWith("ready:")', scene_px_is(90, 50, '51,153,0,255'),
                scene_px_is(110, 50, '51,153,255,255'), scene_px_is(35, 50, '153,153,0,255'), scene_px_is(165, 50, '153,153,153,255')],
         final='document.getElementById("log").textContent', want='ready:webgl2:'),
    dict(name='vertex-webgpu', file='tests/programs/vertex.mi', threads=['none'], query='?arg=webgpu', gpu=True, skip='ready:none',
         steps=['(document.getElementById("log")?.textContent ?? "").startsWith("ready:")', scene_px_is(42, 50, '255,0,0,255'),
                scene_px_is(100, 50, '0,0,0,255'), scene_px_is(152, 50, '0,0,255,255'), scene_px_is(163, 50, '255,0,255,255'),
                scene_px_is(100, 20, '0,153,0,255')],
         final='document.getElementById("log").textContent', want='ready:webgpu:'),
    dict(name='vertex-webgl2', file='tests/programs/vertex.mi', threads=['none', 'async'], query='?arg=webgl2',
         steps=['(document.getElementById("log")?.textContent ?? "").startsWith("ready:")', scene_px_is(42, 50, '255,0,0,255'),
                scene_px_is(100, 50, '0,0,0,255'), scene_px_is(152, 50, '0,0,255,255'), scene_px_is(163, 50, '255,0,255,255'),
                scene_px_is(100, 20, '0,153,0,255')],
         final='document.getElementById("log").textContent', want='ready:webgl2:'),
    dict(name='compute-webgpu', file='tests/programs/compute.mi', threads=['none', 'async'], gpu=True, skip='ready:none',
         steps=['(document.getElementById("log")?.textContent ?? "").includes("c=") || (document.getElementById("ready")?.textContent ?? "").startsWith("ready:none")'],
         final='document.getElementById("ready").textContent + "|" + document.getElementById("log").textContent',
         want='ready:webgpu:|a=3.5,-0.25,0,1,-8,0;n=100|c=0,2,4,6,8|'),
    dict(name='reduce-webgpu', file='tests/programs/reduce.mi', threads=['none'], gpu=True, skip='ready:none',
         steps=['(document.getElementById("log")?.textContent ?? "").includes("r=") || (document.getElementById("ready")?.textContent ?? "").startsWith("ready:none")'],
         final='document.getElementById("ready").textContent + "|" + document.getElementById("log").textContent',
         want='ready:webgpu:|r=0,0;4366,37;17501,74;39405,111;70078,148|'),
    dict(name='gpufns-webgpu', file='tests/programs/gpufns.mi', threads=['none'], gpu=True, skip='ready:none',
         steps=['(document.getElementById("log")?.textContent ?? "").includes("r=") || (document.getElementById("ready")?.textContent ?? "").startsWith("ready:none")'],
         final='document.getElementById("ready").textContent + "|" + document.getElementById("log").textContent',
         want='ready:webgpu:|r=same|'),
    dict(name='kernels-webgpu', file='tests/programs/kernels.mi', threads=['none'], gpu=True, skip='ready:none',
         steps=['(document.getElementById("log")?.textContent ?? "").includes("renamed=") || (document.getElementById("ready")?.textContent ?? "").startsWith("ready:none")'],
         final='document.getElementById("ready").textContent + "|" + document.getElementById("log").textContent',
         want='ready:webgpu:|dst=ok|hist=ok|top=ok|counts=ok|slots=ok|gcounts=ok|ccounts=ok|cslots=ok|bstarts=ok|packed=ok|scanned=ok|scanned12=ok|reversed=ok|recs=ok|small=ok|big=ok|half=ok|ou=ok|oi=ok|of=ok|pairs=ok|twice=ok|named=ok|renamed=ok|'),
    dict(name='instanced-webgpu', file='tests/programs/instanced.mi', threads=['none'], gpu=True, skip='ready:none',
         steps=['(document.getElementById("log")?.textContent ?? "").startsWith("ready:")', scene_px_is(42, 50, '255,0,0,255'),
                scene_px_is(158, 50, '255,0,0,255'), scene_px_is(100, 50, '0,0,0,255'), scene_px_is(100, 20, '0,255,0,255'),
                scene_px_is(100, 80, '0,255,0,255'), scene_px_at('c', 42, 50, '255,0,0,255'), scene_px_at('c', 158, 50, '0,0,0,255')],
         final='document.getElementById("log").textContent', want='ready:webgpu:'),
    # GPU-sized work, in place, separate, copy, append, subgroups, f16, paint (WebGPU); and without the device's features
    dict(name='gpu2-webgpu', file='tests/programs/gpu2.mi', threads=['none'], gpu=True, skip='ready:none',
         steps=['(document.getElementById("log")?.textContent ?? "").includes("sampled=") || (document.getElementById("ready")?.textContent ?? "").startsWith("ready:none")'],
         final='document.getElementById("ready").textContent + "|" + document.getElementById("log").textContent',
         want='ready:webgpu:|' + 'g=ok|sa=made|sc=made|sa=updated|sc=updated|sd=ok|nk=[34]|kept=ok|few=ok|p1=ok|grp=%s:ok|bodies=%s|sampled=[10, 110]|' % ('many', 'f16')),
    dict(name='gpu2-nofeatures-webgpu', file='tests/programs/gpu2.mi', threads=['none'], query='?nofeatures', gpu=True, skip='ready:none',
         steps=['(document.getElementById("log")?.textContent ?? "").includes("sampled=") || (document.getElementById("ready")?.textContent ?? "").startsWith("ready:none")'],
         final='document.getElementById("ready").textContent + "|" + document.getElementById("log").textContent',
         want='ready:webgpu:|' + 'g=ok|sa=made|sc=made|sa=updated|sc=updated|sd=ok|nk=[34]|kept=ok|few=ok|p1=ok|grp=%s:ok|bodies=%s|sampled=[10, 110]|' % ('one', 'f32')),
    # lights, blends, shadows, mipmaps, wraps and 32-bit floats, on both backends
    dict(name='extras-webgpu', file='tests/programs/extras.mi', threads=['none'], query='?arg=webgpu', gpu=True, skip='ready:none',
         steps=['(document.getElementById("log")?.textContent ?? "").startsWith("ready:")',
                scene_px_near('suns', 100, 50, '102,49,0,255'), scene_px_near('sunsLit', 100, 50, '102,49,0,255'),
                scene_px_near('point', 100, 50, '127,127,127,255'), scene_px_near('range', 100, 50, '25,25,25,255'),
                scene_px_near('multiply', 100, 50, '0,0,0,255'), scene_px_near('min', 100, 50, '0,0,0,255'),
                scene_px_near('max', 100, 50, '255,255,127,255'), scene_px_near('none', 100, 50, '0,255,0,255'),
                scene_px_near('shadows', 100, 50, '0,0,0,255'), scene_px_near('shadows', 120, 50, '255,0,0,255'),
                scene_px_near('shadows', 80, 50, '255,0,0,255'), scene_px_near('shadows', 130, 50, '255,0,0,255'),
                scene_px_near('mips', 25, 25, '127,0,127,255'), scene_px_near('mips', 25, 75, '127,0,127,255'),
                scene_px_near('mips', 75, 50, '255,0,0,255'), scene_px_near('mips', 125, 50, '0,255,0,255'),
                scene_px_near('mips', 175, 50, '127,0,127,255')],
         final='document.getElementById("log").textContent', want='ready:webgpu:'),
    dict(name='extras-webgl2', file='tests/programs/extras.mi', threads=['none'], query='?arg=webgl2',
         steps=['(document.getElementById("log")?.textContent ?? "").startsWith("ready:")',
                scene_px_near('suns', 100, 50, '102,49,0,255'), scene_px_near('sunsLit', 100, 50, '102,49,0,255'),
                scene_px_near('point', 100, 50, '127,127,127,255'), scene_px_near('range', 100, 50, '25,25,25,255'),
                scene_px_near('multiply', 100, 50, '0,0,0,255'), scene_px_near('min', 100, 50, '0,0,0,255'),
                scene_px_near('max', 100, 50, '255,255,127,255'), scene_px_near('none', 100, 50, '0,255,0,255'),
                scene_px_near('shadows', 100, 50, '0,0,0,255'), scene_px_near('shadows', 120, 50, '255,0,0,255'),
                scene_px_near('shadows', 80, 50, '255,0,0,255'), scene_px_near('shadows', 130, 50, '255,0,0,255'),
                scene_px_near('mips', 25, 25, '127,0,127,255'), scene_px_near('mips', 25, 75, '127,0,127,255'),
                scene_px_near('mips', 75, 50, '255,0,0,255'), scene_px_near('mips', 125, 50, '0,255,0,255'),
                scene_px_near('mips', 175, 50, '127,0,127,255')],
         final='document.getElementById("log").textContent', want='ready:webgl2:'),
    dict(name='canvas', file='tests/programs/canvas.mi', threads=['none', 'async'],
         steps=[px(20, 20) + ' === "255,0,0,255"', px(50, 20) + ' === "0,0,0,255"', px(85, 10) + ' === "128,128,128,255"',
                key('keydown', 'ArrowLeft'), px(50, 20) + ' === "0,255,0,255"',
                key('keyup', 'ArrowLeft'), px(50, 20) + ' === "0,0,0,255"',
                pointer('pointerdown', 70, 30), px(70, 30) + ' === "0,0,255,255"',
                '(document.getElementById("log")?.textContent ?? "").endsWith("frames:many")'],
         final='document.getElementById("log").textContent', want='held:;ptr:70,30;frames:many'),
]

class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()
    def log_message(self, *a): pass
Handler.extensions_map['.mjs'] = 'text/javascript'
Handler.extensions_map['.wasm'] = 'application/wasm'

failures, ran = [], 0
with tempfile.TemporaryDirectory() as out:
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Handler, directory=out))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = 'http://127.0.0.1:%d/' % server.server_address[1]
    for c in CASES:
        if args.k and args.k not in c['name']:
            continue
        for th in c['threads']:
            label = '%s (%s)' % (c['name'], th)
            d = os.path.join(out, c['name'] + '-' + th)
            os.makedirs(d)
            for f, text in c.get('data', {}).items():
                open(os.path.join(d, f), 'w').write(text)
            src = os.path.join(root, c['file'])
            p = subprocess.run([milang, 'compile', '--target', 'web', '--threads', th, os.path.basename(src),
                                '-o', os.path.join(d, 'page.html')], cwd=os.path.dirname(src), capture_output=True, text=True)
            ran += 1
            if p.returncode != 0:
                failures.append(label + ': does not build\n' + p.stderr)
                continue
            case = os.path.join(d, 'case.json')
            json.dump(dict(steps=c['steps'], final=c['final'], seconds=30), open(case, 'w'))
            p = subprocess.run(['node', os.path.join(root, 'tests', 'chrome.mjs'), base + c['name'] + '-' + th + '/page.html' + c.get('query', ''), case] + (['gpu'] if c.get('gpu') else []),
                               capture_output=True, text=True, timeout=120)
            try:
                r = json.loads(p.stdout.strip().splitlines()[-1])
            except Exception:
                failures.append(label + ': ' + p.stdout + p.stderr)
                continue
            if c.get('skip') and str(r.get('final')).startswith(c['skip']):
                print('SKIP: %s (%s)' % (label, r['final']))
            elif not r.get('done') or r.get('final') != c['want'] or r.get('errors'):
                failures.append('%s: %s' % (label, json.dumps(r)))
            else:
                print('PASS: ' + label)
    server.shutdown()

for f in failures:
    print('FAIL: ' + f)
print('%d passed, %d failed' % (ran - len(failures), len(failures)))
sys.exit(1 if failures else 0)
