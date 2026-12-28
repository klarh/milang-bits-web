# milang-bits-web

Libraries for [milang](https://github.com/klarh/milang) programs on the web
(`milang compile --target web`): what a page needs beyond what the language
gives. milang's core gives a program the page only as messages
(`world.page.send`, `recv`, `serve`) and lets packages bring JavaScript for
the page's side; how a program handles events, renders and keeps its state
is up to libraries like these, and others can sit beside them.

Each library lives in its own directory and is imported as a `.mi`
module. They use [milang-bits](https://github.com/klarh/milang-bits)'s
`html` and `shader` (pinned in `deps.mi`). scene's shaders need milang 0.6.3
or newer (0.6.4 compiles them much faster).

| Library | Description |
|---------|-------------|
| **[events](events/)** | DOM events as messages: `data-on-EVENT="name"` attributes (click, input, change, submit, keys, ...), and `listen` / `unlisten` for others, on CSS selectors, the window or the document. Each arrives as `(kind = "event"; data = (type; name; id; value; key; form))`. |
| **[idiomorph](idiomorph/)** | `morph`: update part of the page by morphing it ([idiomorph](https://github.com/bigskysoftware/idiomorph), vendored, 0BSD), so re-rendering keeps inputs' focus and what is typed in them. |
| **[mailbox](mailbox/)** | One place for everything a page program waits on (with threads): the page's messages, timers (`every`, `after`), tasks' results (`spawn`) and its own (`post`), taken in the order they come with `next`: a loop can wait for a click, a tick and a fetch at once. Example: [a clock](mailbox/examples/clock.mi). |
| **[knot](knot/)** | A page as widgets that finish, after Concur: a widget shows something and finishes with a value when the user acts (`button`, `textInput`, `checkbox`, `text`, `effect`); `andThen` goes on from its value, `orr` shows several and takes the first to finish, `map`, `forever`. No threads needed. Examples: [a counter, a conversation](knot/examples/). |
| **[loom](loom/)** | A page as a model, an `update` and a `view` (the Elm architecture). `run`: effects (`\w -> Maybe msg`) run after each update, without threads; `runTasks`: effects run as tasks, the page going on meanwhile. Examples in [loom/examples](loom/examples/): a counter, a to-do list, loading data. |
| **[canvas](canvas/)** | 2D drawing as display lists: a frame is a list of records (`fill`, `stroke`, `text`, `image` of shapes, with gradients; `translate`, `rotate`, `scale`, `alpha`, `blend`, `clip`, `shadow` around others), sent with `draw` or as a loom effect (`drawing`). `frames` sends a message each animation frame (paced: the next comes after this one is drawn), `pointer` pointer events in the canvas's own units. The canvas scales to the page and to the screen's pixel density. |
| **[keys](keys/)** | The keyboard as messages (`listen`: each key going down or up, repeats left out), and a set of held keys to keep in a model: `update`, `down`, `axis` (-1, 0 or 1 from two sets of keys), `pressed`. |
| **[scene](scene/)** | 3D, drawn with WebGPU where the browser has it and WebGL2 elsewhere, behind one interface: meshes (`box`, `sphere`, `torus`, `grid` (a height field), `meshOf`) are sent once, then each frame is a camera, a light, fog and a list of items (a mesh placed, turned, scaled and colored). An item can be placed by a milang function of its own per vertex (`vertex`: given the vertex and the model, view and projection matrices, it gives the clip position, and values of its own for the shading) and `shaded` by one per pixel, run on the GPU (translated by milang-bits' [shader](https://github.com/klarh/milang-bits/tree/main/shader) package), with `lit` for the usual lighting and `ops` for `+ - * /` of vectors and matrices. On WebGPU, buffers kept on the GPU are computed by milang kernels (`kernel`, `buffer`, `run`, `read`), and an item can be drawn once for each element of one (`instances`). Frames and pointers as for canvas. |

```milang
loom = import "loom/loom.mi"
_events = import "events/events.mi"
{html} = import "deps.mi"
{el; text; on; render} = html

update model msg = msg.data.name ->
  "inc" = loom.pure (model + 1)
  _ = loom.pure model

view model = render (el "button" [on "click" "inc"] [text ("clicked " + toString model)])

main world = loom.run world (init = loom.pure 0; update = update; view = view)
```

```bash
milang compile --target web counter.mi -o counter.html   # then serve the directory over HTTP
```

## Games

Two small games, each a loom program: frames, keys and pointers come in as
messages, and a frame's drawing goes out as an effect.

- **[Lantern](games/lantern/)** (canvas): find the way out of a dark maze
  before the lantern's oil runs dry; oil cans wait in dead ends. Arrow keys
  or WASD, or hold the pointer toward a way.
- **[Ring flyer](games/flyer/)** (scene): glide down an endless valley
  through gold rings; three missed, or the ground, end the flight. Arrow
  keys or WASD, or hold the pointer.

```bash
milang compile --target web games/lantern/lantern.mi -o lantern.html
```

## Demos

- **[Lennard-Jones disks](demos/md/)** (scene, compute): molecular dynamics
  of 1024 disks in a periodic box. Compute kernels take eight steps each
  frame, and the disks are drawn from the same GPU buffer, coloured by
  speed. Up and down arrows (or W and S) heat and cool them. Needs WebGPU.

```bash
milang compile --target web demos/md/md.mi -o md.html
```

## Tests

```bash
python tests/run.py -m path/to/milang
```

builds the examples and test programs for the web, in each threads mode
they support, and drives them in headless Chrome (emcc, node and Chrome
needed; without them the tests are skipped). WebGL2 runs on SwiftShader,
so no GPU is needed; the WebGPU case runs on the machine's GPU (Vulkan),
and is skipped where there is none.

## License

MIT (see LICENSE); idiomorph/vendor is idiomorph's own (0BSD).
