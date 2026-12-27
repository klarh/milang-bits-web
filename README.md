# milang-bits-web

Libraries for [milang](https://github.com/klarh/milang) programs on the web
(`milang compile --target web`): what a page needs beyond what the language
gives. milang's core gives a program the page only as messages
(`world.page.send`, `recv`, `serve`) and lets packages bring JavaScript for
the page's side; how a program handles events, renders and keeps its state
is up to libraries like these, and others can sit beside them.

Each library lives in its own directory and is imported as a `.mi`
module. They use [milang-bits](https://github.com/klarh/milang-bits)'s
`html` (pinned in `deps.mi`).

| Library | Description |
|---------|-------------|
| **[events](events/)** | DOM events as messages: `data-on-EVENT="name"` attributes (click, input, change, submit, keys, ...), and `listen` / `unlisten` for others, on CSS selectors, the window or the document. Each arrives as `(kind = "event"; data = (type; name; id; value; key; form))`. |
| **[idiomorph](idiomorph/)** | `morph`: update part of the page by morphing it ([idiomorph](https://github.com/bigskysoftware/idiomorph), vendored, 0BSD), so re-rendering keeps inputs' focus and what is typed in them. |
| **[mailbox](mailbox/)** | One place for everything a page program waits on (with threads): the page's messages, timers (`every`, `after`), tasks' results (`spawn`) and its own (`post`), taken in the order they come with `next`: a loop can wait for a click, a tick and a fetch at once. Example: [a clock](mailbox/examples/clock.mi). |
| **[knot](knot/)** | A page as widgets that finish, after Concur: a widget shows something and finishes with a value when the user acts (`button`, `textInput`, `checkbox`, `text`, `effect`); `andThen` goes on from its value, `orr` shows several and takes the first to finish, `map`, `forever`. No threads needed. Examples: [a counter, a conversation](knot/examples/). |
| **[loom](loom/)** | A page as a model, an `update` and a `view` (the Elm architecture). `run`: effects (`\w -> Maybe msg`) run after each update, without threads; `runTasks`: effects run as tasks, the page going on meanwhile. Examples in [loom/examples](loom/examples/): a counter, a to-do list, loading data. |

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

## Tests

```bash
python tests/run.py -m path/to/milang
```

builds the examples and test programs for the web, in each threads mode
they support, and drives them in headless Chrome (emcc, node and Chrome
needed; without them the tests are skipped).

## License

MIT (see LICENSE); idiomorph/vendor is idiomorph's own (0BSD).
