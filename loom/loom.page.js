// loom (milang-bits): "loom.post" (kind; data) comes back to the program as
// a message (kind; data): loom.runTasks's tasks answer the loop this way.
milang.on("loom.post", (d) => milang.post(String(d.kind), d.data));
