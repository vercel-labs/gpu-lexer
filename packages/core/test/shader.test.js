import assert from "node:assert/strict";
import test from "node:test";
import { initialize, validate } from "wgslender";

import { promotedModel } from "../src/model.generated.js";
import { TREE_ENTRY_POINTS, TREE_SHADER } from "../src/shader.min.generated.js";
import { createTreeShader } from "../src/tree-shader.js";

const entries = [
  "local_states", "scan_blocks", "scan_prefixes", "mix_states",
  "tree_up", "tree_global", "tree_down", "classify",
];

test("the active tree architecture and generated shader compile", async () => {
  await initialize();
  const source = createTreeShader(promotedModel);
  for (const entry of entries) assert.match(source, new RegExp(`fn ${entry}\\(`));
  assert.equal(validate(source).valid, true);
  assert.equal(TREE_ENTRY_POINTS.length, entries.length);
  for (const entry of TREE_ENTRY_POINTS) assert.match(TREE_SHADER, new RegExp(`fn ${entry}\\(`));
  assert.equal(validate(TREE_SHADER).valid, true);
  // One shader serves every device, so labels do not depend on optional features.
  assert.doesNotMatch(TREE_SHADER, /enable |f16>|:f16/);
});

test("obsolete tree formats are rejected", () => {
  assert.throws(() => createTreeShader({ ...promotedModel, formatVersion: 8 }), /incompatible/);
});
