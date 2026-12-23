import assert from "node:assert/strict";
import test from "node:test";
import { initialize, validate } from "wgslender";
import { BUFFER_CONTEXTS, BUFFER_LEAF_STATES, BUFFER_SCRATCH } from "../src/gpu.js";
import { createInspectableRuntime as createRuntime } from "../src/inspect.js";
import { runtimeTensorLayout } from "../src/model-layout.js";
import { createTreeShader } from "../src/tree-shader.js";
import { promotedModel } from "../src/model.generated.js";
import { treeInputSize } from "../src/tree-features.js";

const entries = ["local_states", "scan_blocks", "scan_prefixes", "mix_states",
  "tree_up", "tree_global", "tree_down", "classify"];

function fixture(hiddenSize = 32, bits = 6, hybrid = true, featureVersion = 2) {
  const h = hiddenSize;
  const hashBuckets = featureVersion >= 3 ? 256 : 128;
  const scaleBuckets = featureVersion >= 3 ? 12 : 8;
  const inputSize = treeInputSize(hashBuckets, featureVersion);
  const lengths = {
    featureEmbedding: inputSize * h, neighborScale: 3 * h, leafBias: h,
    ...(hybrid ? {
      localOffsetScale: 5 * h, localNonspaceScale: 2 * h,
      stateInput: h * h, stateInputBias: h, stateGate: h * h, stateGateBias: h,
      stateMix: h * 2 * h, stateMixBias: h,
    } : {}),
    ...Object.fromEntries(["mergeOwnLeft", "mergeOwnRight", "mergeCrossLeft", "mergeCrossRight", "mergeBias",
      "downOwnParent", "downOwnSelf", "downOwnSibling", "downCrossParent", "downCrossSelf",
      "downCrossSibling", "downSkip", "downLeftBias", "downRightBias"].map((name) => [name, scaleBuckets * h])),
    classifierInput: 16 * (h * 2 + 4), classifierBias: 16, output: 9 * 16, outputBias: 9,
    auxiliaryOutput: 4 * h * 2, auxiliaryBias: 4,
  };
  let parameterCount = 0;
  const tensors = Object.entries(lengths).map(([name, length]) => {
    const tensor = { name, length, offset: parameterCount, scale: 0.01 };
    parameterCount += length;
    return tensor;
  });
  return {
    model: "hierarchical-tree", formatVersion: hybrid ? 9 : 8, featureVersion,
    inputSize, hiddenSize, outputSize: 9,
    config: { treeContext: hybrid ? "hybrid" : "tree" },
    architecture: {
      direction: "bidirectional", tree: "scale-aware-butterfly-binary", blockParts: 32, scaleBuckets,
      classifierDimensions: 16, auxiliaryStates: ["a", "b", "c", "d"], classifierAuxiliaryStates: true,
      lexemeHashBuckets: hashBuckets,
      ...(featureVersion >= 3 ? { secondaryLexemeHashBuckets: 128, neighborSymbolHashBuckets: 32 } : {}),
      ...(hybrid ? { context: "local-affine-tree", localRadius: 2 } : {}),
    },
    quantization: { type: `symmetric-int${bits}-per-tensor`, bits, parameterCount, tensors },
    weightEncoding: "signed-symbol-v1", weights: "A".repeat(parameterCount),
  };
}

test("feature-v3 collision features and 12 scales produce valid WGSL", async () => {
  await initialize();
  const shader = createTreeShader(fixture(32, 6, true, 3));
  const result = validate(shader);
  assert.equal(result.valid, true, result.diagnostics.map(({ message }) => message).join("; "));
  assert.match(shader, /context >> 15u/);
  assert.match(shader, /context >> 22u/);
  assert.match(shader, /context >> 27u/);
});

test("format9 hybrid WGSL validates within WebGPU's guaranteed limits", async () => {
  await initialize();
  const model = fixture();
  const shader = createTreeShader(model);
  for (const entry of entries) assert.match(shader, new RegExp(`fn ${entry}\\(`));
  const result = validate(shader);
  assert.equal(result.valid, true, result.diagnostics.map(({ message }) => message).join("; "));
  assert.match(shader, /@workgroup_size\(256\)\s+fn tree_global/);
  assert.equal(runtimeTensorLayout(model).some(({ name }) => name === "neighborScale"), false);
  // Every pass must fit 16 KiB of workgroup memory and 256 threads, for the promoted model too.
  for (const source of [shader, createTreeShader(promotedModel)]) {
    const bytes = Object.fromEntries([...source.matchAll(/var<workgroup> (\w+): array<(vec4<f32>|vec2<u32>|u32), (\d+)>/g)]
      .map(([, name, type, length]) => [name, length * { "vec4<f32>": 16, "vec2<u32>": 8, u32: 4 }[type]]));
    assert.equal(Object.keys(bytes).length, source.match(/var<workgroup>/g).length);
    const passes = {
      local_states: ["raw_states"],
      scan_blocks: ["states", "gates", "targets"],
      scan_prefixes: ["scan_keep", "scan_sum"],
      mix_states: ["states", "gates", "targets", "local_tree"],
      tree_up: ["local_tree"],
      tree_down: ["local_tree", "next_level"],
      classify: ["classifier_parts", "classifier_inputs", "classifier_units", "classifier_scores"],
    };
    for (const [entry, names] of Object.entries(passes)) {
      const total = names.reduce((sum, name) => sum + bytes[name], 0);
      assert.ok(total <= 16_384, `${entry} uses ${total} bytes of workgroup memory`);
    }
    for (const [, threads] of source.matchAll(/@workgroup_size\((\d+)\)/g)) assert.ok(threads <= 256);
  }
});

test("format9 is opt-in and rejects mismatched metadata or hybrid tensors", () => {
  const mutations = [
    (m) => { m.architecture.context = "tree"; },
    (m) => { m.architecture.localRadius = 1; },
    (m) => { m.formatVersion = 8; },
    (m) => { m.quantization.tensors = m.quantization.tensors.filter(({ name }) => name !== "stateGate"); },
    (m) => { m.quantization.tensors.find(({ name }) => name === "stateMix").length--; },
    (m) => { m.hiddenSize = 64; },
  ];
  for (const mutate of mutations) {
    const model = fixture();
    mutate(model);
    assert.throws(() => createTreeShader(model), /incompatible|invalid hybrid/);
  }
});

test("classifier heads need unit counts that fill whole vec4 loads", () => {
  const classifier = fixture();
  classifier.architecture.classifierDimensions = 18;
  for (const [name, length] of [["classifierInput", 18 * 68], ["classifierBias", 18], ["output", 9 * 18]]) {
    classifier.quantization.tensors.find((tensor) => tensor.name === name).length = length;
  }
  assert.throws(() => createTreeShader(classifier), /multiple of four/);
  const auxiliary = fixture();
  auxiliary.architecture.auxiliaryStates = ["a", "b", "c"];
  for (const [name, length] of [["classifierInput", 16 * 67], ["auxiliaryOutput", 3 * 64], ["auxiliaryBias", 3]]) {
    auxiliary.quantization.tensors.find((tensor) => tensor.name === name).length = length;
  }
  assert.throws(() => createTreeShader(auxiliary), /multiple of four/);
});

test("runtime hybrid metadata does not require training-only config", () => {
  const model = fixture();
  delete model.config;
  assert.doesNotThrow(() => createTreeShader(model));
});

function fakeDevice() {
  const dispatches = [];
  const bindGroups = [];
  let computePasses = 0;
  let code;
  return {
    limits: { maxBufferSize: Infinity },
    dispatches, bindGroups, get code() { return code; }, get computePasses() { return computePasses; },
    features: new Set(),
    queue: { writeBuffer() {}, submit() {} },
    createShaderModule(descriptor) { code = descriptor.code; return {}; },
    createComputePipelineAsync({ compute: { entryPoint } }) {
      return { entryPoint, getBindGroupLayout() { return entryPoint; } };
    },
    createBuffer({ size }) {
      return { size, mapState: "unmapped", destroy() {},
        async mapAsync() { this.mapState = "mapped"; },
        getMappedRange() { return new ArrayBuffer(size); },
        unmap() { this.mapState = "unmapped"; } };
    },
    createBindGroup(descriptor) { bindGroups.push(descriptor); return descriptor; },
    createCommandEncoder() {
      return {
        beginComputePass() {
          computePasses += 1;
          let entry;
          return { setPipeline(p) { entry = p.entryPoint; }, setBindGroup() {},
            dispatchWorkgroups(x, y) { dispatches.push([entry, x, y]); }, end() {} };
        },
        clearBuffer() {}, copyBufferToBuffer() {}, finish() { return {}; },
      };
    },
  };
}

test("tree runtime wires the active hybrid passes and reuses buffers", async () => {
  const device = fakeDevice();
  const runner = createRuntime({ device });
  const streams = Uint32Array.of(0, 65, 65, 1);
  await runner.run(new Uint32Array(66 * 2), streams, (labels) => assert.equal(labels.length, 17));
  assert.deepEqual(device.dispatches, [
    ["a", 4, 1], ["b", 4, 1], ["c", 4, 1], ["d", 4, 1],
    ["e", 4, 1], ["f", 2, 1], ["g", 4, 1], ["h", 4, 1],
  ]);
  assert.equal(device.computePasses, 1);
  const mix = device.bindGroups.find(({ layout }) => layout === "d");
  assert.deepEqual(mix.entries.map(({ binding }) => binding), [2, 4, 5, 6, 7, 9]);
  for (const group of device.bindGroups) {
    // The WebGPU baseline allows at most 8 storage buffers per stage.
    assert.ok(group.entries.filter(({ binding }) => binding !== 2).length <= 8);
  }
  assert.equal(runner.treeBindGroups[3], mix);
  assert.equal(runner.buffers[BUFFER_SCRATCH][2], 4 * 32 * 16);
  assert.equal(runner.buffers[10], undefined);
  assert.equal(runner.buffers[BUFFER_LEAF_STATES][2], 66 * 32 * 2);
  assert.equal(runner.buffers[BUFFER_CONTEXTS][2], 66 * 32 * 2);
  assert.match(device.code, /fn f\(/);
  const before = device.bindGroups.length;
  await runner.run(new Uint32Array(66 * 2), streams, () => {});
  assert.equal(device.bindGroups.length, before);
  await runner.run(new Uint32Array(200 * 2), Uint32Array.of(0, 200), () => {});
  assert.ok(device.bindGroups.length > before);
});

test("large batches classify in chunks, each with its own readback", async () => {
  const device = fakeDevice();
  const runner = createRuntime({ device });
  const parts = 4096 * 32 * 12 + 7;
  const seen = [];
  await runner.run(new Uint32Array(parts * 2), Uint32Array.of(0, parts),
    (labels, labelOffset, from, to) => seen.push([labels.length, labelOffset, from, to]));
  const blocks = 4096 * 12 + 1;
  const chunk = Math.ceil(blocks / 8);
  // Eight chunks, each a descent and a classification, the first in the same pass as the earlier stages.
  assert.equal(device.computePasses, 8);
  for (const stage of ["g", "h"]) {
    assert.deepEqual(device.dispatches.filter(([entry]) => entry === stage).map(([, x, y]) => x * y),
      [...new Array(7).fill(chunk), blocks - 7 * chunk]);
  }
  assert.deepEqual(device.dispatches.filter(([entry]) => entry < "g").map(([entry]) => entry),
    ["a", "b", "c", "d", "e", "f"]);
  // Only one chunk's tree contexts are kept at a time.
  assert.equal(runner.buffers[BUFFER_CONTEXTS][2], chunk * 32 * 32 * 2);
  // Chunks cover every part once, in order, and each call's labels start at its own first word.
  assert.deepEqual(seen.map(([, , from, to]) => [from, to]),
    Array.from({ length: 8 }, (_, index) => [index * chunk * 32, index < 7 ? (index + 1) * chunk * 32 : parts]));
  for (const [length, labelOffset, from, to] of seen) {
    assert.equal(labelOffset, -(from & ~3));
    assert.equal(length, (((to + 3) & ~3) - (from & ~3)) / 4);
  }
  assert.deepEqual([2, 10, 18, 26, 34, 42, 50, 58, 66].map((slot) => runner.buffers[slot] !== undefined),
    [true, true, true, true, true, true, true, true, false]);
  // A batch of 4096 blocks or fewer still uses one chunk.
  const small = fakeDevice();
  await createRuntime({ device: small })
    .run(new Uint32Array(4096 * 32 * 2), Uint32Array.of(0, 4096 * 32), () => {});
  assert.equal(small.computePasses, 1);
  // Readback buffers are not bound, so allocating them keeps the bind groups.
  const before = device.bindGroups.length;
  await runner.run(new Uint32Array(parts * 2), Uint32Array.of(0, parts), () => {});
  assert.equal(device.bindGroups.length, before);
});
