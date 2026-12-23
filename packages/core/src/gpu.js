import { TREE_ENTRY_POINTS, TREE_SHADER } from "./shader.min.generated.js";
import { prepareTreeSource, releaseTreePrepared } from "./prepare-tree.js";
import { spansFromRanges } from "./spans.js";
import { TREE_FEATURE_STRIDE, TREE_HIDDEN_SIZE as HIDDEN_SIZE } from "./constants.js";

const MAP_READ = 1;
const COPY_SRC = 4;
const COPY_DST = 8;
const UNIFORM = 64;
const STORAGE = 128;
const TREE_BLOCK_SIZE = 32;
const MAX_BATCH_TOKENS = 16_384;
const NO_PART = 0xffff_ffff;

export const BUFFER_FEATURES = 0;
export const BUFFER_LABELS = 1;
export const BUFFER_READBACK = 2;
export const BUFFER_PARAMS = 3;
export const BUFFER_STREAMS = 4;
export const BUFFER_BLOCKS = 5;
export const BUFFER_LEAF_STATES = 6;
export const BUFFER_TREE_UP = 7;
export const BUFFER_SCRATCH = 8;
export const BUFFER_CONTEXTS = 9;
// Readback chunks after the first use slots 10, 18, ... 58.
const BUFFER_READBACK_STRIDE = 8;
const CHUNK_MIN_BLOCKS = 4096;
const BUFFER_MATRICES = -1;
const BUFFER_VECTORS = -2;
const BUFFER_OBJECT = 0;
const BUFFER_SIZE = 1;
const BUFFER_BINDING_SIZE = 2;
const LAYOUT_STREAM_STORAGE = 0;
const LAYOUT_BLOCK_STORAGE = 1;
const LAYOUT_STREAMS = 2;
const LAYOUT_BLOCKS = 3;
const LAYOUT_COUNT = 4;
const LAYOUT_TREE_NODES = 5;
// Words for each stream and block, as declared in the shader.
const STREAM_STRIDE = 6;
const BLOCK_STRIDE = 7;
// The first six stages, and the two that classify a chunk of blocks.
const CLASSIFY_STAGES = 6;

// This module must not import the weights: the entry point imports them after
// it, which puts the weight string at the end of the bundle. Brotli then codes
// the code and the weights as two runs instead of switching models twice,
// which saves about 180 bytes.
export function createRuntime(
  prepareWeights,
  gpu = globalThis.navigator?.gpu,
  device,
  shader = TREE_SHADER,
  runOverride,
) {
  let initializing;
  let pipelines;
  let matrixBuffer;
  let vectorBuffer;
  let treeBindGroups;
  let treeLayout;
  const buffers = [];
  const scanParams = new Uint32Array(4);
  const queue = [];
  let queuedTokens = 0;
  let scheduled = false;
  let flushing = false;
  let batchFeatures = new Uint32Array();
  let batchStreams = new Uint32Array();
  const run = runOverride ?? runGpu;
  async function initialize() {
    if (pipelines) return;
    if (initializing) return initializing;

    initializing = (async () => {
      if (!device) {
        if (!gpu) throw new Error("WebGPU unavailable");
        const adapter = await gpu.requestAdapter();
        if (!adapter) throw new Error("WebGPU unavailable");
        const requiredLimits = {};
        for (const name of ["maxBufferSize", "maxStorageBufferBindingSize"]) {
          requiredLimits[name] = adapter.limits[name];
        }
        device = await adapter.requestDevice({ requiredLimits });
      }

      const module = device.createShaderModule({ code: shader });
      const create = (entryPoint) => device.createComputePipelineAsync({
        layout: "auto", compute: { module, entryPoint },
      });
      const compiling = Promise.all(Array.from(TREE_ENTRY_POINTS, create));
      // Expanding the weights overlaps the compiler.
      [matrixBuffer, vectorBuffer] = prepareWeights().map((weights) => {
        const buffer = device.createBuffer({ size: weights.byteLength, usage: STORAGE | COPY_DST });
        device.queue.writeBuffer(buffer, 0, weights);
        return buffer;
      });
      pipelines = await compiling;
    })();

    try {
      await initializing;
    } catch (error) {
      initializing = undefined;
      throw error;
    }
  }

  async function runGpu(features, streams, consume) {
    await initialize();
    return runTree(features, streams, consume);
  }

  async function runTree(features, streams, consume) {
    const tokenCount = features.length / TREE_FEATURE_STRIDE;
    const labelBytes = (tokenCount + 3) & ~3;
    const featureBuffer = ensureBuffer(BUFFER_FEATURES, features.byteLength, STORAGE | COPY_DST);
    const labelBuffer = ensureBuffer(BUFFER_LABELS, labelBytes, STORAGE | COPY_SRC | COPY_DST);
    const paramsBuffer = ensureBuffer(BUFFER_PARAMS, 16, UNIFORM | COPY_DST);
    const layout = treeLayout = createTreeLayout(features, streams, treeLayout);
    const metadata = layout[LAYOUT_STREAMS];
    const blocks = layout[LAYOUT_BLOCKS];
    const blockCount = layout[LAYOUT_COUNT];
    const treeNodes = layout[LAYOUT_TREE_NODES];
    const streamBuffer = ensureBuffer(BUFFER_STREAMS, metadata.byteLength, STORAGE | COPY_DST);
    const blockBuffer = ensureBuffer(BUFFER_BLOCKS, blocks.byteLength, STORAGE | COPY_DST);
    ensureBuffer(BUFFER_LEAF_STATES, tokenCount * HIDDEN_SIZE * 2, STORAGE);
    ensureBuffer(BUFFER_TREE_UP, treeNodes * HIDDEN_SIZE * 2, STORAGE);
    ensureBuffer(BUFFER_SCRATCH,
      Math.max(blockCount * HIDDEN_SIZE * 16, treeNodes * HIDDEN_SIZE * 4), STORAGE);
    // A large batch classifies its blocks in up to eight chunks, each with its
    // own readback, so the spans of one chunk are rebuilt while the GPU
    // classifies the next.
    const chunkBlocks = Math.max(CHUNK_MIN_BLOCKS, (blockCount + 7) >> 3);
    // Tree contexts are only kept for the chunk being classified.
    ensureBuffer(BUFFER_CONTEXTS, Math.min(tokenCount, chunkBlocks * TREE_BLOCK_SIZE) * HIDDEN_SIZE * 2, STORAGE);
    const chunks = [];
    try {
      device.queue.writeBuffer(featureBuffer, 0, features);
      device.queue.writeBuffer(streamBuffer, 0, metadata);
      device.queue.writeBuffer(blockBuffer, 0, blocks);
      const groups = treeBindGroups ??= createTreeBindGroups();
      let pass;
      const encode = (index, workgroups) => {
        pass.setPipeline(pipelines[index]);
        pass.setBindGroup(0, groups[index]);
        const x = Math.min(65_535, workgroups);
        pass.dispatchWorkgroups(x, Math.ceil(workgroups / x));
      };
      for (let first = 0; first < blockCount; first += chunkBlocks) {
        const end = Math.min(blockCount, first + chunkBlocks);
        // The chunk covers parts [from, to) and reads back the label words they touch.
        const from = blocks[first * BLOCK_STRIDE];
        const to = end < blockCount ? blocks[end * BLOCK_STRIDE] : tokenCount;
        const word = from & ~3;
        const bytes = ((to + 3) & ~3) - word;
        const readBuffer = ensureBuffer(BUFFER_READBACK + chunks.length * BUFFER_READBACK_STRIDE, bytes,
          MAP_READ | COPY_DST);
        // The first submission also runs every earlier pass, which needs the
        // whole block count; later chunks stop at their own end.
        scanParams.set([streams.length / 2, first, first ? end : blockCount, from]);
        device.queue.writeBuffer(paramsBuffer, 0, scanParams);
        const encoder = device.createCommandEncoder();
        // The previous chunk has already copied out its share of a boundary word.
        encoder.clearBuffer(labelBuffer, word, bytes);
        pass = encoder.beginComputePass();
        if (!first) {
          stageWorkgroups(blockCount, streams.length / 2).forEach((count, index) => encode(index, count));
        }
        encode(CLASSIFY_STAGES, end - first);
        encode(CLASSIFY_STAGES + 1, end - first);
        pass.end();
        encoder.copyBufferToBuffer(labelBuffer, word, readBuffer, 0, bytes);
        device.queue.submit([encoder.finish()]);
        chunks.push([readBuffer, bytes, word, from, to]);
      }
      // Readback buffers are never bound, so allocating one did not stale the groups.
      treeBindGroups = groups;
      let result;
      for (const [readBuffer, bytes, word, from, to] of chunks) {
        await readBuffer.mapAsync(1);
        result = consume(new Uint32Array(readBuffer.getMappedRange(), 0, bytes / 4), -word, from, to);
        readBuffer.unmap();
      }
      return result;
    } finally {
      for (const [readBuffer] of chunks) if (readBuffer.mapState === "mapped") readBuffer.unmap();
    }
  }

  function ensureBuffer(slot, minimumSize, usage) {
    const current = buffers[slot];
    if (current?.[BUFFER_SIZE] >= minimumSize) {
      if (minimumSize > current[BUFFER_BINDING_SIZE]) {
        current[BUFFER_BINDING_SIZE] = minimumSize;
        treeBindGroups = undefined;
      }
      return current[BUFFER_OBJECT];
    }
    current?.[BUFFER_OBJECT].destroy();
    const maximum = device.limits.maxBufferSize;
    if (minimumSize > maximum) {
      throw new RangeError(`WebGPU buffer limit: ${minimumSize} > ${maximum}`);
    }
    const size = growCapacity(minimumSize, maximum);
    const buffer = device.createBuffer({ size, usage });
    buffers[slot] = [buffer, size, minimumSize];
    treeBindGroups = undefined;
    return buffer;
  }

  function createTreeBindGroups() {
    const resource = (slot) => slot < 0
      ? { buffer: slot === BUFFER_MATRICES ? matrixBuffer : vectorBuffer }
      : { buffer: buffers[slot][BUFFER_OBJECT], size: buffers[slot][BUFFER_BINDING_SIZE] };
    const bind = (pipeline, entries) => device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: entries.map((binding) => ({ binding, resource: resource(slots[binding]) })),
    });
    // Slots in the order of the shader's binding numbers.
    const slots = [
      BUFFER_FEATURES, BUFFER_LABELS, BUFFER_PARAMS, BUFFER_STREAMS, BUFFER_BLOCKS, BUFFER_MATRICES,
      BUFFER_VECTORS, BUFFER_LEAF_STATES, BUFFER_TREE_UP, BUFFER_SCRATCH, BUFFER_CONTEXTS,
    ];
    const entries = [
      [0, 2, 3, 4, 5, 6, 7],
      [2, 4, 5, 6, 7, 9],
      [2, 3, 9],
      [2, 4, 5, 6, 7, 9],
      [2, 3, 4, 6, 7, 8],
      [2, 3, 6, 8, 9],
      [2, 3, 4, 6, 7, 9, 10],
      [1, 2, 4, 5, 6, 7, 10],
    ];
    return entries.map((entry, index) => bind(pipelines[index], entry));
  }

  function parse(source) {
    const prepared = prepareTreeSource(source);
    const [, ranges, , tokenCount] = prepared;
    if (tokenCount === 0) {
      const spans = spansFromRanges(ranges, new Uint32Array());
      releaseTreePrepared(prepared);
      return spans;
    }

    const promise = new Promise((resolve, reject) => queue.push([prepared, resolve, reject]));
    queuedTokens += tokenCount;
    if (queuedTokens >= MAX_BATCH_TOKENS) void flush();
    else schedule();
    return promise;
  }

  function schedule() {
    if (scheduled || flushing) return;
    scheduled = true;
    queueMicrotask(() => void flush());
  }

  async function flush() {
    if (flushing || queue.length === 0) return;
    flushing = true;
    scheduled = false;
    const requests = queue.splice(0);
    queuedTokens = 0;
    const tokenCount = requests.reduce((total, request) => total + request[0][3], 0);
    let features = requests[0][0][0];
    let streams = requests[0][0][2];
    if (requests.length > 1) {
      const featureLength = tokenCount * TREE_FEATURE_STRIDE;
      const streamLength = requests.reduce((total, request) => total + request[0][2].length, 0);
      batchFeatures = growArray(batchFeatures, featureLength);
      batchStreams = growArray(batchStreams, streamLength);
      features = batchFeatures.subarray(0, featureLength);
      streams = batchStreams.subarray(0, streamLength);
      let featureOffset = 0;
      let tokenOffset = 0;
      let streamOffset = 0;
      for (const request of requests) {
        const [data, , requestStreams, requestTokens] = request[0];
        features.set(data, featureOffset);
        for (let stream = 0; stream < requestStreams.length; stream += 2) {
          streams[streamOffset++] = tokenOffset + requestStreams[stream];
          streams[streamOffset++] = requestStreams[stream + 1];
        }
        featureOffset += data.length;
        tokenOffset += requestTokens;
      }
    }

    try {
      // Labels for parts [from, to) of the batch arrive in one or more calls;
      // label 0 of each call belongs to part -labelOffset.
      await run(features, streams, (labels, labelOffset = 0, from = 0, to = tokenCount) => {
        let start = 0;
        for (const request of requests) {
          const [prepared, resolve] = request;
          const [, ranges, , requestTokens] = prepared;
          if (start < to && start + requestTokens > from) {
            request[3] = spansFromRanges(ranges, labels, labelOffset + start,
              Math.max(0, from - start), Math.min(requestTokens, to - start), request[3]);
            if (start + requestTokens <= to) resolve(request[3]);
          }
          start += requestTokens;
        }
      });
    } catch (error) {
      for (const request of requests) request[2](error);
    } finally {
      for (const request of requests) releaseTreePrepared(request[0]);
      flushing = false;
      if (queue.length > 0) schedule();
    }
  }

  return {
    h: parse, i: initialize, r: run, e: ensureBuffer,
    g: createTreeBindGroups, b: buffers, p: scanParams,
    get d() { return device; },
    get c() { return pipelines; },
    get q() { return treeBindGroups; },
    set q(value) { treeBindGroups = value; },
    get l() { return treeLayout; },
    set l(value) { treeLayout = value; },
  };
}

/** Workgroups for each stage before the classifier's. */
export function stageWorkgroups(blockCount, streamCount) {
  return [blockCount, blockCount, streamCount * 2, blockCount, blockCount, streamCount];
}

export function createTreeLayout(features, streams, reuse) {
  const streamCount = streams.length / 2;
  let blockCount = 0;
  let treeNodes = 0;
  for (let stream = 0; stream < streamCount; stream++) {
    const blocks = (streams[stream * 2 + 1] + TREE_BLOCK_SIZE - 1) >> 5;
    const power = nextPowerOfTwo(blocks);
    blockCount += blocks;
    treeNodes += power * 2 - 1;
  }
  const streamStorage = growArray(reuse?.[LAYOUT_STREAM_STORAGE], streamCount * STREAM_STRIDE);
  const blockStorage = growArray(reuse?.[LAYOUT_BLOCK_STORAGE], blockCount * BLOCK_STRIDE);
  const metadata = streamStorage.subarray(0, streamCount * STREAM_STRIDE);
  const blocks = blockStorage.subarray(0, blockCount * BLOCK_STRIDE);
  let block = 0;
  let treeOffset = 0;
  for (let stream = 0; stream < streamCount; stream++) {
    const start = streams[stream * 2];
    const tokens = streams[stream * 2 + 1];
    const count = (tokens + TREE_BLOCK_SIZE - 1) >> 5;
    const power = nextPowerOfTwo(count);
    metadata.set([start, tokens, block, count, treeOffset, power], stream * STREAM_STRIDE);
    let nearest = NO_PART;
    for (let index = 0; index < count; index++) {
      const from = start + index * TREE_BLOCK_SIZE;
      const parts = Math.min(TREE_BLOCK_SIZE, start + tokens - from);
      // One bit for each part that is a word or a symbol, whose kinds are 0 and 3.
      let styled = 0;
      for (let part = 0; part < parts; part++) {
        const kind = features[(from + part) * TREE_FEATURE_STRIDE];
        styled |= (~(kind ^ kind >> 1) & 1) << part;
      }
      const base = (block + index) * BLOCK_STRIDE;
      blocks[base] = from;
      blocks[base + 1] = parts;
      blocks[base + 2] = stream;
      blocks[base + 3] = index;
      blocks[base + 4] = styled;
      blocks[base + 5] = nearest;
      if (styled) nearest = from + 31 - Math.clz32(styled);
    }
    nearest = NO_PART;
    for (let index = count - 1; index >= 0; index--) {
      const base = (block + index) * BLOCK_STRIDE;
      const styled = blocks[base + 4];
      blocks[base + 6] = nearest;
      if (styled) nearest = blocks[base] + 31 - Math.clz32(styled & -styled);
    }
    block += count;
    treeOffset += power * 2 - 1;
  }
  // Compact internal tuple: backing stores, active metadata and counts.
  return [streamStorage, blockStorage, metadata, blocks, blockCount, treeNodes];
}

function growArray(current, minimum) {
  if (current?.length >= minimum) return current;
  let capacity = 16;
  while (capacity < minimum) capacity *= 2;
  return new Uint32Array(capacity);
}

function nextPowerOfTwo(value) {
  return 2 ** (32 - Math.clz32(value - 1));
}

// Round up to a sixteenth of the next power of two (at least 256 bytes): at
// most ~6% slack on large inputs instead of up to 2x, while steadily growing
// inputs still reallocate only after meaningful growth.
function growCapacity(minimum, maximum) {
  const step = Math.max(256, 2 ** (32 - Math.clz32(minimum - 1)) / 16);
  const size = Math.max(256, Math.ceil(minimum / step) * step);
  return size <= maximum ? size : Math.ceil(minimum / 4) * 4;
}
