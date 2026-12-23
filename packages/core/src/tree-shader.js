import { TREE_HIDDEN_SIZE } from "./constants.js";
import { runtimeTensorLayout, validTreeContext } from "./model-layout.js";
import {
  TREE_SECONDARY_HASH_BUCKETS, TREE_SYMBOL_PAIR_BUCKETS,
  isTreeFeatureVersion, runtimeTreeFeatureLayout, treeInputSize, treeScaleBuckets,
} from "./tree-features.js";

const BLOCK = 32;
const HIDDEN = TREE_HIDDEN_SIZE;
// States are vectors of four channels, QUADS of them for each part or tree node.
const QUADS = HIDDEN / 4;
// One thread for each vector of 16 parts, in passes that work on one block.
const LANES = QUADS * 16;
// The classifier takes 16 styled parts at a time, and a thread computes four units for four of them.
const CLASSIFIER_PARTS = 16;
const CLASSIFIER_SHARED_PARTS = 4;

export function createTreeShader(model) {
  const hidden = model.hiddenSize;
  const classifier = model.architecture.classifierDimensions;
  const auxiliary = model.architecture.auxiliaryStates.length;
  const outputs = model.outputSize;
  const hashBuckets = model.architecture.lexemeHashBuckets ?? 128;
  const featureVersion = model.featureVersion;
  const scaleBuckets = model.architecture.scaleBuckets;
  const feature = runtimeTreeFeatureLayout(hashBuckets, featureVersion);
  if (!validTreeContext(model) || model.model !== "hierarchical-tree" ||
      !isTreeFeatureVersion(featureVersion) || model.inputSize !== treeInputSize(hashBuckets, featureVersion) ||
      hidden !== HIDDEN || classifier < 1 || classifier > 256 ||
      model.architecture.tree !== "scale-aware-butterfly-binary" ||
      model.architecture.blockParts !== BLOCK || scaleBuckets !== treeScaleBuckets(featureVersion) ||
      (featureVersion >= 3 &&
        (model.architecture.secondaryLexemeHashBuckets !== TREE_SECONDARY_HASH_BUCKETS ||
         model.architecture.neighborSymbolHashBuckets !== TREE_SYMBOL_PAIR_BUCKETS))) {
    throw new Error("promoted hierarchical-tree model is incompatible with this runtime");
  }
  // Matrices are addressed by 4 by 4 tile, and vectors by vec4.
  const constants = runtimeTensorLayout(model).map(({ name, offset, scale, matrix }) => {
    const constant = name.replace(/[A-Z]/g, "_$&").toUpperCase();
    return matrix
      ? `const ${constant} = ${offset / 16}u;\nconst ${constant}_SCALE = f32(${Math.fround(scale)});`
      : `const ${constant} = ${offset / 4}u;`;
  }).join("\n");
  const inputQuads = QUADS * 2 + auxiliary / 4;
  const unitQuads = classifier / 4;
  const scoreQuads = Math.ceil(outputs / 4);
  const classifierLanes = Math.max(64, classifier);
  const hashFeatures = `
  if ((packed & 3u) == 0u) {
    sum += embedding(${feature.primaryHash}u + ((packed >> 19u) & ${Math.min(255, hashBuckets - 1)}u), q);${featureVersion >= 3 ? `
    sum += embedding(${feature.secondaryHash}u + ((context >> 15u) & 127u), q);` : ""}
  }`;
  const symbolPairFeatures = `
  let previous_symbol_pair = (context >> 22u) & 31u;
  let next_symbol_pair = context >> 27u;
  if (previous_symbol_pair != 0u) { sum += embedding(${feature.previousSymbolPair - 1}u + previous_symbol_pair, q); }
  if (next_symbol_pair != 0u) { sum += embedding(${feature.nextSymbolPair - 1}u + next_symbol_pair, q); }`;

  return /* wgsl */ `
// Blocks before first_block are classified already; first_part is that block's first part.
struct Params { stream_count: u32, first_block: u32, end_block: u32, first_part: u32, }
struct TreeStream { part_start: u32, part_count: u32, block_start: u32, block_count: u32, tree_offset: u32, tree_power: u32, }
// styled_parts has a bit for each part that is not whitespace. nearest_before and nearest_after are the
// nearest such parts outside the block, or NONE.
struct TreeBlock {
  part_start: u32, part_count: u32, block_stream: u32, local_index: u32,
  styled_parts: u32, nearest_before: u32, nearest_after: u32,
}
@group(0) @binding(0) var<storage, read> features: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> labels: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read> streams: array<TreeStream>;
@group(0) @binding(4) var<storage, read> blocks: array<TreeBlock>;
// Integer weights, which 16 bits hold exactly, in 4 by 4 tiles. Products are scaled after they are summed.
@group(0) @binding(5) var<storage, read> matrices: array<array<vec2<u32>, 4>>;
@group(0) @binding(6) var<storage, read> vectors: array<vec4<f32>>;
// Each part's local state before its tanh, then the leaf that replaces it.
@group(0) @binding(7) var<storage, read_write> leaf_states: array<vec2<u32>>;
@group(0) @binding(8) var<storage, read_write> tree_up_states: array<vec2<u32>>;
// First each block's affine step and incoming states, then the global tree on its way down.
@group(0) @binding(9) var<storage, read_write> scratch: array<vec4<f32>>;
// The tree context of each part from first_part on.
@group(0) @binding(10) var<storage, read_write> contexts: array<vec2<u32>>;

${constants}
const NONE = 0xffffffffu;

var<workgroup> raw_states: array<vec2<u32>, ${(BLOCK + 6) * QUADS}>;
var<workgroup> states: array<vec4<f32>, ${BLOCK * QUADS}>;
var<workgroup> gates: array<vec2<u32>, ${BLOCK * QUADS}>;
var<workgroup> targets: array<vec2<u32>, ${BLOCK * QUADS}>;
var<workgroup> local_tree: array<vec2<u32>, ${BLOCK * 2 * QUADS}>;
var<workgroup> next_level: array<vec2<u32>, ${BLOCK * QUADS}>;
var<workgroup> scan_keep: array<vec4<f32>, ${BLOCK * QUADS}>;
var<workgroup> scan_sum: array<vec4<f32>, ${BLOCK * QUADS}>;
var<workgroup> classifier_parts: array<u32, ${CLASSIFIER_PARTS}>;
var<workgroup> classifier_inputs: array<vec2<u32>, ${CLASSIFIER_PARTS * inputQuads}>;
var<workgroup> classifier_units: array<vec2<u32>, ${CLASSIFIER_PARTS * unitQuads}>;
var<workgroup> classifier_scores: array<vec4<f32>, ${CLASSIFIER_PARTS * scoreQuads}>;

fn flat_group(id: vec3<u32>) -> u32 { return id.x + id.y * 65535u; }
fn sigmoid(value: vec4<f32>) -> vec4<f32> { return 1.0 / (1.0 + exp(-value)); }
// Four channels in 16 bits each, without the optional shader-f16 feature.
fn load(value: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(value.x), unpack2x16float(value.y)); }
fn store(value: vec4<f32>) -> vec2<u32> { return vec2<u32>(pack2x16float(value.xy), pack2x16float(value.zw)); }
fn tile(index: u32) -> mat4x4<f32> {
  let value = matrices[index];
  return mat4x4<f32>(load(value[0]), load(value[1]), load(value[2]), load(value[3]));
}
fn embedding(row: u32, q: u32) -> vec4<f32> { return load(matrices[FEATURE_EMBEDDING + row * ${QUADS / 4}u + q / 4u][q & 3u]); }

// The sum of a part's feature embeddings, a whole number.
fn raw_state(part: u32, q: u32) -> vec4<f32> {
  let packed = features[part].x;
  let context = features[part].y;
  var sum = embedding(packed & 3u, q) + embedding(4u + ((packed >> 2u) & 7u), q) +
    embedding(12u + ((packed >> 5u) & 127u), q) + embedding(140u + ((packed >> 12u) & 127u), q);${hashBuckets ? hashFeatures : ""}
  for (var flags = context & 127u; flags != 0u; flags &= flags - 1u) {
    sum += embedding(${feature.flags}u + firstTrailingBit(flags), q);
  }
  let previous_pair = (context >> 7u) & 15u;
  let next_pair = (context >> 11u) & 15u;
  if (previous_pair != 0u) { sum += embedding(${feature.previousPair - 1}u + previous_pair, q); }
  if (next_pair != 0u) { sum += embedding(${feature.nextPair - 1}u + next_pair, q); }${featureVersion >= 3 ? symbolPairFeatures : ""}
  return sum;
}

// raw_states holds the block's own parts, then the two parts before the block, the two after it, and
// its nearest styled parts outside it.
fn raw_part(slot: u32, block: TreeBlock) -> u32 {
  let stream = streams[block.block_stream];
  if (slot < ${BLOCK}u) { return select(NONE, block.part_start + slot, slot < block.part_count); }
  if (slot < ${BLOCK + 2}u) {
    return select(NONE, block.part_start + slot - ${BLOCK + 2}u, block.part_start + slot >= stream.part_start + ${BLOCK + 2}u);
  }
  if (slot < ${BLOCK + 4}u) {
    let part = block.part_start + block.part_count + slot - ${BLOCK + 2}u;
    return select(NONE, part, part < stream.part_start + stream.part_count);
  }
  return select(block.nearest_after, block.nearest_before, slot == ${BLOCK + 4}u);
}

// Each part's local state: a five-part window and the nearest styled part on either side.
@compute @workgroup_size(${LANES})
fn local_states(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let index = flat_group(group);
  if (index >= params.end_block) { return; }
  let block = blocks[index];
  for (var at = lane; at < ${(BLOCK + 6) * QUADS}u; at += ${LANES}u) {
    let part = raw_part(at / ${QUADS}u, block);
    // Slots without a part stay zero, as workgroup memory starts out.
    if (part != NONE) { raw_states[at] = store(raw_state(part, at % ${QUADS}u)); }
  }
  workgroupBarrier();
  for (var at = lane; at < block.part_count * ${QUADS}u; at += ${LANES}u) {
    let part = at / ${QUADS}u;
    let q = at % ${QUADS}u;
    var sum = vec4<f32>();
    for (var d = 0u; d < 5u; d++) {
      var slot = part + d - 2u;
      if (part + d < 2u) { slot = ${BLOCK}u + part + d; }
      else if (slot >= block.part_count) { slot += ${BLOCK + 2}u - block.part_count; }
      sum += load(raw_states[slot * ${QUADS}u + q]) * vectors[LOCAL_OFFSET_SCALE + d * ${QUADS}u + q];
    }
    let before = block.styled_parts & ((1u << part) - 1u);
    let after = block.styled_parts & ~((2u << part) - 1u);
    let previous = select(firstLeadingBit(before), ${BLOCK + 4}u, before == 0u);
    let next = select(firstTrailingBit(after), ${BLOCK + 5}u, after == 0u);
    sum += load(raw_states[previous * ${QUADS}u + q]) * vectors[LOCAL_NONSPACE_SCALE + q] +
      load(raw_states[next * ${QUADS}u + q]) * vectors[LOCAL_NONSPACE_SCALE + ${QUADS}u + q];
    leaf_states[block.part_start * ${QUADS}u + at] = store(sum * FEATURE_EMBEDDING_SCALE + vectors[LEAF_BIAS + q]);
  }
}

// Reads the block's local states into states, and leaves in gates and targets how each part moves a
// running state s: s += gate * (target - s). The gate is the sigmoid's distance from one, because
// 16 bits hold a small number more precisely than one close to one.
fn load_updates(block: TreeBlock, lane: u32) {
  for (var at = lane; at < block.part_count * ${QUADS}u; at += ${LANES}u) {
    states[at] = tanh(load(leaf_states[block.part_start * ${QUADS}u + at]));
  }
  workgroupBarrier();
  // Each thread computes four channels for two parts, so every weight load serves both.
  let first = lane / ${QUADS}u * ${QUADS * 2}u;
  let second = first + ${QUADS}u;
  let q = lane % ${QUADS}u;
  if (first < block.part_count * ${QUADS}u) {
    var first_input = vec4<f32>();
    var second_input = vec4<f32>();
    var first_gate = vec4<f32>();
    var second_gate = vec4<f32>();
    for (var c = 0u; c < ${QUADS}u; c++) {
      let input = tile(STATE_INPUT + q * ${QUADS}u + c);
      let gate = tile(STATE_GATE + q * ${QUADS}u + c);
      first_input += input * states[first + c];
      second_input += input * states[second + c];
      first_gate += gate * states[first + c];
      second_gate += gate * states[second + c];
    }
    let input_bias = vectors[STATE_INPUT_BIAS + q];
    let gate_bias = vectors[STATE_GATE_BIAS + q];
    targets[first + q] = store(tanh(first_input * STATE_INPUT_SCALE + input_bias));
    targets[second + q] = store(tanh(second_input * STATE_INPUT_SCALE + input_bias));
    gates[first + q] = store(sigmoid(-first_gate * STATE_GATE_SCALE - gate_bias));
    gates[second + q] = store(sigmoid(-second_gate * STATE_GATE_SCALE - gate_bias));
  }
  workgroupBarrier();
}

// Reduces each block to one affine step in either direction: state * keep + sum.
@compute @workgroup_size(${LANES})
fn scan_blocks(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let index = flat_group(group);
  if (index >= params.end_block) { return; }
  let block = blocks[index];
  load_updates(block, lane);
  if (lane >= ${QUADS * 2}u) { return; }
  let q = lane % ${QUADS}u;
  let reverse = lane >= ${QUADS}u;
  var keep = vec4<f32>(1.0);
  var state = vec4<f32>();
  for (var i = 0u; i < block.part_count; i++) {
    let at = select(i, block.part_count - 1u - i, reverse) * ${QUADS}u + q;
    let gate = load(gates[at]);
    keep -= keep * gate;
    state += gate * (load(targets[at]) - state);
  }
  // Both directions keep the same share, so each block stores keep and two sums.
  let out = (index * ${QUADS}u + q) * 4u;
  if (reverse) { scratch[out + 2u] = state; } else { scratch[out] = keep; scratch[out + 1u] = state; }
}

// Replaces each block's sums with the states that reach the block. One workgroup for each direction of
// a stream scans 32 blocks at a time.
@compute @workgroup_size(${BLOCK * QUADS})
fn scan_prefixes(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let index = flat_group(group);
  if (index >= params.stream_count * 2u) { return; }
  let stream = streams[index / 2u];
  let reverse = index & 1u;
  let q = lane % ${QUADS}u;
  let row = lane / ${QUADS}u;
  var carry = vec4<f32>();
  for (var chunk = 0u; chunk < stream.block_count; chunk += ${BLOCK}u) {
    let position = chunk + row;
    let valid = position < stream.block_count;
    let at = ((stream.block_start + select(position, stream.block_count - 1u - position, reverse == 1u)) * ${QUADS}u + q) * 4u;
    var keep = vec4<f32>(1.0);
    var sum = vec4<f32>();
    if (valid) { keep = scratch[at]; sum = scratch[at + 1u + reverse]; }
    scan_keep[lane] = keep;
    scan_sum[lane] = sum;
    for (var step = 1u; step < ${BLOCK}u; step *= 2u) {
      workgroupBarrier();
      var previous_keep = vec4<f32>(1.0);
      var previous_sum = vec4<f32>();
      if (row >= step) { previous_keep = scan_keep[lane - step * ${QUADS}u]; previous_sum = scan_sum[lane - step * ${QUADS}u]; }
      workgroupBarrier();
      sum += keep * previous_sum;
      keep *= previous_keep;
      scan_keep[lane] = keep;
      scan_sum[lane] = sum;
    }
    workgroupBarrier();
    if (valid) {
      var state = carry;
      if (row > 0u) { state = scan_keep[lane - ${QUADS}u] * carry + scan_sum[lane - ${QUADS}u]; }
      scratch[at + 1u + reverse] = state;
    }
    let last = ${(BLOCK - 1) * QUADS}u + q;
    carry = scan_keep[last] * carry + scan_sum[last];
    workgroupBarrier();
  }
}

// Runs the incoming states through each block and mixes them into its leaves.
@compute @workgroup_size(${LANES})
fn mix_states(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let index = flat_group(group);
  if (index >= params.end_block) { return; }
  let block = blocks[index];
  load_updates(block, lane);
  let q = lane % ${QUADS}u;
  // local_tree first holds each part's forward and backward states.
  if (lane < ${QUADS * 2}u) {
    let reverse = lane / ${QUADS}u;
    var state = scratch[(index * ${QUADS}u + q) * 4u + 1u + reverse];
    for (var i = 0u; i < block.part_count; i++) {
      let part = select(i, block.part_count - 1u - i, reverse == 1u);
      state += load(gates[part * ${QUADS}u + q]) * (load(targets[part * ${QUADS}u + q]) - state);
      local_tree[part * ${QUADS * 2}u + lane] = store(state);
    }
  }
  workgroupBarrier();
  let part = lane / ${QUADS}u * 2u;
  if (part >= block.part_count) { return; }
  var first = vec4<f32>();
  var second = vec4<f32>();
  for (var c = 0u; c < ${QUADS * 2}u; c++) {
    let weights = tile(STATE_MIX + q * ${QUADS * 2}u + c);
    first += weights * load(local_tree[part * ${QUADS * 2}u + c]);
    second += weights * load(local_tree[(part + 1u) * ${QUADS * 2}u + c]);
  }
  let at = part * ${QUADS}u + q;
  let bias = vectors[STATE_MIX_BIAS + q];
  let leaf = block.part_start * ${QUADS}u + at;
  leaf_states[leaf] = store(tanh(first * STATE_MIX_SCALE + states[at] + bias));
  if (part + 1u < block.part_count) {
    leaf_states[leaf + ${QUADS}u] = store(tanh(second * STATE_MIX_SCALE + states[at + ${QUADS}u] + bias));
  }
}

// Channel h mixes with channel h ^ 2^depth: inside a vector at the first two depths, else in another.
fn partner_quad(q: u32, depth: u32) -> u32 { return q ^ ((1u << depth) >> 2u); }
fn partner_order(value: vec4<f32>, depth: u32) -> vec4<f32> {
  if (depth == 0u) { return value.yxwz; }
  if (depth == 1u) { return value.zwxy; }
  return value;
}
fn local_cross(node: u32, q: u32, depth: u32) -> vec4<f32> {
  return partner_order(load(local_tree[node * ${QUADS}u + partner_quad(q, depth)]), depth);
}
// Above the blocks, depth is at least 5, so the partner is always half the channels away.
fn global_cross(node: u32, q: u32) -> vec4<f32> { return load(tree_up_states[node * ${QUADS}u + (q ^ ${QUADS / 2}u)]); }

fn merge_state(left: vec4<f32>, right: vec4<f32>, left_cross: vec4<f32>, right_cross: vec4<f32>, q: u32, depth: u32) -> vec4<f32> {
  let scale = min(depth, ${scaleBuckets - 1}u) * ${QUADS}u + q;
  let mixed = tanh(
    left * vectors[MERGE_OWN_LEFT + scale] + right * vectors[MERGE_OWN_RIGHT + scale] +
    left_cross * vectors[MERGE_CROSS_LEFT + scale] + right_cross * vectors[MERGE_CROSS_RIGHT + scale] +
    vectors[MERGE_BIAS + scale]
  );
  return (mixed + select(right, left, q < ${QUADS / 2}u)) * 0.5;
}

fn descend_state(
  parent: vec4<f32>, own: vec4<f32>, sibling: vec4<f32>,
  parent_cross: vec4<f32>, own_cross: vec4<f32>, sibling_cross: vec4<f32>,
  q: u32, depth: u32, right: bool,
) -> vec4<f32> {
  let scale = min(depth, ${scaleBuckets - 1}u) * ${QUADS}u + q;
  let mixed = tanh(
    parent * vectors[DOWN_OWN_PARENT + scale] + own * vectors[DOWN_OWN_SELF + scale] +
    sibling * vectors[DOWN_OWN_SIBLING + scale] + parent_cross * vectors[DOWN_CROSS_PARENT + scale] +
    own_cross * vectors[DOWN_CROSS_SELF + scale] + sibling_cross * vectors[DOWN_CROSS_SIBLING + scale] +
    vectors[select(DOWN_LEFT_BIAS, DOWN_RIGHT_BIAS, right) + scale]
  );
  return mix(mixed, parent, sigmoid(vectors[DOWN_SKIP + scale]));
}

// Leaves the block's subtree in local_tree, from its root at node 0 to the leaves at node 31.
fn climb(block: TreeBlock, lane: u32) {
  for (var at = lane; at < block.part_count * ${QUADS}u; at += ${LANES}u) {
    local_tree[${(BLOCK - 1) * QUADS}u + at] = leaf_states[block.part_start * ${QUADS}u + at];
  }
  workgroupBarrier();
  var width = ${BLOCK / 2}u;
  var valid = block.part_count;
  for (var depth = 0u; depth < ${Math.log2(BLOCK)}u; depth++) {
    for (var at = lane; at < width * ${QUADS}u; at += ${LANES}u) {
      let child = at / ${QUADS}u * 2u;
      let left = width * 2u - 1u + child;
      let q = at % ${QUADS}u;
      var merged = vec4<f32>();
      if (child < valid) {
        merged = load(local_tree[left * ${QUADS}u + q]);
        if (child + 1u < valid) {
          merged = merge_state(merged, load(local_tree[(left + 1u) * ${QUADS}u + q]),
            local_cross(left, q, depth), local_cross(left + 1u, q, depth), q, depth);
        }
      }
      local_tree[(width - 1u) * ${QUADS}u + at] = store(merged);
    }
    workgroupBarrier();
    width /= 2u;
    valid = (valid + 1u) / 2u;
  }
}

@compute @workgroup_size(${LANES})
fn tree_up(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let index = flat_group(group);
  if (index >= params.end_block) { return; }
  let block = blocks[index];
  let stream = streams[block.block_stream];
  climb(block, lane);
  if (lane < ${QUADS}u) {
    tree_up_states[(stream.tree_offset + stream.tree_power - 1u + block.local_index) * ${QUADS}u + lane] = local_tree[lane];
  }
}

// Climbs from the block roots of a stream to the root of the stream, then descends again.
@compute @workgroup_size(256)
fn tree_global(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let index = flat_group(group);
  if (index >= params.stream_count) { return; }
  let stream = streams[index];
  let q = lane % ${QUADS}u;
  let first_child = lane / ${QUADS}u * 2u;
  var valid = stream.block_count;
  var depth = ${Math.log2(BLOCK)}u;
  for (var width = stream.tree_power / 2u; width > 0u; width /= 2u) {
    for (var child = first_child; child < valid; child += ${256 / QUADS * 2}u) {
      let left = stream.tree_offset + width * 2u - 1u + child;
      var merged = load(tree_up_states[left * ${QUADS}u + q]);
      if (child + 1u < valid) {
        merged = merge_state(merged, load(tree_up_states[(left + 1u) * ${QUADS}u + q]),
          global_cross(left, q), global_cross(left + 1u, q), q, depth);
      }
      tree_up_states[(stream.tree_offset + width - 1u + child / 2u) * ${QUADS}u + q] = store(merged);
    }
    storageBarrier(); workgroupBarrier();
    valid = (valid + 1u) / 2u;
    depth++;
  }
  if (lane < ${QUADS}u) { scratch[stream.tree_offset * ${QUADS}u + q] = load(tree_up_states[stream.tree_offset * ${QUADS}u + q]); }
  storageBarrier(); workgroupBarrier();
  for (var width = 1u; width < stream.tree_power; width *= 2u) {
    depth--;
    let child_span = stream.tree_power / (width * 2u);
    valid = (stream.block_count + child_span - 1u) / child_span;
    for (var child = first_child; child < valid; child += ${256 / QUADS * 2}u) {
      let node = stream.tree_offset + width - 1u + child / 2u;
      let left = stream.tree_offset + width * 2u - 1u + child;
      let parent = scratch[node * ${QUADS}u + q];
      if (child + 1u >= valid) {
        scratch[left * ${QUADS}u + q] = parent;
        continue;
      }
      let own = load(tree_up_states[left * ${QUADS}u + q]);
      let sibling = load(tree_up_states[(left + 1u) * ${QUADS}u + q]);
      let parent_cross = scratch[node * ${QUADS}u + (q ^ ${QUADS / 2}u)];
      let own_cross = global_cross(left, q);
      let sibling_cross = global_cross(left + 1u, q);
      scratch[left * ${QUADS}u + q] = descend_state(parent, own, sibling, parent_cross, own_cross, sibling_cross, q, depth, false);
      scratch[(left + 1u) * ${QUADS}u + q] = descend_state(parent, sibling, own, parent_cross, sibling_cross, own_cross, q, depth, true);
    }
    storageBarrier(); workgroupBarrier();
  }
}

// Descends from each block's root to the tree context of each of its parts.
@compute @workgroup_size(${LANES})
fn tree_down(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let index = params.first_block + flat_group(group);
  if (index >= params.end_block) { return; }
  let block = blocks[index];
  let stream = streams[block.block_stream];
  climb(block, lane);
  if (lane < ${QUADS}u) {
    local_tree[lane] = store(scratch[(stream.tree_offset + stream.tree_power - 1u + block.local_index) * ${QUADS}u + lane]);
  }
  workgroupBarrier();
  var depth = ${Math.log2(BLOCK) - 1}u;
  for (var width = 2u; width <= ${BLOCK}u; width *= 2u) {
    let child_span = ${BLOCK}u / width;
    let valid = (block.part_count + child_span - 1u) / child_span;
    // A level reads its own nodes on the way up, so it is written to next_level first.
    for (var at = lane; at < valid * ${QUADS}u; at += ${LANES}u) {
      let child = at / ${QUADS}u;
      let q = at % ${QUADS}u;
      let parent = width / 2u - 1u + child / 2u;
      let own = width - 1u + child;
      let sibling = width - 1u + (child ^ 1u);
      var state = load(local_tree[parent * ${QUADS}u + q]);
      if ((child | 1u) < valid) {
        state = descend_state(state, load(local_tree[own * ${QUADS}u + q]), load(local_tree[sibling * ${QUADS}u + q]),
          local_cross(parent, q, depth), local_cross(own, q, depth), local_cross(sibling, q, depth), q, depth, (child & 1u) == 1u);
      }
      next_level[at] = store(state);
    }
    workgroupBarrier();
    for (var at = lane; at < valid * ${QUADS}u; at += ${LANES}u) { local_tree[(width - 1u) * ${QUADS}u + at] = next_level[at]; }
    workgroupBarrier();
    depth--;
  }
  for (var at = lane; at < block.part_count * ${QUADS}u; at += ${LANES}u) {
    contexts[(block.part_start - params.first_part) * ${QUADS}u + at] = local_tree[${(BLOCK - 1) * QUADS}u + at];
  }
}

fn write_label(part: u32, value: u32) {
  let ignored = atomicOr(&labels[part / 4u], value << (part % 4u * 8u));
}

// Classifies the block's styled parts. They are packed together first, so whitespace leaves no threads
// idle.
@compute @workgroup_size(${classifierLanes})
fn classify(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let index = params.first_block + flat_group(group);
  if (index >= params.end_block) { return; }
  let block = blocks[index];
  let styled_count = countOneBits(block.styled_parts);
  let is_part = lane < block.part_count;
  let is_styled = is_part && ((block.styled_parts >> (lane & 31u)) & 1u) == 1u;
  for (var first = 0u; first < ${BLOCK}u; first += ${CLASSIFIER_PARTS}u) {
    if (is_styled) {
      let rank = countOneBits(block.styled_parts & ((1u << lane) - 1u));
      if (rank >= first && rank < first + ${CLASSIFIER_PARTS}u) { classifier_parts[rank - first] = lane; }
    }
    workgroupBarrier();
    let count = min(styled_count, first + ${CLASSIFIER_PARTS}u) - min(styled_count, first);
    for (var at = lane; at < count * ${QUADS * 2}u; at += ${classifierLanes}u) {
      let slot = at / ${QUADS * 2}u;
      let q = at % ${QUADS}u;
      let part = block.part_start + classifier_parts[slot];
      var value = leaf_states[part * ${QUADS}u + q];
      if ((at & ${QUADS}u) != 0u) { value = contexts[(part - params.first_part) * ${QUADS}u + q]; }
      classifier_inputs[slot * ${inputQuads}u + at % ${QUADS * 2}u] = value;
    }
    workgroupBarrier();
    if (lane < count * ${auxiliary / 4}u) {
      let at = lane / ${auxiliary / 4}u * ${inputQuads}u;
      let q = lane % ${auxiliary / 4}u;
      var value = vec4<f32>();
      for (var c = 0u; c < ${QUADS * 2}u; c++) { value += tile(AUXILIARY_OUTPUT + q * ${QUADS * 2}u + c) * load(classifier_inputs[at + c]); }
      classifier_inputs[at + ${QUADS * 2}u + q] = store(sigmoid(value * AUXILIARY_OUTPUT_SCALE + vectors[AUXILIARY_BIAS + q]));
    }
    workgroupBarrier();
    // Each thread computes four units for four parts, so every weight load serves all of them.
    let q = lane % ${unitQuads}u;
    let slot = lane / ${unitQuads}u * ${CLASSIFIER_SHARED_PARTS}u;
    if (slot < count) {
      var sum0 = vec4<f32>();
      var sum1 = vec4<f32>();
      var sum2 = vec4<f32>();
      var sum3 = vec4<f32>();
      let input0 = slot * ${inputQuads}u;
      for (var c = 0u; c < ${inputQuads}u; c++) {
        let weights = tile(CLASSIFIER_INPUT + q * ${inputQuads}u + c);
        sum0 += weights * load(classifier_inputs[input0 + c]);
        sum1 += weights * load(classifier_inputs[input0 + ${inputQuads}u + c]);
        sum2 += weights * load(classifier_inputs[input0 + ${inputQuads * 2}u + c]);
        sum3 += weights * load(classifier_inputs[input0 + ${inputQuads * 3}u + c]);
      }
      let at = slot * ${unitQuads}u + q;
      let bias = vectors[CLASSIFIER_BIAS + q];
      classifier_units[at] = store(tanh(sum0 * CLASSIFIER_INPUT_SCALE + bias));
      classifier_units[at + ${unitQuads}u] = store(tanh(sum1 * CLASSIFIER_INPUT_SCALE + bias));
      classifier_units[at + ${unitQuads * 2}u] = store(tanh(sum2 * CLASSIFIER_INPUT_SCALE + bias));
      classifier_units[at + ${unitQuads * 3}u] = store(tanh(sum3 * CLASSIFIER_INPUT_SCALE + bias));
    }
    workgroupBarrier();
    if (lane < count * ${scoreQuads}u) {
      let row = lane % ${scoreQuads}u;
      var score = vec4<f32>();
      for (var c = 0u; c < ${unitQuads}u; c++) {
        score += tile(OUTPUT + row * ${unitQuads}u + c) * load(classifier_units[lane / ${scoreQuads}u * ${unitQuads}u + c]);
      }
      classifier_scores[lane] = score * OUTPUT_SCALE + vectors[OUTPUT_BIAS + row];
    }
    workgroupBarrier();
    if (lane < count) {
      // The class needs four bits of its label byte. The other four carry the
      // selected class's softmax probability in sixteenths, rounded down.
      let row = lane * ${scoreQuads}u;
      var selected = 0u;
      var selected_score = classifier_scores[row].x;
      for (var output = 1u; output < ${outputs}u; output++) {
        let score = classifier_scores[row + output / 4u][output & 3u];
        if (score > selected_score) { selected_score = score; selected = output; }
      }
      var total = 0.0;
      for (var output = 0u; output < ${outputs}u; output++) {
        total += exp(classifier_scores[row + output / 4u][output & 3u] - selected_score);
      }
      write_label(block.part_start + classifier_parts[lane], selected | (min(15u, u32(16.0 / total)) << 4u));
    }
    workgroupBarrier();
  }
  // Whitespace is never classified and reports the top level.
  if (is_part && !is_styled) { write_label(block.part_start + lane, 240u); }
}
`;
}
