import {
  runtimeTreeFeatureLayout, unreachableTreeFeatureRows,
} from "./tree-features.js";

// Runtime order is independent from the training checkpoint schema.
//
// Matrices come first, as half-float integers that the shader reads in 4 by 4
// tiles. The rest are float vectors in a buffer of their own.
//
// The classifier matrix is the hottest loop of the runtime, so it leads: on an
// Apple M4 Pro, whole calls took about 20% longer with it at the end of the
// buffer. The rest of the order has no measured effect on speed and was
// selected against the promoted model's Brotli-11 size.
const RUNTIME_MATRICES = [
  "classifierInput", "stateInput", "output", "stateGate", "stateMix", "auxiliaryOutput", "featureEmbedding",
];
const RUNTIME_VECTORS = [
  "localOffsetScale", "stateInputBias", "stateMixBias", "mergeOwnRight", "stateGateBias",
  "localNonspaceScale", "auxiliaryBias", "leafBias", "classifierBias", "mergeOwnLeft",
  "mergeCrossRight", "downCrossSibling", "downOwnSibling", "downSkip", "mergeBias",
  "downRightBias", "outputBias", "downOwnParent", "downOwnSelf", "mergeCrossLeft",
  "downCrossParent", "downCrossSelf", "downLeftBias",
];

export function isHybridTree(model) {
  return model?.model === "hierarchical-tree" && model.formatVersion === 9;
}

export function validTreeContext(model) {
  return isHybridTree(model) && model.architecture?.context === "local-affine-tree" &&
    model.architecture?.localRadius === 2;
}

export function validateHybridTensors(model) {
  if (!isHybridTree(model)) return;
  const h = model.hiddenSize;
  const lengths = {
    neighborScale: 3 * h, localOffsetScale: 5 * h, localNonspaceScale: 2 * h,
    stateInput: h * h, stateInputBias: h, stateGate: h * h, stateGateBias: h,
    stateMix: h * 2 * h, stateMixBias: h,
  };
  const tensors = model.quantization?.tensors ?? [];
  for (const [name, length] of Object.entries(lengths)) {
    const matches = tensors.filter((tensor) => tensor.name === name);
    const tensor = matches[0];
    if (matches.length !== 1 || tensor.length !== length || !Number.isInteger(tensor.offset) ||
        tensor.offset < 0 || tensor.offset + length > model.quantization.parameterCount) {
      throw new Error(`invalid hybrid runtime tensor ${name}`);
    }
  }
}

export function runtimeTensorLayout(model) {
  validateHybridTensors(model);
  const sourceTensors = model.quantization.tensors;
  const tensors = new Map(sourceTensors.map((tensor) => [tensor.name, tensor]));
  const expected = new Set([...RUNTIME_MATRICES, ...RUNTIME_VECTORS, "neighborScale"]);
  if (sourceTensors.some(({ name }) => !expected.has(name)) ||
      expected.size !== sourceTensors.length) {
    throw new Error("promoted hierarchical-tree tensor layout is incompatible with this runtime");
  }

  const hidden = model.hiddenSize;
  const hashBuckets = model.architecture.lexemeHashBuckets ?? 128;
  const compactFeatures = runtimeTreeFeatureLayout(hashBuckets, model.featureVersion);
  const omittedRows = unreachableTreeFeatureRows(hashBuckets, model.featureVersion);
  let offset = 0;
  return [...RUNTIME_MATRICES, ...RUNTIME_VECTORS].map((name, index) => {
    if (index === RUNTIME_MATRICES.length) offset = 0;
    const source = tensors.get(name);
    if (!source) throw new Error(`promoted hierarchical-tree model is missing ${name}`);
    const sourceRanges = name === "featureEmbedding"
      ? embeddingSourceRanges(source, hidden, model.inputSize, omittedRows)
      : [source.offset, source.offset + source.length];
    const length = name === "featureEmbedding"
      ? compactFeatures.inputSize * hidden
      : source.length;
    const matrix = index < RUNTIME_MATRICES.length;
    const quads = quadShape(model, name);
    if (quads && quads[0] * quads[1] !== length) {
      throw new Error(`invalid runtime matrix shape for ${name}`);
    }
    if (quads && quads[1] % 4) {
      throw new Error(`runtime tensor ${name} needs a multiple of four input units`);
    }
    const storedLength = quads ? Math.ceil(quads[0] / 4) * 4 * quads[1] : Math.ceil(length / 4) * 4;
    const tensor = { name, matrix, offset, length, storedLength, scale: source.scale, sourceRanges, quads };
    offset += storedLength;
    return tensor;
  });
}

// The shader computes four output units per thread. These [rows][columns]
// matrices are stored as [rows / 4][columns][4], with zeros for missing rows,
// so that a 4 by 4 tile times four inputs gives four units.
function quadShape(model, name) {
  const hidden = model.hiddenSize;
  const classifier = model.architecture.classifierDimensions;
  const auxiliary = model.architecture.auxiliaryStates.length;
  if (name === "stateInput" || name === "stateGate") return [hidden, hidden];
  if (name === "stateMix") return [hidden, hidden * 2];
  if (name === "classifierInput") return [classifier, hidden * 2 + auxiliary];
  if (name === "auxiliaryOutput") return [auxiliary, hidden * 2];
  if (name === "output") return [model.outputSize, classifier];
  return undefined;
}

function embeddingSourceRanges(tensor, hidden, inputSize, omittedRows) {
  if (tensor.length !== inputSize * hidden) {
    throw new Error("invalid feature embedding tensor length");
  }
  const ranges = [];
  let firstRow = 0;
  for (const row of omittedRows) {
    if (row > firstRow) ranges.push(
      tensor.offset + firstRow * hidden,
      tensor.offset + row * hidden,
    );
    firstRow = row + 1;
  }
  if (firstRow < inputSize) ranges.push(
    tensor.offset + firstRow * hidden,
    tensor.offset + inputSize * hidden,
  );
  return ranges;
}
