import assert from "node:assert/strict";
import test from "node:test";

import { createTreeLayout } from "../src/gpu.js";
import { prepareTreeSource, releaseTreePrepared } from "../src/prepare-tree.js";
import {
  runtimeTreeFeatureLayout, treeFeatureLayout, unreachableTreeFeatureRows,
} from "../src/tree-features.js";

test("simple tree parts keep words, spaces and CRLF but split every symbol", () => {
  const source = "wsl:${fp}\r\n café++";
  const prepared = prepareTreeSource(source);
  try {
    const [, ranges, streams, tokenCount] = prepared;
    const parts = Array.from({ length: tokenCount }, (_, index) =>
      source.slice(ranges[index * 2], ranges[index * 2 + 1]));
    assert.deepEqual(parts,
      ["wsl", ":", "$", "{", "fp", "}", "\r\n", " ", "café", "+", "+"]);
    assert.equal(parts.join(""), source);
    assert.deepEqual([...streams], [0, tokenCount]);
  } finally {
    releaseTreePrepared(prepared);
  }
});

test("non-ASCII spelling is normalized without changing source ranges", () => {
  const first = prepareTreeSource("café");
  const second = prepareTreeSource("caf_");
  try {
    assert.deepEqual(first[0], second[0]);
    assert.deepEqual([...first[1]], [0, 4]);
  } finally {
    releaseTreePrepared(first);
    releaseTreePrepared(second);
  }
});

test("tree layout preserves request boundaries without semantic segmentation", () => {
  const layout = createTreeLayout(new Uint32Array(310 * 2), Uint32Array.of(0, 300, 300, 10));
  const [, , streams, blocks, count, treeNodes] = layout;
  assert.equal(count, 11);
  assert.equal(treeNodes, 32);
  assert.deepEqual([...streams], [0, 300, 0, 10, 0, 16, 300, 10, 10, 1, 31, 1]);
  const [all, none] = [0xffff_ffff, 0xffff_ffff];
  assert.deepEqual([...blocks.slice(0, 21)],
    [0, 32, 0, 0, all, none, 32, 32, 32, 0, 1, all, 31, 64, 64, 32, 0, 2, all, 63, 96]);
  assert.deepEqual([...blocks.slice(-14)], [288, 12, 0, 9, 0xfff, 287, none, 300, 10, 1, 0, 0x3ff, none, none]);
});

test("blocks know their styled parts and the nearest ones outside, within their request", () => {
  // Two requests of 100 and 40 parts, all whitespace but for a few words and symbols.
  const features = new Uint32Array(140 * 2);
  for (let part = 0; part < 140; part++) features[part * 2] = 1 + part % 2;
  const styled = [3, 31, 64, 99, 100, 139];
  for (const part of styled) features[part * 2] = part % 2 * 3;
  const streams = Uint32Array.of(0, 100, 100, 40);
  const layout = createTreeLayout(features, streams);
  const blocks = layout[3];
  const none = 0xffff_ffff;
  const facts = Array.from({ length: layout[4] }, (_, block) => [...blocks.slice(block * 7 + 4, block * 7 + 7)]);
  assert.deepEqual(facts, [
    [(1 << 3 | 1 << 31) >>> 0, none, 64],
    [0, 31, 64],
    [1, 31, 99],
    [1 << 3, 64, none],
    [1, none, 139],
    [1 << 7, 100, none],
  ]);
  // Reusing a layout's storage must not keep anything of its previous features.
  const reused = createTreeLayout(new Uint32Array(140 * 2).fill(1), streams, layout);
  assert.equal(reused[1], layout[1]);
  for (let block = 0; block < reused[4]; block++) {
    assert.deepEqual([...reused[3].slice(block * 7 + 4, block * 7 + 7)], [0, none, none]);
  }
});

test("runtime features omit only unreachable pair sentinel rows", () => {
  const training = treeFeatureLayout();
  const runtime = runtimeTreeFeatureLayout();
  assert.deepEqual(unreachableTreeFeatureRows(), [659, 674, 675, 690, 691, 723]);
  assert.equal(runtime.inputSize, training.inputSize - 6);
  assert.equal(runtime.previousPair, 659);
  assert.equal(runtime.nextPair, 673);
  assert.equal(runtime.previousSymbolPair, 687);
  assert.equal(runtime.nextSymbolPair, 718);
});
