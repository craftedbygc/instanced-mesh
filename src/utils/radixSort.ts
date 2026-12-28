const digitBits = 11;
const digitCount = 1 << digitBits;
const digitMask = digitCount - 1;
const passCount = 3;
const histograms = new Uint32Array(digitCount * passCount);
let keys = new Uint32Array(0);
let auxKeys = new Uint32Array(0);
let auxIds = new Uint32Array(0);

/** Depth of each entry to sort. Replaced by `prepareRadixSort`. */
export let sortDepths = new Float32Array(0);
/** Bits of `sortDepths`: integers below `2 ** 31` written here sort by value. Replaced with it. */
export let sortDepthBits = new Uint32Array(sortDepths.buffer);
/** ID of each entry to sort. Replaced by `prepareRadixSort`. */
export let sortIds = new Uint32Array(0);

/** Makes room for `count` entries in the arrays `radixSort` reads, which are then written by the caller. */
export function prepareRadixSort(count: number): void {
  if (count <= keys.length) return;
  sortDepths = new Float32Array(count);
  sortDepthBits = new Uint32Array(sortDepths.buffer);
  keys = new Uint32Array(count);
  auxKeys = new Uint32Array(count);
  sortIds = new Uint32Array(count);
  auxIds = new Uint32Array(count);
}

/** Writes the first `count` IDs of `sortIds` into `target` by the depths of `sortDepths`, keeping the order of equal depths. */
export function radixSort(target: Uint32Array, count: number, descending: boolean): void {
  const histogram = histograms;
  histogram.fill(0);
  const bits = sortDepthBits;
  let sourceKeys = keys;
  let sourceIds = sortIds;
  let targetKeys = auxKeys;
  let targetIds = auxIds;

  for (let i = 0; i < count; i++) {
    const value = bits[i];
    const key = (value & 0x80000000) !== 0 ? ~value >>> 0 : (value | 0x80000000) >>> 0;
    sourceKeys[i] = key;
    histogram[key & digitMask]++;
    histogram[digitCount + ((key >>> digitBits) & digitMask)]++;
    histogram[2 * digitCount + (key >>> (2 * digitBits))]++;
  }

  let lastPass = -1;
  for (let pass = 0; pass < passCount; pass++) {
    if (!isUniformDigit(histogram, pass * digitCount, count)) {
      lastPass = pass;
    }
  }

  for (let pass = 0; pass <= lastPass; pass++) {
    const base = pass * digitCount;
    if (isUniformDigit(histogram, base, count)) continue;
    let sum = 0;
    for (let digit = 0; digit < digitCount; digit++) {
      const value = histogram[base + digit];
      histogram[base + digit] = sum;
      sum += value;
    }
    const shift = pass * digitBits;
    if (pass === lastPass) {
      scatterLast(sourceKeys, sourceIds, target, histogram, base, shift, count, descending);
      return;
    }
    for (let i = 0; i < count; i++) {
      const key = sourceKeys[i];
      const slot = histogram[base + ((key >>> shift) & digitMask)]++;
      targetKeys[slot] = key;
      targetIds[slot] = sourceIds[i];
    }
    const keySwap = sourceKeys;
    sourceKeys = targetKeys;
    targetKeys = keySwap;
    const idSwap = sourceIds;
    sourceIds = targetIds;
    targetIds = idSwap;
  }

  copyOrdered(sourceIds, target, count, descending);
}

function isUniformDigit(histogram: Uint32Array, base: number, count: number): boolean {
  let value = 0;
  for (let digit = 0; digit < digitCount; digit++) {
    value = histogram[base + digit];
    if (value !== 0) break;
  }
  return value === count;
}

function scatterLast(sourceKeys: Uint32Array, sourceIds: Uint32Array, target: Uint32Array, histogram: Uint32Array, base: number, shift: number, count: number,
  descending: boolean): void {
  const last = count - 1;
  for (let i = 0; i < count; i++) {
    const slot = histogram[base + ((sourceKeys[i] >>> shift) & digitMask)]++;
    target[descending ? last - slot : slot] = sourceIds[i];
  }
}

function copyOrdered(source: Uint32Array, target: Uint32Array, count: number, descending: boolean): void {
  if (!descending) {
    target.set(source.subarray(0, count));
    return;
  }
  const last = count - 1;
  for (let i = 0; i < count; i++) {
    target[last - i] = source[i];
  }
}
