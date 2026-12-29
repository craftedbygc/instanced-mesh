import assert from 'node:assert/strict';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { cpus } from 'node:os';
import { dirname, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { Box3, BoxGeometry, Frustum, Matrix4, MeshBasicMaterial, PerspectiveCamera, Quaternion, Sphere, Vector3 } from 'three';
import type { InstancedMesh2 } from '../src/index.js';
import { classicRenderer } from '../tests/helpers/classicRenderer.js';

/** Selection time while groups of instances jump far at once: the frame of a jump, the frames between two, and the worst ones. */

const sourceRoot = process.env['MOVES_BENCH_SOURCE_ROOT'] ?? '.';
const runtime = await import(pathToFileURL(resolve(sourceRoot, 'src/index.ts')).href) as typeof import('../src/index.js');

function parameter(name: string, fallback: number): number {
  const value = Number(process.env[name] ?? fallback);
  assert(Number.isSafeInteger(value) && value > 0, `Invalid ${name}`);
  return value;
}

const frames = parameter('MOVES_BENCH_FRAMES', 4000);
const warmup = parameter('MOVES_BENCH_WARMUP', 1000);
/** Frames at the start of a run that are not reported: the tree is new, so they are not typical. */
const settling = 200;
/** Frames between two comparisons with the reference. */
const checkInterval = 97;
const lodDistance = 60;
/** The reference works in doubles and the library in floats: instances this close to a limit may go either way. */
const tolerance = 1e-2;

/** Deterministic uniform values in [0, 1). */
function random(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const up = new Vector3(0, 1, 0);

/** Instances to write in a frame, prepared outside of the timing. */
class Writes {
  public readonly ids: Uint32Array;
  public readonly matrices: Matrix4[];
  public count = 0;
  private readonly _next: () => number;
  private readonly _position = new Vector3();
  private readonly _rotation = new Quaternion();
  private readonly _scale = new Vector3();

  public constructor(capacity: number, next: () => number) {
    this._next = next;
    this.ids = new Uint32Array(capacity);
    this.matrices = Array.from({ length: capacity }, () => new Matrix4());
  }

  public add(id: number, x: number, z: number): void {
    const next = this._next;
    const scale = 0.8 + next() * 0.4;

    this._position.set(x, next() * 3, z);
    this._rotation.setFromAxisAngle(up, next() * Math.PI * 2);
    this._scale.set(scale, scale * (0.8 + next() * 0.4), scale);
    this.matrices[this.count].compose(this._position, this._rotation, this._scale);
    this.ids[this.count++] = id;
  }
}

interface Pattern {
  readonly count: number;
  /** Adds the instances that move in `frame` to `writes`; frame -1 places every one. */
  step(frame: number, writes: Writes): void;
  /** Reach of each instance from the point that is followed: farther ones are hidden. `null` without hidden instances. */
  readonly reach: Float32Array | null;
}

/** Metres from the start of the point that the camera and the grass follow: 10 m/s at 60 fps, 30 degrees off the axes. */
function follow(frame: number, isStill: boolean, target: Vector3): Vector3 {
  const distance = isStill ? 0 : Math.max(0, frame) / 6;

  return target.set(distance * Math.cos(0.52), 0, distance * Math.sin(0.52));
}

/** A square window of 4 m cells around the point followed: crossing a cell moves one row or column of cells to the other side. */
function createGrass(half: number, side: number, next: () => number, isStill: boolean, radii: readonly [number, number] | null): Pattern {
  const cell = 4;
  const width = half * 2 + 1;
  const perCell = side * side;
  const count = width * width * perCell;
  const held = new Float64Array(width * width * 2).fill(NaN);
  const point = new Vector3();
  const wrap = (value: number): number => ((value % width) + width) % width;

  return {
    count,
    reach: radii === null ? null : Float32Array.from({ length: count }, () => radii[0] + next() * (radii[1] - radii[0])),
    step(frame, writes): void {
      follow(frame, isStill, point);
      const cx = Math.floor(point.x / cell), cz = Math.floor(point.z / cell);
      for (let z = cz - half; z <= cz + half; z++) {
        for (let x = cx - half; x <= cx + half; x++) {
          const slot = wrap(z) * width + wrap(x);
          if (held[slot * 2] === x && held[slot * 2 + 1] === z) continue;
          held[slot * 2] = x;
          held[slot * 2 + 1] = z;
          for (let i = 0; i < perCell; i++) {
            writes.add(slot * perCell + i, (x + (i % side + next()) / side) * cell, (z + (Math.floor(i / side) + next()) / side) * cell);
          }
        }
      }
    }
  };
}

const fieldCount = 35344;
const fieldSize = 188;

/** Groups of 100 to 1,000 instances, 12 m wide; one jumps to a random place every 20 frames. */
function createClusters(next: () => number): Pattern {
  const starts = [0];
  while (starts[starts.length - 1] < fieldCount) starts.push(Math.min(fieldCount, starts[starts.length - 1] + 100 + Math.floor(next() * 900)));
  const place = (cluster: number, writes: Writes): void => {
    const x = (next() - 0.5) * fieldSize, z = (next() - 0.5) * fieldSize;
    for (let id = starts[cluster]; id < starts[cluster + 1]; id++) writes.add(id, x + (next() - 0.5) * 12, z + (next() - 0.5) * 12);
  };

  return {
    count: fieldCount,
    reach: null,
    step(frame, writes): void {
      if (frame < 0) for (let cluster = 0; cluster < starts.length - 1; cluster++) place(cluster, writes);
      else if (frame % 20 === 0) place(Math.floor(next() * (starts.length - 1)), writes);
    }
  };
}

/** 5% of the instances, one by one, jump to random places every `interval` frames. */
function createScatter(next: () => number, interval: number): Pattern {
  const add = (id: number, writes: Writes): void => {
    writes.add(id, (next() - 0.5) * fieldSize, (next() - 0.5) * fieldSize);
  };

  return {
    count: fieldCount,
    reach: null,
    step(frame, writes): void {
      if (frame < 0) for (let id = 0; id < fieldCount; id++) add(id, writes);
      else if (frame % interval === 0) for (let i = 0; i < fieldCount / 20; i++) add(Math.floor(next() * fieldCount), writes);
    }
  };
}

/** `share` of the instances cross the field, each in a straight line at 30 m/s; the others stay. */
function createTraffic(next: () => number, share: number): Pattern {
  const moving = Math.round(fieldCount * share);
  const starts = Float32Array.from({ length: moving * 2 }, () => next() * fieldSize);
  const angles = Float32Array.from({ length: moving }, () => next() * Math.PI * 2);
  const wrap = (value: number): number => ((value % fieldSize) + fieldSize) % fieldSize - fieldSize / 2;

  return {
    count: fieldCount,
    reach: null,
    step(frame, writes): void {
      for (let id = 0; id < moving; id++) {
        writes.add(id, wrap(starts[id * 2] + Math.cos(angles[id]) * frame / 2), wrap(starts[id * 2 + 1] + Math.sin(angles[id]) * frame / 2));
      }
      if (frame < 0) for (let id = moving; id < fieldCount; id++) writes.add(id, (next() - 0.5) * fieldSize, (next() - 0.5) * fieldSize);
    }
  };
}

const patterns: Readonly<Record<string, (next: () => number, isStill: boolean) => Pattern>> = {
  'ring 0': (next, isStill) => createGrass(23, 4, next, isStill, null),
  'ring 1': (next, isStill) => createGrass(15, 6, next, isStill, null),
  'ring 0 in reach': (next, isStill) => createGrass(23, 4, next, isStill, [64, 94]),
  'ring 1 in reach': (next, isStill) => createGrass(15, 6, next, isStill, [29, 64]),
  clusters: (next) => createClusters(next),
  scatter: (next) => createScatter(next, 30),
  'scatter always': (next) => createScatter(next, 1),
  'traffic 3%': (next) => createTraffic(next, 0.03),
  'traffic 20%': (next) => createTraffic(next, 0.2)
};

/** `none` without a BVH, `still` without any change (grass only), `bvh`. */
type Mode = 'none' | 'still' | 'bvh';

function createMesh(count: number): InstancedMesh2 {
  const mesh = new runtime.InstancedMesh2(new BoxGeometry(), new MeshBasicMaterial(), { capacity: count, useDistanceForLOD: true });
  mesh.addInstances(count);
  mesh.geometry.computeBoundingSphere();
  mesh.geometry.computeBoundingBox();
  mesh.addLOD(new BoxGeometry(), new MeshBasicMaterial(), lodDistance);
  return mesh;
}

/** Compares the selection of each level with a test of every instance. */
function verify(mesh: InstancedMesh2, camera: PerspectiveCamera, usesBox: boolean): void {
  const frustum = new Frustum().setFromProjectionMatrix(new Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
  const info = mesh.LODInfo;
  assert(info !== null);
  const levels = new Map<number, number>();
  for (let level = 0; level < 2; level++) {
    const object: InstancedMesh2 = info.objects[level];
    const ids: Uint32Array = object._indexBuffer.array.subarray(0, object.count);
    for (const id of ids) {
      assert(!levels.has(id), `Instance ${id} is selected twice`);
      levels.set(id, level);
    }
  }
  const matrix = new Matrix4();
  const position = new Vector3();
  const box = new Box3();
  const sphere = new Sphere();
  const geometryBox = mesh.geometry.boundingBox;
  const geometrySphere = mesh.geometry.boundingSphere;
  assert(geometryBox !== null && geometrySphere !== null);
  const isInside = (margin: number): boolean => {
    if (usesBox) return frustum.intersectsBox(box.copy(geometryBox).applyMatrix4(matrix).expandByScalar(margin));
    sphere.copy(geometrySphere).applyMatrix4(matrix).radius += margin;
    return frustum.intersectsSphere(sphere);
  };
  for (let id = 0; id < mesh.capacity; id++) {
    mesh.getMatrixAt(id, matrix);
    const level = levels.get(id);
    if (level === undefined) {
      assert(!mesh.getVisibilityAt(id) || !isInside(-tolerance), `Instance ${id} is missing`);
      continue;
    }
    assert(mesh.getVisibilityAt(id) && isInside(tolerance), `Instance ${id} is selected outside the frustum or hidden`);
    const distance = position.setFromMatrixPosition(matrix).distanceTo(camera.position);
    assert(Math.abs(distance - lodDistance) < tolerance || level === (distance < lodDistance ? 0 : 1), `Instance ${id} has a wrong level`);
  }
}

/** Reads the loose leaves of the index, for sources that have one. */
function getLooseCount(mesh: InstancedMesh2): number {
  const index = (mesh.bvh as unknown as { _index?: { looseCount?: number; slots?: { looseCount: number } } } | null)?._index;
  return index?.slots?.looseCount ?? index?.looseCount ?? 0;
}

function quantile(values: readonly number[], share: number): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted.length > 0 ? sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * share))] : NaN;
}

function mean(values: readonly number[]): number {
  return values.length > 0 ? values.reduce((sum, value) => sum + value, 0) / values.length : NaN;
}

/** Times in ms. Frames with a jump are `jump`, the others `calm`; `worst` is the larger of their 99th percentiles. */
interface Measurement {
  average: number;
  calm: number;
  jump: number;
  worst: number;
  max: number;
  /** Writing the matrices of a jump. */
  write: number;
  /** Writing the visibility after a jump. */
  show: number;
  /** Leaves outside the tree on average. */
  loose: number;
  /** Instances selected on average, to compare sources. */
  selected: number;
}

function setReach(mesh: InstancedMesh2, reach: Float32Array, positions: Float32Array, point: Vector3): number {
  const start = performance.now();
  for (let id = 0, l = reach.length; id < l; id++) {
    const x = positions[id * 2] - point.x, z = positions[id * 2 + 1] - point.z;
    const isVisible = x * x + z * z < reach[id] * reach[id];
    if (mesh.getVisibilityAt(id) !== isVisible) mesh.setVisibilityAt(id, isVisible);
  }
  return performance.now() - start;
}

function run(name: string, mode: Mode, frameCount: number): Measurement {
  const isStill = mode === 'still';
  const next = random(3);
  const pattern = patterns[name](next, isStill);
  const mesh = createMesh(pattern.count);
  const writes = new Writes(pattern.count, next);
  const camera = new PerspectiveCamera(50, 1 / 2, 0.1, 400);
  const point = new Vector3();
  const positions = new Float32Array(pattern.count * 2);
  const calm: number[] = [], jump: number[] = [], write: number[] = [], show: number[] = [], loose: number[] = [], selected: number[] = [];

  for (let frame = -1; frame < frameCount; frame++) {
    writes.count = 0;
    if (frame < 0 || !isStill) pattern.step(frame, writes);
    follow(frame, isStill || !name.startsWith('ring'), point);

    const { ids, matrices, count } = writes;
    const writeStart = performance.now();
    for (let i = 0; i < count; i++) mesh.setMatrixAt(ids[i], matrices[i]);
    const writeTime = performance.now() - writeStart;
    let showTime = 0;
    if (count > 0 && pattern.reach !== null) {
      for (let i = 0; i < count; i++) {
        positions[ids[i] * 2] = matrices[i].elements[12];
        positions[ids[i] * 2 + 1] = matrices[i].elements[14];
      }
      showTime = setReach(mesh, pattern.reach, positions, point);
    }

    if (frame < 0) {
      if (mode !== 'none') mesh.computeBVH({ margin: 0 });
      continue;
    }

    camera.position.set(point.x - 8, 4, point.z - 4.6);
    camera.lookAt(point.x + 20, 1, point.z + 11.5);
    camera.updateMatrixWorld();

    const start = performance.now();
    mesh.performFrustumCulling(camera);
    const time = performance.now() - start;

    if (frame % checkInterval === 0) verify(mesh, camera, mode !== 'none');
    if (frame < settling) continue;
    loose.push(getLooseCount(mesh));
    selected.push(mesh.count + (mesh.LODInfo?.objects[1].count ?? 0));
    if (count === 0) {
      calm.push(time);
      continue;
    }
    jump.push(time);
    write.push(writeTime);
    show.push(showTime);
  }

  mesh.dispose();
  return {
    average: mean([...calm, ...jump]), calm: quantile(calm, 0.5), jump: quantile(jump, 0.5),
    worst: Math.max(...[quantile(calm, 0.99), quantile(jump, 0.99)].filter((value) => !Number.isNaN(value))),
    max: Math.max(...calm, ...jump), write: quantile(write, 0.5), show: quantile(show, 0.5), loose: mean(loose), selected: mean(selected)
  };
}

const names = (process.env['MOVES_BENCH_PATTERNS'] ?? Object.keys(patterns).join(',')).split(',');
const modes = (process.env['MOVES_BENCH_MODES'] ?? 'bvh').split(',');
assert(names.every((name) => name in patterns), `MOVES_BENCH_PATTERNS lists ${Object.keys(patterns).join(', ')}`);
assert(modes.every((mode): mode is Mode => ['none', 'still', 'bvh'].includes(mode)), 'MOVES_BENCH_MODES lists none, still and/or bvh');

runtime.prepareInstancedRenderer(classicRenderer());

const results: Record<string, Measurement> = {};
for (const name of names) {
  for (const mode of modes) {
    if (mode === 'still' && !name.startsWith('ring')) continue;
    run(name, mode, warmup);
    const result = results[`${name}, ${mode}`] = run(name, mode, frames);
    console.info(`${`${name}, ${mode}`.padEnd(22)} ${Object.entries(result).map(([key, value]) => `${key} ${(value as number) >= 50 ? (value as number).toFixed(0) : (value as number).toFixed(3)}`).join('  ')}`);
  }
}

const three: unknown = JSON.parse(readFileSync(resolve('node_modules/three/package.json'), 'utf8'));
const output = resolve(process.env['MOVES_BENCH_OUTPUT'] ?? 'benchmarks/results/batch-moves.json');
mkdirSync(dirname(output), { recursive: true });
writeFileSync(output, `${JSON.stringify({
  context: {
    node: process.version, platform: process.platform, cpu: cpus()[0]?.model ?? 'unknown', three: (three as { version: string }).version,
    frames, warmup, source: sourceRoot
  },
  results
}, null, 2)}\n`);
console.info(`source: ${sourceRoot}; results: ${output}`);
