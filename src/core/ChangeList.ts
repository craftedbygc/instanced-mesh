/** IDs changed since the last `clear`, each listed once. */
export class ChangeList {
  public readonly ids: Uint32Array;
  /** 1 for every listed ID. */
  public readonly flags: Uint8Array;
  public count = 0;

  public constructor(capacity: number) {
    this.ids = new Uint32Array(capacity);
    this.flags = new Uint8Array(capacity);
  }

  public mark(id: number): void {
    const flags = this.flags;

    if (flags[id] !== 0) return;

    flags[id] = 1;
    this.ids[this.count++] = id;
  }

  public clear(): void {
    const ids = this.ids;
    const flags = this.flags;
    const count = this.count;

    this.count = 0;

    if (count > flags.length >> 3) {
      flags.fill(0);
      return;
    }

    for (let i = 0; i < count; i++) {
      flags[ids[i]] = 0;
    }
  }
}
