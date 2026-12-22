import { describe, expect, test } from "vitest";

import { SherpaSileroVadSession } from "./silero-vad-session.js";
import type { EndOfTurnPredictor } from "./smart-turn.js";

import { hasEnoughSound, windowLevelDbfs } from "./silero-vad-session.js";

function tone(amplitude: number): Float32Array {
  return Float32Array.from({ length: 512 }, (_, i) => amplitude * Math.sin((2 * Math.PI * i) / 32));
}

describe("windowLevelDbfs", () => {
  test("measures a full-scale sine at about -3 dBFS", () => {
    expect(windowLevelDbfs(tone(1))).toBeCloseTo(-3.01, 1);
  });

  test("puts a talker's level above the detector's gate and echo residue below it", () => {
    // Measured on an iPhone speakerphone: speech -10 to -30 dBFS, echo residue -64 dBFS and below.
    expect(windowLevelDbfs(tone(0.05))).toBeGreaterThan(-55);
    expect(windowLevelDbfs(tone(0.0008))).toBeLessThan(-55);
  });

  test("treats digital silence and an empty window as infinitely quiet", () => {
    expect(windowLevelDbfs(new Float32Array(512))).toBe(-Infinity);
    expect(windowLevelDbfs(new Float32Array(0))).toBe(-Infinity);
  });
});

const windows = (pattern: string) => [...pattern].map((c) => c === "x");

describe("hasEnoughSound", () => {
  test("accepts a 0.3 s word followed by silence", () => {
    expect(hasEnoughSound(windows("......xxxxxxxxxx.........."))).toBe(true);
  });

  test("rejects key clicks, one loud window every 170 ms", () => {
    expect(hasEnoughSound(windows("x....x.....x....x.....x..."))).toBe(false);
  });

  test("asks for more sound over a longer confirmation period", () => {
    const eightLoud = "xxxxxxxx";
    expect(hasEnoughSound(windows(eightLoud.padEnd(21, ".")))).toBe(true);
    expect(hasEnoughSound(windows(eightLoud.padEnd(35, ".")))).toBe(false);
  });
});

// A fake Silero: a window counts as speech when its first sample is non-zero.
function fakeNative() {
  class Vad {
    private last = false;
    acceptWaveform(samples: Float32Array) {
      this.last = samples[0] !== 0;
    }
    isDetected() {
      return this.last;
    }
    isEmpty() {
      return true;
    }
    flush() {}
    reset() {
      this.last = false;
    }
  }
  class CircularBuffer {
    private data: number[] = [];
    private popped = 0;
    push(samples: Float32Array) {
      this.data.push(...samples);
    }
    get(start: number, n: number) {
      const from = start - this.popped;
      return Float32Array.from(this.data.slice(from, from + n));
    }
    pop(n: number) {
      this.data.splice(0, n);
      this.popped += n;
    }
    size() {
      return this.data.length;
    }
    head() {
      return this.popped;
    }
    reset() {
      this.data = [];
      this.popped = 0;
    }
  }
  return { Vad, CircularBuffer } as never;
}

const silentLogger = {
  debug() {},
  info(this: unknown) {
    if (this !== silentLogger) throw new Error("logger called unbound");
  },
};

function feed(session: SherpaSileroVadSession, ms: number, loud: boolean) {
  const samples = Math.round((16000 * ms) / 1000);
  const pcm = Buffer.alloc(samples * 2);
  if (loud) for (let i = 0; i < samples; i++) pcm.writeInt16LE(8000, i * 2);
  for (let off = 0; off < pcm.length; off += 640) session.appendPcm16(pcm.subarray(off, off + 640));
}

async function run(probability: number, script: Array<[number, boolean]>, skip = false) {
  const predictor: EndOfTurnPredictor = { predict: async () => probability };
  const session = new SherpaSileroVadSession({
    logger: silentLogger,
    config: {
      loadNative: fakeNative,
      confirmMs: 100,
      silenceMs: 1000,
      minWindowDbfs: -60,
      endOfTurn: { predictor, maxWaitMs: 3000 },
    },
  });
  await session.connect();
  const events: string[] = [];
  let at = 0;
  session.on("speech_started", () => {
    events.push(`start@${at}`);
    if (skip) session.skipEndOfTurnCheck();
  });
  session.on("speech_stopped", () => events.push(`stop@${at}`));
  for (const [ms, loud] of script) {
    // Feed in 100 ms steps and let the model's promise settle between them.
    for (let done = 0; done < ms; done += 100) {
      feed(session, 100, loud);
      at += 100;
      await new Promise((resolve) => setImmediate(resolve));
    }
  }
  return events;
}

describe("Smart Turn gate", () => {
  test("a complete turn ends after the normal silence", async () => {
    const events = await run(0.9, [
      [1000, true],
      [1500, false],
    ]);
    expect(events).toEqual(["start@200", "stop@2000"]);
  });

  test("an incomplete turn waits through a pause and keeps the rest of the sentence", async () => {
    const events = await run(0.1, [
      [1000, true],
      [2000, false],
      [800, true],
      [1500, false],
    ]);
    // No stop during the 2 s pause; the turn carries on when speech resumes.
    expect(events.filter((e) => e.startsWith("stop"))).toHaveLength(0);
    expect(events).toEqual(["start@200"]);
  });

  test("sound during a reply skips the model, so a short stop ends on silence", async () => {
    const events = await run(
      0.1,
      [
        [500, true],
        [1500, false],
      ],
      true,
    );
    expect(events).toEqual(["start@200", "stop@1500"]);
  });

  test("an incomplete turn still ends at the cap", async () => {
    const events = await run(0.1, [
      [1000, true],
      [3500, false],
    ]);
    expect(events).toEqual(["start@200", "stop@4000"]);
  });
});
