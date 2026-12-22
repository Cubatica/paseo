/**
 * Smart Turn v3 end-of-turn model (pipecat-ai/smart-turn, BSD-2-Clause).
 *
 * The model reads the last 8 s of a speaker's audio and says whether they have finished
 * their turn ("complete") or paused mid-thought ("incomplete"). It works on the sound,
 * not a transcript, so it runs as soon as the detector hears silence.
 *
 * Input: Whisper log-mel features (80 mel bins x 800 frames of 10 ms) for 8 s of 16 kHz
 * audio, left-padded with zeros. Output: the probability that the turn is complete.
 * The feature code below matches transformers' WhisperFeatureExtractor(chunk_length=8)
 * with do_normalize=True, which is what the model was trained on.
 */
import { createRequire } from "node:module";
import { stat } from "node:fs/promises";

export const SMART_TURN_SAMPLE_RATE = 16000;
export const SMART_TURN_SECONDS = 8;
export const SMART_TURN_SAMPLES = SMART_TURN_SAMPLE_RATE * SMART_TURN_SECONDS;

const N_FFT = 400;
const HOP = 160;
const N_MELS = 80;
const N_BINS = N_FFT / 2 + 1;
const N_FRAMES = SMART_TURN_SAMPLES / HOP; // 800 after dropping the last frame

// ---------- mel filter bank (slaney scale + slaney norm, as in Whisper) ----------

function hzToMelSlaney(hz: number): number {
  const fSp = 200 / 3;
  const minLogHz = 1000;
  const minLogMel = minLogHz / fSp;
  const logStep = 27 / Math.log(6.4);
  return hz >= minLogHz ? minLogMel + Math.log(hz / minLogHz) * logStep : hz / fSp;
}

function melToHzSlaney(mel: number): number {
  const fSp = 200 / 3;
  const minLogHz = 1000;
  const minLogMel = minLogHz / fSp;
  const logStep = Math.log(6.4) / 27;
  return mel >= minLogMel ? minLogHz * Math.exp(logStep * (mel - minLogMel)) : mel * fSp;
}

/** Filters laid out [mel][bin]. */
function buildMelFilters(): Float64Array[] {
  const fftFreqs = Array.from(
    { length: N_BINS },
    (_, i) => (i * (SMART_TURN_SAMPLE_RATE / 2)) / (N_BINS - 1),
  );
  const melMin = hzToMelSlaney(0);
  const melMax = hzToMelSlaney(SMART_TURN_SAMPLE_RATE / 2);
  const filterFreqs = Array.from({ length: N_MELS + 2 }, (_, i) =>
    melToHzSlaney(melMin + ((melMax - melMin) * i) / (N_MELS + 1)),
  );
  const filters: Float64Array[] = [];
  for (let m = 0; m < N_MELS; m++) {
    const row = new Float64Array(N_BINS);
    const lower = filterFreqs[m]!;
    const center = filterFreqs[m + 1]!;
    const upper = filterFreqs[m + 2]!;
    const enorm = 2 / (upper - lower);
    for (let b = 0; b < N_BINS; b++) {
      const f = fftFreqs[b]!;
      const down = (f - lower) / (center - lower);
      const up = (upper - f) / (upper - center);
      row[b] = Math.max(0, Math.min(down, up)) * enorm;
    }
    filters.push(row);
  }
  return filters;
}

// ---------- mixed-radix FFT for n = 400 (2^4 * 5^2) ----------

function factorize(n: number): number[] {
  const factors: number[] = [];
  for (const p of [4, 2, 3, 5]) {
    while (n % p === 0) {
      factors.push(p);
      n /= p;
    }
  }
  if (n > 1) factors.push(n);
  return factors;
}

class Fft {
  private readonly cos: Float64Array;
  private readonly sin: Float64Array;
  private readonly factors: number[];
  private readonly n: number;

  constructor(n: number) {
    this.n = n;
    this.cos = new Float64Array(n);
    this.sin = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      this.cos[i] = Math.cos((2 * Math.PI * i) / n);
      this.sin[i] = -Math.sin((2 * Math.PI * i) / n);
    }
    this.factors = factorize(n);
  }

  /** In: real input of length n. Out: power spectrum |X[k]|^2 for k = 0..n/2. */
  powerSpectrum(input: Float64Array, out: Float64Array): void {
    const re = new Float64Array(this.n);
    const im = new Float64Array(this.n);
    this.transform(input, null, 0, 1, this.n, 0, re, im);
    for (let k = 0; k < out.length; k++) {
      out[k] = re[k]! * re[k]! + im[k]! * im[k]!;
    }
  }

  private transform(
    inRe: Float64Array,
    inIm: Float64Array | null,
    offset: number,
    stride: number,
    n: number,
    factorIndex: number,
    outRe: Float64Array,
    outIm: Float64Array,
  ): void {
    if (n === 1) {
      outRe[0] = inRe[offset]!;
      outIm[0] = inIm ? inIm[offset]! : 0;
      return;
    }
    const p = this.factors[factorIndex]!;
    const m = n / p;
    // Sub-transforms of the p decimated sequences.
    const subRe: Float64Array[] = [];
    const subIm: Float64Array[] = [];
    for (let r = 0; r < p; r++) {
      const sr = new Float64Array(m);
      const si = new Float64Array(m);
      this.transform(inRe, inIm, offset + r * stride, stride * p, m, factorIndex + 1, sr, si);
      subRe.push(sr);
      subIm.push(si);
    }
    // Combine: X[k] = sum_r W_n^{r k} * Sub_r[k mod m]
    const twiddleStep = this.n / n;
    for (let k = 0; k < n; k++) {
      const km = k % m;
      let accRe = 0;
      let accIm = 0;
      for (let r = 0; r < p; r++) {
        const idx = ((r * k) % n) * twiddleStep;
        const c = this.cos[idx]!;
        const s = this.sin[idx]!;
        const xr = subRe[r]![km]!;
        const xi = subIm[r]![km]!;
        accRe += xr * c - xi * s;
        accIm += xr * s + xi * c;
      }
      outRe[k] = accRe;
      outIm[k] = accIm;
    }
  }
}

let melFilters: Float64Array[] | null = null;
let fft: Fft | null = null;
let hann: Float64Array | null = null;

/**
 * Whisper log-mel features for the last 8 s of `samples` (16 kHz floats), left-padded with
 * zeros. Returns 80 x 800 values, row-major by mel bin.
 */
export function smartTurnFeatures(samples: Float32Array): Float32Array {
  melFilters ??= buildMelFilters();
  fft ??= new Fft(N_FFT);
  if (!hann) {
    hann = new Float64Array(N_FFT);
    for (let i = 0; i < N_FFT; i++) hann[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N_FFT);
  }

  // Last 8 s, zeros in front.
  const audio = new Float64Array(SMART_TURN_SAMPLES);
  const take = Math.min(samples.length, SMART_TURN_SAMPLES);
  const src = samples.subarray(samples.length - take);
  audio.set(src, SMART_TURN_SAMPLES - take);

  // Zero mean, unit variance over the whole 8 s.
  let mean = 0;
  for (let i = 0; i < audio.length; i++) mean += audio[i]!;
  mean /= audio.length;
  let variance = 0;
  for (let i = 0; i < audio.length; i++) variance += (audio[i]! - mean) ** 2;
  variance /= audio.length;
  const scale = 1 / Math.sqrt(variance + 1e-7);
  for (let i = 0; i < audio.length; i++) audio[i] = (audio[i]! - mean) * scale;

  // Centered frames with reflect padding of n_fft / 2 on both sides.
  const pad = N_FFT / 2;
  const padded = new Float64Array(audio.length + 2 * pad);
  padded.set(audio, pad);
  for (let i = 0; i < pad; i++) {
    padded[pad - 1 - i] = audio[i + 1]!;
    padded[pad + audio.length + i] = audio[audio.length - 2 - i]!;
  }

  const logMel = new Float32Array(N_MELS * N_FRAMES);
  const frame = new Float64Array(N_FFT);
  const power = new Float64Array(N_BINS);
  let maxValue = -Infinity;
  for (let t = 0; t < N_FRAMES; t++) {
    const start = t * HOP;
    for (let i = 0; i < N_FFT; i++) frame[i] = padded[start + i]! * hann[i]!;
    fft.powerSpectrum(frame, power);
    for (let m = 0; m < N_MELS; m++) {
      const filter = melFilters[m]!;
      let energy = 0;
      for (let b = 0; b < N_BINS; b++) energy += filter[b]! * power[b]!;
      const value = Math.log10(Math.max(energy, 1e-10));
      logMel[m * N_FRAMES + t] = value;
      if (value > maxValue) maxValue = value;
    }
  }
  const floor = maxValue - 8;
  for (let i = 0; i < logMel.length; i++) logMel[i] = (Math.max(logMel[i]!, floor) + 4) / 4;
  return logMel;
}

// ---------- model ----------

interface OrtTensorCtor {
  new (type: "float32", data: Float32Array, dims: number[]): unknown;
}
interface OrtSession {
  inputNames: readonly string[];
  outputNames: readonly string[];
  run(feeds: Record<string, unknown>): Promise<Record<string, { data: ArrayLike<number> }>>;
}
interface OrtModule {
  Tensor: OrtTensorCtor;
  InferenceSession: {
    create(path: string, options?: Record<string, unknown>): Promise<OrtSession>;
  };
}

export interface EndOfTurnPredictor {
  /** Probability (0-1) that the speaker has finished, for 16 kHz float audio. */
  predict(samples: Float32Array): Promise<number>;
}

export class SmartTurnModel implements EndOfTurnPredictor {
  private readonly ort: OrtModule;
  private readonly session: OrtSession;

  private constructor(ort: OrtModule, session: OrtSession) {
    this.ort = ort;
    this.session = session;
  }

  /** Loads the model; null when the file or onnxruntime-node is missing. */
  static async load(modelPath: string): Promise<SmartTurnModel | null> {
    const file = await stat(modelPath).catch(() => null);
    if (!file?.isFile()) {
      return null;
    }
    const require = createRequire(import.meta.url);
    let ort: OrtModule;
    try {
      ort = require("onnxruntime-node") as OrtModule;
    } catch {
      return null;
    }
    const session = await ort.InferenceSession.create(modelPath, {
      executionMode: "sequential",
      graphOptimizationLevel: "all",
      intraOpNumThreads: 2,
      interOpNumThreads: 1,
    });
    return new SmartTurnModel(ort, session);
  }

  async predict(samples: Float32Array): Promise<number> {
    const features = smartTurnFeatures(samples);
    const input = new this.ort.Tensor("float32", features, [1, N_MELS, N_FRAMES]);
    const output = await this.session.run({ [this.session.inputNames[0]!]: input });
    const value = output[this.session.outputNames[0]!]!.data[0]!;
    return Number(value);
  }
}

const modelCache = new Map<string, Promise<SmartTurnModel | null>>();

/** One model per path per process; a failed load is retried on the next call. */
export function loadSmartTurnModel(modelPath: string): Promise<SmartTurnModel | null> {
  let pending = modelCache.get(modelPath);
  if (!pending) {
    pending = SmartTurnModel.load(modelPath).catch((error: unknown) => {
      modelCache.delete(modelPath);
      throw error;
    });
    modelCache.set(modelPath, pending);
  }
  return pending;
}
