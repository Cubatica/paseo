import { EventEmitter } from "node:events";
import { fileURLToPath } from "node:url";

import { pcm16leToFloat32 } from "../../../audio.js";
import type { TurnDetectionSession } from "../../../turn-detection-provider.js";
import { loadSherpaOnnxNode } from "./sherpa-onnx-node-loader.js";
import { readVoiceTuning } from "../../../voice-tuning.js";
import { SMART_TURN_SAMPLES, type EndOfTurnPredictor } from "./smart-turn.js";

const DEFAULT_SAMPLE_RATE = 16000;
const DEFAULT_BUFFER_SIZE_SECONDS = 60;
// Upstream uses 0.5. Our fork defaults to 0.7: coffee machines, vacuums and washing
// machines score 0.5-0.7 on Silero, real speech scores well above.
const DEFAULT_SILERO_THRESHOLD = 0.7;
const DEFAULT_WINDOW_SIZE = 512;

// Silero internal durations — kept low so isDetected() tracks actual sound.
// Our own state machine handles speech confirmation and end-of-speech detection.
const SILERO_MIN_SILENCE_DURATION = 0.2;
const SILERO_MIN_SPEECH_DURATION = 0.1;

// Our boundary detection thresholds (in milliseconds).
const DEFAULT_CONFIRM_MS = 800;
const DEFAULT_SILENCE_MS = 1000;

// Smart Turn: after Silero's silence, an "incomplete" verdict holds the turn open until the
// silence reaches this length, then the turn ends anyway.
const DEFAULT_SMART_TURN_MAX_WAIT_MS = 3000;
const DEFAULT_SMART_TURN_THRESHOLD = 0.5;

// Silero judges the shape of a sound, not its level: after a reset it reports speech on
// the residue an echo canceller leaves behind (-64 dBFS and below on an iPhone speaker,
// where a talker sits at -10 to -30 dBFS). Windows quieter than this reach it as silence.
const DEFAULT_MIN_WINDOW_DBFS = -55;

// The model reports speech about 160 ms after it starts and for a while after it ends, so
// the sound behind a detection lies in the confirmation period plus this lead.
const DETECTION_LAG_MS = 320;
// A word as short as "Stop." fills about ten 32 ms windows. Key clicks and taps fill one
// window each, a few per second.
const MIN_LOUD_WINDOWS = 8;
const MIN_LOUD_SHARE = 0.25;

/** Whether the latest windows hold enough sound above the level gate to be speech. */
export function hasEnoughSound(recentLoud: readonly boolean[]): boolean {
  const loud = recentLoud.filter(Boolean).length;
  return loud >= Math.max(MIN_LOUD_WINDOWS, recentLoud.length * MIN_LOUD_SHARE);
}

/** Root-mean-square level of float samples in dB relative to full scale. */
export function windowLevelDbfs(samples: Float32Array): number {
  if (samples.length === 0) {
    return -Infinity;
  }
  let sumOfSquares = 0;
  for (const sample of samples) {
    sumOfSquares += sample * sample;
  }
  return 10 * Math.log10(sumOfSquares / samples.length);
}

interface SherpaVadHandle {
  acceptWaveform(samples: Float32Array): void;
  isDetected(): boolean;
  isEmpty(): boolean;
  flush(): void;
  reset(): void;
}

interface SherpaCircularBufferHandle {
  push(samples: Float32Array): void;
  get(startIndex: number, n: number, enableExternalBuffer?: boolean): Float32Array;
  pop(n: number): void;
  size(): number;
  head(): number;
  reset(): void;
}

interface SherpaVadModule {
  Vad: new (config: Record<string, unknown>, bufferSizeInSeconds: number) => SherpaVadHandle;
  CircularBuffer: new (capacity: number) => SherpaCircularBufferHandle;
}

export function resolveBundledSileroVadModelPath(): string {
  return fileURLToPath(new URL("./assets/silero_vad.onnx", import.meta.url));
}

export interface SherpaSileroVadSessionConfig {
  modelPath?: string;
  sampleRate?: number;
  threshold?: number;
  windowSize?: number;
  bufferSizeInSeconds?: number;
  confirmMs?: number;
  silenceMs?: number;
  loadNative?: () => Pick<ReturnType<typeof loadSherpaOnnxNode>, "Vad" | "CircularBuffer">;
  /** Windows below this level are fed to the detector as silence. */
  minWindowDbfs?: number;
  /**
   * End-of-turn model asked when silence starts. A turn ends on silence only if it says
   * "complete"; "incomplete" waits for more words until `maxWaitMs` of silence.
   */
  endOfTurn?: {
    predictor: EndOfTurnPredictor;
    threshold?: number;
    maxWaitMs?: number;
  } | null;
}

export interface EndOfTurnCheckEvent {
  probability: number | null;
  verdict: "complete" | "incomplete" | "error";
  latencyMs: number;
  /** Silence (ms) when the turn ended; null while the check result is only recorded. */
  endedAfterSilenceMs: number | null;
}

interface TurnCheck {
  id: number;
  verdict: "pending" | "complete" | "incomplete" | "error";
  probability: number | null;
  startedAt: number;
  latencyMs: number | null;
}

function resolveEndOfTurn(config: SherpaSileroVadSessionConfig["endOfTurn"]) {
  if (!config) return null;
  return {
    predictor: config.predictor,
    threshold: config.threshold ?? DEFAULT_SMART_TURN_THRESHOLD,
    maxWaitMs: config.maxWaitMs ?? DEFAULT_SMART_TURN_MAX_WAIT_MS,
  };
}

type VadPhase =
  | { state: "idle" }
  | { state: "confirming"; startedAt: number }
  | { state: "speaking" }
  | { state: "ending"; startedAt: number };

export class SherpaSileroVadSession extends EventEmitter implements TurnDetectionSession {
  public readonly requiredSampleRate: number;

  private readonly vad: SherpaVadHandle;
  private readonly inputBuffer: SherpaCircularBufferHandle;
  private readonly windowSize: number;
  private readonly msPerWindow: number;
  private readonly confirmMs: number;
  private readonly silenceMs: number;
  private readonly minWindowDbfs: number;
  private readonly silentWindow: Float32Array;
  /** Whether each of the latest windows was above the level gate, oldest first. */
  private recentLoud: boolean[] = [];
  private readonly recentLoudWindows: number;
  private connected = false;
  private phase: VadPhase = { state: "idle" };
  private windowTimestamp = 0;
  private readonly logger: {
    debug: (...args: unknown[]) => void;
    info?: (...args: unknown[]) => void;
  };
  private readonly endOfTurn: {
    predictor: EndOfTurnPredictor;
    threshold: number;
    maxWaitMs: number;
  } | null;
  /** The last 8 s of input audio, a ring buffer for the end-of-turn model. */
  private readonly history = new Float32Array(SMART_TURN_SAMPLES);
  private historyWrite = 0;
  private historyFilled = 0;
  private turnCheck: TurnCheck | null = null;
  /** Cleared for the current utterance by skipEndOfTurnCheck(); back on when it ends. */
  private endOfTurnForUtterance = true;
  private turnCheckSeq = 0;

  constructor(params: {
    logger: { debug: (...args: unknown[]) => void; info?: (...args: unknown[]) => void };
    config?: SherpaSileroVadSessionConfig;
    loadNative?: () => Pick<ReturnType<typeof loadSherpaOnnxNode>, "Vad" | "CircularBuffer">;
  }) {
    super();
    this.logger = params.logger;
    const config = params.config ?? {};
    // PASEO_VAD_* tuning fills in what the caller left unset.
    const tuning = readVoiceTuning();
    this.requiredSampleRate = config.sampleRate ?? DEFAULT_SAMPLE_RATE;
    this.windowSize = config.windowSize ?? DEFAULT_WINDOW_SIZE;
    this.msPerWindow = (this.windowSize / this.requiredSampleRate) * 1000;
    this.confirmMs = config.confirmMs ?? tuning.vadConfirmMs ?? DEFAULT_CONFIRM_MS;
    this.silenceMs = config.silenceMs ?? tuning.vadSilenceMs ?? DEFAULT_SILENCE_MS;
    this.minWindowDbfs = config.minWindowDbfs ?? tuning.vadMinDbfs ?? DEFAULT_MIN_WINDOW_DBFS;
    this.silentWindow = new Float32Array(this.windowSize);
    this.recentLoudWindows = Math.ceil((this.confirmMs + DETECTION_LAG_MS) / this.msPerWindow);

    const threshold = config.threshold ?? tuning.vadThreshold ?? DEFAULT_SILERO_THRESHOLD;
    this.endOfTurn = resolveEndOfTurn(config.endOfTurn);

    this.logger.debug(
      {
        threshold,
        sileroMinSilenceDuration: SILERO_MIN_SILENCE_DURATION,
        sileroMinSpeechDuration: SILERO_MIN_SPEECH_DURATION,
        confirmMs: this.confirmMs,
        silenceMs: this.silenceMs,
        minWindowDbfs: this.minWindowDbfs,
        smartTurn: this.endOfTurn
          ? { threshold: this.endOfTurn.threshold, maxWaitMs: this.endOfTurn.maxWaitMs }
          : null,
        windowSize: this.windowSize,
        msPerWindow: this.msPerWindow,
        sampleRate: this.requiredSampleRate,
      },
      "[VAD] Initializing Silero VAD session",
    );

    const sherpa = (
      config.loadNative ??
      params.loadNative ??
      loadSherpaOnnxNode
    )() as unknown as SherpaVadModule;
    this.vad = new sherpa.Vad(
      {
        sileroVad: {
          model: config.modelPath ?? resolveBundledSileroVadModelPath(),
          threshold,
          minSilenceDuration: SILERO_MIN_SILENCE_DURATION,
          minSpeechDuration: SILERO_MIN_SPEECH_DURATION,
          windowSize: this.windowSize,
        },
        sampleRate: this.requiredSampleRate,
        numThreads: 1,
        provider: "cpu",
        debug: 0,
      },
      config.bufferSizeInSeconds ?? DEFAULT_BUFFER_SIZE_SECONDS,
    );
    this.inputBuffer = new sherpa.CircularBuffer(
      (config.bufferSizeInSeconds ?? DEFAULT_BUFFER_SIZE_SECONDS) * this.requiredSampleRate,
    );
  }

  async connect(): Promise<void> {
    this.connected = true;
  }

  appendPcm16(pcm16le: Buffer): void {
    if (!this.connected) {
      this.emit("error", new Error("Turn detection session not connected"));
      return;
    }
    if (pcm16le.length === 0) {
      return;
    }

    try {
      const samples = pcm16leToFloat32(pcm16le, 1);
      this.inputBuffer.push(samples);
      let windowsProcessed = 0;
      while (this.inputBuffer.size() > this.windowSize) {
        const window = this.inputBuffer.get(this.inputBuffer.head(), this.windowSize, false);
        this.inputBuffer.pop(this.windowSize);
        if (this.endOfTurn) this.remember(window);
        const loud = windowLevelDbfs(window) >= this.minWindowDbfs;
        this.vad.acceptWaveform(loud ? window : this.silentWindow);
        this.windowTimestamp += this.msPerWindow;
        windowsProcessed++;
        this.stepStateMachine(loud);
      }
    } catch (error) {
      this.emit("error", error instanceof Error ? error : new Error(String(error)));
    }
  }

  flush(): void {
    if (!this.connected) {
      return;
    }

    try {
      this.logger.debug({ phase: this.phase.state }, "[VAD] Flushing remaining audio");
      this.vad.flush();
      this.stepStateMachine();
      if (this.phase.state === "speaking" || this.phase.state === "ending") {
        this.logger.debug("[VAD] Forcing speech_stopped after flush");
        this.phase = { state: "idle" };
        this.turnCheck = null;
        this.endOfTurnForUtterance = true;
        this.emit("speech_stopped");
      } else if (this.phase.state === "confirming") {
        this.logger.debug("[VAD] Discarding unconfirmed speech on flush");
        this.phase = { state: "idle" };
      }
    } catch (error) {
      this.emit("error", error instanceof Error ? error : new Error(String(error)));
    }
  }

  reset(): void {
    try {
      this.vad.reset();
      this.inputBuffer.reset();
    } catch {
      // ignore native cleanup failures
    } finally {
      this.phase = { state: "idle" };
      this.turnCheck = null;
      this.endOfTurnForUtterance = true;
      this.historyFilled = 0;
      this.historyWrite = 0;
    }
  }

  private remember(window: Float32Array): void {
    const size = this.history.length;
    let offset = 0;
    while (offset < window.length) {
      const n = Math.min(window.length - offset, size - this.historyWrite);
      this.history.set(window.subarray(offset, offset + n), this.historyWrite);
      this.historyWrite = (this.historyWrite + n) % size;
      offset += n;
    }
    this.historyFilled = Math.min(size, this.historyFilled + window.length);
  }

  private snapshotHistory(): Float32Array {
    const out = new Float32Array(this.historyFilled);
    const size = this.history.length;
    const start = (this.historyWrite - this.historyFilled + size) % size;
    const firstPart = Math.min(this.historyFilled, size - start);
    out.set(this.history.subarray(start, start + firstPart), 0);
    out.set(this.history.subarray(0, this.historyFilled - firstPart), firstPart);
    return out;
  }

  skipEndOfTurnCheck(): void {
    this.endOfTurnForUtterance = false;
    this.turnCheck = null;
  }

  /** Silence has started: ask the end-of-turn model about the audio so far. */
  private startTurnCheck(now: number): void {
    if (!this.endOfTurn || !this.endOfTurnForUtterance) return;
    const id = ++this.turnCheckSeq;
    const check: TurnCheck = {
      id,
      verdict: "pending",
      probability: null,
      startedAt: now,
      latencyMs: null,
    };
    this.turnCheck = check;
    const { predictor, threshold } = this.endOfTurn;
    const audio = this.snapshotHistory();
    const started = performance.now();
    void (async () => {
      try {
        const probability = await predictor.predict(audio);
        check.latencyMs = performance.now() - started;
        check.probability = probability;
        check.verdict = probability >= threshold ? "complete" : "incomplete";
        this.logger.debug(
          { probability, verdict: check.verdict, latencyMs: Math.round(check.latencyMs) },
          "[VAD] Smart Turn verdict",
        );
      } catch (error) {
        check.latencyMs = performance.now() - started;
        check.verdict = "error";
        this.logger.debug({ err: error }, "[VAD] Smart Turn failed, ending on silence");
      }
    })();
  }

  /** Whether an utterance in silence for `elapsed` ms should end now. */
  private shouldEndTurn(elapsed: number): boolean {
    if (elapsed < this.silenceMs) return false;
    const check = this.turnCheck;
    if (!this.endOfTurn || !check) return true;
    const capped = elapsed >= Math.max(this.silenceMs, this.endOfTurn.maxWaitMs);
    if (check.verdict === "complete" || check.verdict === "error" || capped) {
      const event: EndOfTurnCheckEvent = {
        probability: check.probability,
        verdict: check.verdict === "pending" ? "error" : check.verdict,
        latencyMs: Math.round(check.latencyMs ?? -1),
        endedAfterSilenceMs: Math.round(elapsed),
      };
      const fields = { ...event, pending: check.verdict === "pending" };
      if (this.logger.info) this.logger.info(fields, "[VAD] Smart Turn: turn ended");
      else this.logger.debug(fields, "[VAD] Smart Turn: turn ended");
      this.emit("end_of_turn", event);
      return true;
    }
    // "incomplete" (or no answer yet): keep listening for the rest of the sentence.
    return false;
  }

  close(): void {
    this.reset();
    this.connected = false;
    this.windowTimestamp = 0;
  }

  private stepStateMachine(loud = false): void {
    this.recentLoud.push(loud);
    if (this.recentLoud.length > this.recentLoudWindows) {
      this.recentLoud.shift();
    }
    const detected = this.vad.isDetected();
    const now = this.windowTimestamp;

    switch (this.phase.state) {
      case "idle": {
        if (detected) {
          this.logger.debug({ now }, "[VAD] idle → confirming (detection started)");
          this.phase = { state: "confirming", startedAt: now };
        }
        break;
      }

      case "confirming": {
        if (!detected) {
          const elapsed = now - this.phase.startedAt;
          this.logger.debug(
            { elapsed, confirmMs: this.confirmMs },
            "[VAD] confirming → idle (detection dropped before confirmation)",
          );
          this.phase = { state: "idle" };
          break;
        }
        const elapsed = now - this.phase.startedAt;
        if (elapsed >= this.confirmMs && !hasEnoughSound(this.recentLoud)) {
          // Sparse bursts (key clicks, taps) keep the model on between them. Keep waiting
          // until enough of the recent audio is sound.
          this.phase = { state: "confirming", startedAt: now };
          break;
        }
        if (elapsed >= this.confirmMs) {
          this.logger.debug(
            { elapsed, confirmMs: this.confirmMs },
            "[VAD] confirming → speaking (speech confirmed)",
          );
          this.phase = { state: "speaking" };
          this.emit("speech_started");
        }
        break;
      }

      case "speaking": {
        if (!detected) {
          this.logger.debug({ now }, "[VAD] speaking → ending (silence started)");
          this.phase = { state: "ending", startedAt: now };
          this.startTurnCheck(now);
        }
        break;
      }

      case "ending": {
        if (detected) {
          this.logger.debug(
            { elapsed: now - this.phase.startedAt },
            "[VAD] ending → speaking (speech resumed)",
          );
          this.phase = { state: "speaking" };
          this.turnCheck = null;
          break;
        }
        const elapsed = now - this.phase.startedAt;
        if (this.shouldEndTurn(elapsed)) {
          this.logger.debug(
            { elapsed, silenceMs: this.silenceMs },
            "[VAD] ending → idle (speech stopped)",
          );
          this.phase = { state: "idle" };
          this.turnCheck = null;
          this.endOfTurnForUtterance = true;
          this.emit("speech_stopped");
        }
        break;
      }
    }
  }
}
