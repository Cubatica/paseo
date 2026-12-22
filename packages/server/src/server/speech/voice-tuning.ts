/**
 * Voice mode tuning read from the environment. Unset or invalid values fall back to the
 * built-in defaults, so a daemon without these variables behaves exactly as before.
 *
 * - PASEO_VAD_THRESHOLD (or PASEO_VOICE_VAD_THRESHOLD): Silero speech probability
 *   threshold (0-1, default 0.7 on this fork).
 * - PASEO_VAD_CONFIRM_MS: how long sound must last before it counts as speech.
 * - PASEO_VAD_SILENCE_MS: how long silence must last before an utterance ends.
 * - PASEO_VAD_MIN_DBFS: windows quieter than this reach the detector as silence.
 * - PASEO_BARGE_IN: "transcript" (default) stops a reply once a transcript has the
 *   user's words; "off" never stops a reply, the words wait until it has finished.
 * - PASEO_BARGE_IN_INTERRUPT_AGENT=1: a barge-in also cancels the agent's run. By
 *   default it stops the audio only and the words reach the agent as a queued follow-up.
 */
export type BargeInMode = "transcript" | "off";

export interface VoiceTuning {
  vadThreshold?: number;
  vadConfirmMs?: number;
  vadSilenceMs?: number;
  vadMinDbfs?: number;
  bargeIn: BargeInMode;
  bargeInInterruptsAgent: boolean;
}

type Env = Record<string, string | undefined>;

function readNumber(env: Env, name: string, valid: (value: number) => boolean): number | undefined {
  const raw = env[name]?.trim();
  if (!raw) return undefined;
  const value = Number(raw);
  return Number.isFinite(value) && valid(value) ? value : undefined;
}

export function readVoiceTuning(env: Env = process.env): VoiceTuning {
  const bargeIn = env.PASEO_BARGE_IN?.trim().toLowerCase();
  return {
    vadThreshold:
      readNumber(env, "PASEO_VOICE_VAD_THRESHOLD", (v) => v > 0 && v < 1) ??
      readNumber(env, "PASEO_VAD_THRESHOLD", (v) => v > 0 && v < 1),
    vadConfirmMs: readNumber(env, "PASEO_VAD_CONFIRM_MS", (v) => v >= 0 && v <= 10_000),
    vadSilenceMs: readNumber(env, "PASEO_VAD_SILENCE_MS", (v) => v > 0 && v <= 10_000),
    vadMinDbfs: readNumber(env, "PASEO_VAD_MIN_DBFS", (v) => v <= 0 && v >= -120),
    bargeIn: bargeIn === "off" || bargeIn === "0" || bargeIn === "false" ? "off" : "transcript",
    bargeInInterruptsAgent: env.PASEO_BARGE_IN_INTERRUPT_AGENT?.trim() === "1",
  };
}

/**
 * Turn detection settings handed to the local speech worker. Environment variables win
 * over `features.voiceMode.turnDetection` in config.json; unset fields keep the defaults.
 */
export interface TurnDetectionTuning {
  threshold?: number;
  confirmMs?: number;
  silenceMs?: number;
  minDbfs?: number;
  /** Smart Turn end-of-turn model; null or absent = end utterances on silence alone. */
  smartTurn?: SmartTurnTuning | null;
}

export interface SmartTurnTuning {
  modelPath: string;
  threshold?: number;
  maxWaitMs?: number;
}

export interface PersistedTurnDetection {
  threshold?: number;
  confirmMs?: number;
  silenceMs?: number;
  minDbfs?: number;
  smartTurn?: boolean;
  smartTurnModel?: string;
  smartTurnThreshold?: number;
  smartTurnMaxWaitMs?: number;
}

export const DEFAULT_SMART_TURN_MODEL_RELATIVE = "models/smart-turn/smart-turn-v3.2-cpu.onnx";

function readFlag(env: Env, name: string): boolean | undefined {
  const raw = env[name]?.trim().toLowerCase();
  if (!raw) return undefined;
  if (["0", "false", "off", "no"].includes(raw)) return false;
  if (["1", "true", "on", "yes"].includes(raw)) return true;
  return undefined;
}

function resolveSmartTurn(
  env: Env,
  persisted: PersistedTurnDetection | undefined,
  paseoHome: string,
): SmartTurnTuning | null {
  if (!(readFlag(env, "PASEO_VOICE_SMART_TURN") ?? persisted?.smartTurn ?? true)) {
    return null;
  }
  const modelPath =
    env.PASEO_VOICE_SMART_TURN_MODEL?.trim() ||
    persisted?.smartTurnModel ||
    `${paseoHome.replace(/\/+$/, "")}/${DEFAULT_SMART_TURN_MODEL_RELATIVE}`;
  const threshold =
    readNumber(env, "PASEO_VOICE_SMART_TURN_THRESHOLD", (v) => v > 0 && v < 1) ??
    persisted?.smartTurnThreshold;
  const maxWaitMs =
    readNumber(env, "PASEO_VOICE_SMART_TURN_MAX_WAIT_MS", (v) => v >= 0 && v <= 30_000) ??
    persisted?.smartTurnMaxWaitMs;
  return {
    modelPath,
    ...(threshold === undefined ? {} : { threshold }),
    ...(maxWaitMs === undefined ? {} : { maxWaitMs }),
  };
}

export function resolveTurnDetectionTuning(params: {
  env: Env;
  persisted: PersistedTurnDetection | undefined;
  paseoHome: string;
}): TurnDetectionTuning {
  const { env, persisted } = params;
  const tuning = readVoiceTuning(env);
  const values: Omit<TurnDetectionTuning, "smartTurn"> = {
    threshold: tuning.vadThreshold ?? persisted?.threshold,
    confirmMs: tuning.vadConfirmMs ?? persisted?.confirmMs,
    silenceMs: tuning.vadSilenceMs ?? persisted?.silenceMs,
    minDbfs: tuning.vadMinDbfs ?? persisted?.minDbfs,
  };
  const result: TurnDetectionTuning = {
    smartTurn: resolveSmartTurn(env, persisted, params.paseoHome),
  };
  for (const [key, value] of Object.entries(values) as [
    keyof typeof values,
    number | undefined,
  ][]) {
    if (value !== undefined) result[key] = value;
  }
  return result;
}
