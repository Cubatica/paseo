/**
 * Voice mode tuning read from the environment. Unset or invalid values fall back to the
 * built-in defaults, so a daemon without these variables behaves exactly as before.
 *
 * - PASEO_VAD_THRESHOLD: Silero speech probability threshold (0-1, default 0.5).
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
    vadThreshold: readNumber(env, "PASEO_VAD_THRESHOLD", (v) => v > 0 && v < 1),
    vadConfirmMs: readNumber(env, "PASEO_VAD_CONFIRM_MS", (v) => v >= 0 && v <= 10_000),
    vadSilenceMs: readNumber(env, "PASEO_VAD_SILENCE_MS", (v) => v > 0 && v <= 10_000),
    vadMinDbfs: readNumber(env, "PASEO_VAD_MIN_DBFS", (v) => v <= 0 && v >= -120),
    bargeIn: bargeIn === "off" || bargeIn === "0" || bargeIn === "false" ? "off" : "transcript",
    bargeInInterruptsAgent: env.PASEO_BARGE_IN_INTERRUPT_AGENT?.trim() === "1",
  };
}
