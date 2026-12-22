import type pino from "pino";

export interface TurnDetectionSession {
  /**
   * Required PCM16LE sample rate for `appendPcm16()`.
   * Callers are responsible for resampling before appending.
   */
  requiredSampleRate: number;

  connect(): Promise<void>;
  appendPcm16(pcm16le: Buffer): void;
  flush(): void;
  reset(): void;
  close(): void;
  /**
   * End the current utterance on silence alone, without waiting for an end-of-turn
   * model. Used for sound during a reply, where "stop" must not wait. Optional.
   */
  skipEndOfTurnCheck?(): void;

  on(event: "speech_started", handler: () => void): unknown;
  on(event: "speech_stopped", handler: () => void): unknown;
  on(event: "error", handler: (err: unknown) => void): unknown;
}

export interface TurnDetectionProvider {
  id: "openai" | "local" | (string & {});
  /**
   * `confirmMs` is how long sound must last before `speech_started` fires. Providers
   * without such a setting ignore it.
   */
  createSession(params: { logger: pino.Logger; confirmMs?: number }): TurnDetectionSession;
}
