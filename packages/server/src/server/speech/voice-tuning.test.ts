import { describe, expect, it } from "vitest";
import { readVoiceTuning, resolveTurnDetectionTuning } from "./voice-tuning.js";

describe("readVoiceTuning", () => {
  it("leaves everything at the defaults when nothing is set", () => {
    expect(readVoiceTuning({})).toEqual({
      vadThreshold: undefined,
      vadConfirmMs: undefined,
      vadSilenceMs: undefined,
      vadMinDbfs: undefined,
      bargeIn: "transcript",
      bargeInInterruptsAgent: false,
    });
  });

  it("reads each setting", () => {
    expect(
      readVoiceTuning({
        PASEO_VAD_THRESHOLD: "0.6",
        PASEO_VAD_CONFIRM_MS: "350",
        PASEO_VAD_SILENCE_MS: "1200",
        PASEO_VAD_MIN_DBFS: "-45",
        PASEO_BARGE_IN: "off",
        PASEO_BARGE_IN_INTERRUPT_AGENT: "1",
      }),
    ).toEqual({
      vadThreshold: 0.6,
      vadConfirmMs: 350,
      vadSilenceMs: 1200,
      vadMinDbfs: -45,
      bargeIn: "off",
      bargeInInterruptsAgent: true,
    });
  });

  it("ignores values that are out of range or not numbers", () => {
    const tuning = readVoiceTuning({
      PASEO_VAD_THRESHOLD: "2",
      PASEO_VAD_CONFIRM_MS: "soon",
      PASEO_VAD_SILENCE_MS: "-5",
      PASEO_VAD_MIN_DBFS: "10",
      PASEO_BARGE_IN: "sometimes",
    });
    expect(tuning.vadThreshold).toBeUndefined();
    expect(tuning.vadConfirmMs).toBeUndefined();
    expect(tuning.vadSilenceMs).toBeUndefined();
    expect(tuning.vadMinDbfs).toBeUndefined();
    expect(tuning.bargeIn).toBe("transcript");
  });
});

describe("resolveTurnDetectionTuning", () => {
  it("turns Smart Turn on with the default model under PASEO_HOME", () => {
    expect(resolveTurnDetectionTuning({ env: {}, persisted: undefined, paseoHome: "/h/" })).toEqual(
      {
        smartTurn: { modelPath: "/h/models/smart-turn/smart-turn-v3.2-cpu.onnx" },
      },
    );
  });

  it("reads config.json values, with the environment winning", () => {
    expect(
      resolveTurnDetectionTuning({
        env: { PASEO_VOICE_VAD_THRESHOLD: "0.8", PASEO_VAD_CONFIRM_MS: "400" },
        persisted: {
          threshold: 0.7,
          confirmMs: 350,
          silenceMs: 900,
          minDbfs: -45,
          smartTurnModel: "/m.onnx",
          smartTurnThreshold: 0.6,
          smartTurnMaxWaitMs: 2500,
        },
        paseoHome: "/h",
      }),
    ).toEqual({
      threshold: 0.8,
      confirmMs: 400,
      silenceMs: 900,
      minDbfs: -45,
      smartTurn: { modelPath: "/m.onnx", threshold: 0.6, maxWaitMs: 2500 },
    });
  });

  it("turns Smart Turn off from config or env", () => {
    expect(
      resolveTurnDetectionTuning({ env: {}, persisted: { smartTurn: false }, paseoHome: "/h" })
        .smartTurn,
    ).toBeNull();
    expect(
      resolveTurnDetectionTuning({
        env: { PASEO_VOICE_SMART_TURN: "0" },
        persisted: { smartTurn: true },
        paseoHome: "/h",
      }).smartTurn,
    ).toBeNull();
  });
});
