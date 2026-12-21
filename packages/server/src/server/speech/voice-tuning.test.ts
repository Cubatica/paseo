import { describe, expect, it } from "vitest";
import { readVoiceTuning } from "./voice-tuning.js";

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
