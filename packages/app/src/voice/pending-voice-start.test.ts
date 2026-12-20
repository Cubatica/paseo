import { beforeEach, describe, expect, it } from "vitest";
import {
  PENDING_VOICE_START_TTL_MS,
  canStartPendingVoice,
  isVoiceStartRequested,
  usePendingVoiceStartStore,
} from "./pending-voice-start";

const target = { serverId: "srv_a", agentId: "agent_1" };

describe("pending voice start", () => {
  beforeEach(() => {
    usePendingVoiceStartStore.setState({ pending: null });
  });

  it("is consumed once by the requested agent", () => {
    const store = usePendingVoiceStartStore.getState();
    store.request(target, 1_000);

    expect(store.consume(target, 1_500)).toBe(true);
    expect(store.consume(target, 1_600)).toBe(false);
    expect(usePendingVoiceStartStore.getState().pending).toBeNull();
  });

  it("is not consumed by another agent or host", () => {
    const store = usePendingVoiceStartStore.getState();
    store.request(target, 1_000);

    expect(store.consume({ serverId: "srv_a", agentId: "agent_2" }, 1_100)).toBe(false);
    expect(store.consume({ serverId: "srv_b", agentId: "agent_1" }, 1_100)).toBe(false);
    expect(store.consume(target, 1_200)).toBe(true);
  });

  it("expires counted from when the link opened, so a slow reconnect cannot start voice", () => {
    const store = usePendingVoiceStartStore.getState();
    const linkOpenedAt = 1_000;
    // The route resolves late, after the host was offline for a while.
    store.request(target, linkOpenedAt);

    expect(store.consume(target, linkOpenedAt + PENDING_VOICE_START_TTL_MS + 1)).toBe(false);
    expect(usePendingVoiceStartStore.getState().pending).toBeNull();
  });

  it("is dropped when the user leaves the chat before voice starts", () => {
    const store = usePendingVoiceStartStore.getState();
    store.request(target, 1_000);

    store.cancel({ serverId: "srv_a", agentId: "agent_2" });
    expect(usePendingVoiceStartStore.getState().pending).not.toBeNull();

    store.cancel(target);
    expect(store.consume(target, 1_100)).toBe(false);
  });

  it("only treats voice=1 as a request", () => {
    expect(isVoiceStartRequested("1")).toBe(true);
    expect(isVoiceStartRequested(["1"])).toBe(true);
    expect(isVoiceStartRequested("true")).toBe(false);
    expect(isVoiceStartRequested("0")).toBe(false);
    expect(isVoiceStartRequested(undefined)).toBe(false);
  });
});

describe("canStartPendingVoice", () => {
  const ready = {
    isPending: true,
    isComposerVisible: true,
    canStartVoice: true,
    hasServerInfo: true,
  };

  it("starts from the visible composer once it could start voice itself", () => {
    expect(canStartPendingVoice(ready)).toBe(true);
  });

  it("waits while the composer is hidden, such as a retained workspace", () => {
    expect(canStartPendingVoice({ ...ready, isComposerVisible: false })).toBe(false);
  });

  it("waits for the host connection, the agent and the host's voice capabilities", () => {
    expect(canStartPendingVoice({ ...ready, canStartVoice: false })).toBe(false);
    expect(canStartPendingVoice({ ...ready, hasServerInfo: false })).toBe(false);
  });

  it("does nothing without a request for this agent", () => {
    expect(canStartPendingVoice({ ...ready, isPending: false })).toBe(false);
  });
});
