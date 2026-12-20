import { create } from "zustand";

/**
 * A one-shot request to start voice mode for an agent, made by a deep link such as
 * `paseo://h/<serverId>/agent/<agentId>?voice=1`. The agent route records it while it
 * resolves the agent's workspace; the agent's chat composer consumes it once the host is
 * connected and voice is available, then starts voice through the same path as the button.
 *
 * Requests expire, counted from when the link was opened, so a link that waited on an offline
 * host can never start the microphone minutes later.
 */
export const PENDING_VOICE_START_TTL_MS = 30_000;

export interface PendingVoiceStartTarget {
  serverId: string;
  agentId: string;
}

interface PendingVoiceStart extends PendingVoiceStartTarget {
  requestedAt: number;
}

interface PendingVoiceStartState {
  pending: PendingVoiceStart | null;
  /** `openedAt` is when the link arrived, not when the agent route resolved. */
  request: (target: PendingVoiceStartTarget, openedAt: number) => void;
  /** Returns true at most once per request, and only for a fresh request for this agent. */
  consume: (target: PendingVoiceStartTarget, now?: number) => boolean;
  /** Drops the request if it is still waiting for this agent. */
  cancel: (target: PendingVoiceStartTarget) => void;
}

export function isPendingVoiceStartFor(
  pending: PendingVoiceStart | null,
  target: PendingVoiceStartTarget,
): boolean {
  return pending?.serverId === target.serverId && pending.agentId === target.agentId;
}

export const usePendingVoiceStartStore = create<PendingVoiceStartState>()((set, get) => ({
  pending: null,
  request: (target, openedAt) => {
    set({ pending: { serverId: target.serverId, agentId: target.agentId, requestedAt: openedAt } });
  },
  consume: (target, now = Date.now()) => {
    const { pending } = get();
    if (!pending) return false;
    const isExpired = now - pending.requestedAt > PENDING_VOICE_START_TTL_MS;
    const isTarget = isPendingVoiceStartFor(pending, target);
    if (isExpired || isTarget) {
      set({ pending: null });
    }
    return isTarget && !isExpired;
  },
  cancel: (target) => {
    if (isPendingVoiceStartFor(get().pending, target)) {
      set({ pending: null });
    }
  },
}));

/** Reads a `voice` route param; only the explicit value `1` asks for voice. */
export function isVoiceStartRequested(value: string | string[] | undefined): boolean {
  const first = Array.isArray(value) ? value[0] : value;
  return first === "1";
}

/**
 * Whether a composer that holds a pending request may start voice now. Only the visible chat for
 * the agent may, and only once it could start voice from its own button.
 */
export function canStartPendingVoice(input: {
  isPending: boolean;
  isComposerVisible: boolean;
  canStartVoice: boolean;
  hasServerInfo: boolean;
}): boolean {
  return input.isPending && input.isComposerVisible && input.canStartVoice && input.hasServerInfo;
}
