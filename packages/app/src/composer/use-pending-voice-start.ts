import { useEffect } from "react";
import { useSessionStore } from "@/stores/session-store";
import { getVoiceReadinessState } from "@/utils/server-info-capabilities";
import {
  canStartPendingVoice,
  isPendingVoiceStartFor,
  usePendingVoiceStartStore,
} from "@/voice/pending-voice-start";

/**
 * Starts voice mode once for a `?voice=1` deep link that targeted this agent. Waits until this
 * composer is the visible one and could start voice itself (host connected, agent loaded, voice
 * idle), and drops the request without starting anything when the host has voice mode off or
 * the user leaves the chat before voice could start.
 */
export function useStartPendingVoice(input: {
  serverId: string;
  agentId: string;
  isComposerVisible: boolean;
  canStartVoice: boolean;
  startVoice: () => void;
}): void {
  const { serverId, agentId, isComposerVisible, canStartVoice, startVoice } = input;
  const isPending = usePendingVoiceStartStore((state) =>
    isPendingVoiceStartFor(state.pending, { serverId, agentId }),
  );
  const serverInfo = useSessionStore((state) => state.sessions[serverId]?.serverInfo ?? null);

  useEffect(() => {
    if (!isPending || !isComposerVisible) return;
    // Hiding or unmounting the visible chat while it still waits abandons the request, so coming
    // back to this chat later never turns the microphone on.
    return () => usePendingVoiceStartStore.getState().cancel({ serverId, agentId });
  }, [agentId, isComposerVisible, isPending, serverId]);

  useEffect(() => {
    if (
      !canStartPendingVoice({
        isPending,
        isComposerVisible,
        canStartVoice,
        hasServerInfo: serverInfo !== null,
      })
    ) {
      return;
    }
    if (!usePendingVoiceStartStore.getState().consume({ serverId, agentId })) return;
    const readiness = getVoiceReadinessState({ serverInfo, mode: "voice" });
    if (readiness && (!readiness.enabled || readiness.reason.trim().length > 0)) return;
    startVoice();
  }, [agentId, canStartVoice, isComposerVisible, isPending, serverId, serverInfo, startVoice]);
}
