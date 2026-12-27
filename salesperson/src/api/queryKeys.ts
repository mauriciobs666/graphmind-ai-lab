export const queryKeys = {
  state: (participantId?: string | null) => ['state', participantId] as const,
  messages: (participantId?: string | null) => ['messages', participantId] as const,
  presenterParticipants: (presenterToken?: string | null) =>
    ['presenterParticipants', presenterToken] as const,
  presenterSpend: (presenterToken?: string | null) => ['presenterSpend', presenterToken] as const,
};
