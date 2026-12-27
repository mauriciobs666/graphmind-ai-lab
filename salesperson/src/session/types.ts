// The two client-side credentials (docs/plans/salesperson-ui.md §5.3's
// credentials table). The presenter *key* is never kept, only the token
// exchanged for it.

export interface ParticipantSession {
  participantId: string;
  token: string;
  displayName: string;
  /** The language given on joining; `/state` has the current one. */
  language: string;
  /** The conversation this session joined into, for clicks made before the first
   * `/state`. Not stored: by the next visit to the page it may have ended. */
  visit?: string;
}

export interface PresenterSession {
  token: string;
}
