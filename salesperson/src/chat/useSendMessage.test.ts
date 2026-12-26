import { expect, it } from 'vitest';
import type { MessageRow, StateResponse, TurnPhase } from '../api/endpoints';
import { reconcilePostMessageFailure } from './useSendMessage';

const row = (msgId: string, text: string, role = 'user'): MessageRow => ({
  msgId,
  text,
  role,
  threadId: 't',
  authorId: role,
  createdAt: 1,
});
const turn = (state: TurnPhase) =>
  ({ turn: { state, queuePosition: 0, lastTurn: null } }) as StateResponse;
const before = [row('1', 'yes'), row('2', 'Anything else?', 'assistant')];
const known = new Set(['1', '2']);

it.each<[string, MessageRow[], TurnPhase, string | undefined]>([
  ['only an earlier message with the same text', before, 'idle', 'lost'],
  ['the same, while the shop is at work', before, 'thinking', undefined],
  ['the same, while the visitor waits in line', before, 'queued', undefined],
  ['another new text', [...before, row('3', 'yes please')], 'idle', 'lost'],
  ['the agent says the same words', [...before, row('3', 'yes', 'assistant')], 'idle', 'lost'],
  ['a new one, being answered', [...before, row('3', 'yes')], 'thinking', 'sent'],
  ['a new one, answered', [...before, row('3', 'yes'), row('4', 'Done', 'assistant')], 'idle', 'sent'],
  ['a new one, and the turn is over', [...before, row('3', 'yes')], 'idle', 'unanswered'],
])('%s', (_, rows, phase, expected) => {
  expect(reconcilePostMessageFailure('yes', known, rows, turn(phase))).toBe(expected);
});
