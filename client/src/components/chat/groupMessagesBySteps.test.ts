import { describe, it, expect } from 'vitest';
import { continuedParts, foldToolRuns, groupMessagesBySteps } from './groupMessagesBySteps';
import type { ConversationMessage, PlanStepRef } from '../../lib/messages';

let seq = 0;
function step(subtaskId: number, planId = 'p1'): PlanStepRef {
  return {
    planId,
    subtaskId,
    subtaskIndex: subtaskId + 1,
    subtaskCount: 3,
    subtaskTitle: `Step ${subtaskId + 1}`,
  };
}

function assistant(planStep?: PlanStepRef): ConversationMessage {
  return {
    id: `m${seq++}`,
    type: 'assistant',
    content: 'x',
    timestamp: '2026-05-28T00:00:00.000Z',
    planStep,
  };
}

function toolCall(planStep?: PlanStepRef): ConversationMessage {
  return {
    id: `t${seq++}`,
    type: 'tool_call',
    toolName: 'web_search',
    toolCallId: `call-${seq}`,
    arguments: {},
    status: 'completed',
    timestamp: '2026-05-28T00:00:00.000Z',
    planStep,
  } as ConversationMessage;
}

describe('foldToolRuns', () => {
  it('stacks runs of ≥2 consecutive tool calls and demotes singles', () => {
    const out = foldToolRuns([
      assistant(),
      toolCall(), toolCall(), toolCall(),
      assistant(),
      toolCall(),
    ]);
    expect(out.map(i => i.kind)).toEqual(['message', 'toolRun', 'message', 'message']);
    const run = out[1];
    if (run.kind === 'toolRun') expect(run.messages).toHaveLength(3);
  });

  it('keys a run by its first call id', () => {
    const a = toolCall();
    const out = foldToolRuns([a, toolCall()]);
    expect(out[0].kind).toBe('toolRun');
    if (out[0].kind === 'toolRun') expect(out[0].key).toBe(`toolrun-${a.id}`);
  });
});

describe('groupMessagesBySteps', () => {
  it('passes through messages without planStep as standalone items', () => {
    const out = groupMessagesBySteps([assistant(), assistant()]);
    expect(out).toHaveLength(2);
    expect(out.every(i => i.kind === 'message')).toBe(true);
  });

  it('folds consecutive same-step messages into one group', () => {
    const out = groupMessagesBySteps([
      assistant(step(0)),
      assistant(step(0)),
      assistant(step(0)),
    ]);
    expect(out).toHaveLength(1);
    expect(out[0].kind).toBe('stepGroup');
    if (out[0].kind === 'stepGroup') {
      expect(out[0].messages).toHaveLength(3);
      expect(out[0].key).toBe('p1:0');
    }
  });

  it('splits into separate groups when the subtask changes', () => {
    const out = groupMessagesBySteps([
      assistant(step(0)),
      assistant(step(1)),
    ]);
    expect(out).toHaveLength(2);
    expect(out[0].kind).toBe('stepGroup');
    expect(out[1].kind).toBe('stepGroup');
  });

  it('breaks a group when a standalone message interrupts the same step', () => {
    // A synthesis message (no planStep) between two step-0 messages must not
    // merge them back into one group.
    const out = groupMessagesBySteps([
      assistant(step(0)),
      assistant(),
      assistant(step(0)),
    ]);
    expect(out.map(i => i.kind)).toEqual(['stepGroup', 'message', 'stepGroup']);
  });

  it('keys groups by planId + subtaskId across different plans', () => {
    const out = groupMessagesBySteps([
      assistant(step(0, 'p1')),
      assistant(step(0, 'p2')),
    ]);
    expect(out).toHaveLength(2);
    if (out[0].kind === 'stepGroup' && out[1].kind === 'stepGroup') {
      expect(out[0].key).toBe('p1:0');
      expect(out[1].key).toBe('p2:0');
    }
  });
});

describe('continuedParts', () => {
  const say = (id: string, agentName?: string) => ({ ...assistant(), id, agentName }) as ConversationMessage;
  const other = (type: string) => ({ id: `${type}-1`, type, content: 'x', timestamp: '2026-05-28T00:00:00.000Z' }) as unknown as ConversationMessage;
  const parts = (messages: ConversationMessage[], now?: { speaker?: string; step?: number }) => {
    const { ids, next } = continuedParts(groupMessagesBySteps(messages), 'Ada', now);
    return [[...ids], next];
  };

  it('finds what an agent goes on with after the tools it used', () => {
    expect(parts([other('user'), say('a'), toolCall(), say('b'), toolCall(), toolCall(), other('exhibit'), say('c')])).toEqual([['b', 'c'], true]);
    expect(parts([say('a'), other('tool_result'), say('b')])).toEqual([['b'], true]);
    // Two parts with nothing between them, as after a round whose tools are not shown.
    expect(parts([say('a'), say('b')])).toEqual([['b'], true]);
  });

  it('begins anew after what somebody else said or did', () => {
    for (const between of ['user', 'delegation', 'plan_execution', 'error', 'system', 'memory_injection']) {
      expect(parts([say('a'), toolCall(), other(between), say('b')]), between).toEqual([[], true]);
    }
    // A step of a plan has a frame of its own.
    expect(parts([say('a'), assistant(step(0)), say('b')])).toEqual([[], true]);
  });

  it('begins anew when another agent speaks', () => {
    expect(parts([say('a'), toolCall(), say('b', 'Bo'), say('c', 'Bo'), say('d')])).toEqual([['c'], true]);
    // A part without a name is the chat's own agent.
    expect(parts([say('a', 'Ada'), say('b')])).toEqual([['b'], true]);
  });

  it('says whether what is written now goes on', () => {
    expect(parts([])).toEqual([[], false]);
    expect(parts([say('a'), other('user')])).toEqual([[], false]);
    expect(parts([say('a'), toolCall()])).toEqual([[], true]);
    expect(parts([say('a', 'Bo'), toolCall()])).toEqual([[], false]);
    // Tools alone have no head yet.
    expect(parts([other('user'), toolCall()])).toEqual([[], false]);
  });

  it('knows who writes now, when that is not the agent of the chat', () => {
    const asked = [other('user'), say('a', 'Bo'), toolCall()];
    expect(parts(asked, { speaker: 'Bo' })).toEqual([[], true]);
    expect(parts(asked, { speaker: 'Ada' })).toEqual([[], false]);
  });

  it('goes on within the step of a plan that runs', () => {
    const planned = [other('plan_execution'), assistant(step(0)), toolCall(step(0))];
    expect(parts(planned, { step: 0 })).toEqual([[], true]);
    expect(parts(planned, { step: 1 })).toEqual([[], false]);  // the next step has written nothing yet
    expect(parts(planned)).toEqual([[], false]);  // the plan is through, and its answer begins
    expect(parts(planned, { step: 0, speaker: 'Bo' })).toEqual([[], false]);
  });

  it('ends with the part that carries the figures of the turn', () => {
    // Two results of one teammate are stored one after the other.
    for (const figures of [{ model: 'x:y' }, { tokensInput: 0 }]) {
      expect(parts([{ ...say('a', 'Bo'), ...figures } as ConversationMessage, say('b', 'Bo')], { speaker: 'Bo' })).toEqual([[], true]);
      expect(parts([say('a'), toolCall(), { ...say('b'), ...figures } as ConversationMessage])).toEqual([['b'], false]);
    }
  });
});
