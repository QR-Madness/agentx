/**
 * Pure pre-passes over the transcript:
 *
 * 1. `groupMessagesBySteps` folds consecutive messages sharing the same plan
 *    subtask into a step group ("Step k/n · title" bundles).
 * 2. `foldToolRuns` stacks runs of ≥2 consecutive tool_call messages into one
 *    ToolRunItem, so a long tool loop reads as a single collapsible stack
 *    instead of a mile of cards. Applied to the standalone stretch between
 *    step groups here, and inside each step by StepGroup itself.
 * 3. `continuedParts` finds the later parts of an answer, which need no second
 *    picture and name.
 *
 * Kept pure + dependency-free so they're unit-testable and cheap to memoize
 * on the message array.
 */

import type { ConversationMessage, MessageType, PlanStepRef } from '../../lib/messages';

export interface StandaloneItem {
  kind: 'message';
  message: ConversationMessage;
}

export interface StepGroupItem {
  kind: 'stepGroup';
  /** Stable key: `${planId}:${subtaskId}`. */
  key: string;
  step: PlanStepRef;
  messages: ConversationMessage[];
}

export interface ToolRunItem {
  kind: 'toolRun';
  /** Stable key: the first call's message id. */
  key: string;
  messages: ConversationMessage[];
}

export type GroupedItem = StandaloneItem | StepGroupItem | ToolRunItem;

/** Stack runs of ≥2 consecutive tool_call messages; a lone call stays standalone. */
export function foldToolRuns(
  messages: ConversationMessage[],
): Array<StandaloneItem | ToolRunItem> {
  const out: Array<StandaloneItem | ToolRunItem> = [];
  let run: ToolRunItem | null = null;

  for (const message of messages) {
    if (message.type === 'tool_call') {
      if (run) {
        run.messages.push(message);
      } else {
        run = { kind: 'toolRun', key: `toolrun-${message.id}`, messages: [message] };
        out.push(run);
      }
    } else {
      run = null;
      out.push({ kind: 'message', message });
    }
  }

  return out.map(item =>
    item.kind === 'toolRun' && item.messages.length === 1
      ? { kind: 'message', message: item.messages[0] }
      : item,
  );
}

export function groupMessagesBySteps(messages: ConversationMessage[]): GroupedItem[] {
  const grouped: Array<StandaloneItem | StepGroupItem> = [];
  let current: StepGroupItem | null = null;

  for (const message of messages) {
    const step = message.planStep;
    if (!step) {
      current = null;
      grouped.push({ kind: 'message', message });
      continue;
    }

    const key = `${step.planId}:${step.subtaskId}`;
    if (current && current.key === key) {
      current.messages.push(message);
    } else {
      current = { kind: 'stepGroup', key, step, messages: [message] };
      grouped.push(current);
    }
  }

  // Second pass: stack consecutive standalone tool calls between step groups.
  const out: GroupedItem[] = [];
  let buffer: ConversationMessage[] = [];
  const flush = () => {
    if (buffer.length > 0) {
      out.push(...foldToolRuns(buffer));
      buffer = [];
    }
  };
  for (const item of grouped) {
    if (item.kind === 'message') {
      buffer.push(item.message);
    } else {
      flush();
      out.push(item);
    }
  }
  flush();
  return out;
}

/** What an agent does within an answer. Anything else between two parts has an author or a head of its own. */
const WITHIN_AN_ANSWER: ReadonlySet<MessageType> = new Set(['tool_call', 'tool_result', 'exhibit']);

/**
 * The messages in which an agent goes on with its answer after the tools it used; `agentName` is the agent
 * of the chat. `next` says whether what is written `now` would be another such part: by `speaker`, and
 * within `step` while a step of a plan runs.
 */
export function continuedParts(
  items: GroupedItem[], agentName = '', now: { speaker?: string; step?: number } = {},
): { ids: Set<string>; next: boolean } {
  const ids = new Set<string>();
  let last: string | undefined;
  for (const item of items) {
    if (item.kind === 'toolRun') continue;
    const message = item.kind === 'message' ? item.message : null;
    if (message?.type === 'assistant') {
      const name = message.agentName || agentName;
      if (name === last) ids.add(message.id);
      // What carries the figures of a turn is its end. A teammate's stored result can follow another.
      last = message.model || message.tokensInput !== undefined ? undefined : name;
    } else if (!message || !WITHIN_AN_ANSWER.has(message.type)) {
      last = undefined;
    }
  }
  const end = items[items.length - 1];
  if (end?.kind === 'stepGroup' && end.step.subtaskId === now.step) {
    return { ids, next: continuedParts(foldToolRuns(end.messages), agentName, { speaker: now.speaker }).next };
  }
  return { ids, next: last !== undefined && last === (now.speaker || agentName) };
}
