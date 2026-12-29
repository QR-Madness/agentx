/**
 * The composer's own words: its placeholder, the key hint under it, and why a message
 * can't go to the background.
 *
 * At rest the placeholder says only who is addressed. What Enter does is said
 * under the composer once a draft exists (the moment a second line becomes a
 * question), and in the placeholder only for the expanded box, where Enter
 * changes meaning.
 */

import { withMod } from '../../lib/platform';

export interface ComposerPlaceholderState {
  /** A turn is running: what is typed steers it. */
  running: boolean;
  /** The tall drafting box, where Enter makes a new line. */
  expanded: boolean;
  /** Phone layout: a touch keyboard, and the send button submits. */
  isMobile: boolean;
  /** The project this conversation belongs to, if any. */
  projectName?: string;
  /** The agent that will answer. */
  agentName?: string;
}

export function composerPlaceholder(state: ComposerPlaceholderState): string {
  if (state.running) return 'Steer the running agent…';
  if (state.expanded) {
    return state.isMobile
      ? 'Draft freely — the send button submits'
      : `Draft freely — Enter for a new line, ${withMod('Enter')} to send`;
  }
  if (state.projectName) return `Message in ${state.projectName}…`;
  return `Message ${state.agentName || 'the agent'}…`;
}

export interface BackgroundSendState {
  /** Images and audio with the message, or on their way to it. */
  media: number;
  /** The chat's first turn has begun and the server hasn't named the conversation yet. */
  starting: boolean;
}

/** Why the message can't run in the background now, or null when it can. */
export function backgroundBlocked(state: BackgroundSendState): string | null {
  if (state.media > 0) return "Images and audio can't go to the background";
  // It would run in a conversation of its own.
  if (state.starting) return 'This chat is still starting';
  return null;
}

export interface ComposerKeyHintState {
  draftLength: number;
  expanded: boolean;
  isMobile: boolean;
}

/** The key hint for the line under the composer, or null when there is none to give. */
export function composerKeyHint(state: ComposerKeyHintState): string | null {
  // A touch keyboard has its own return key, and an empty box raises no question yet.
  if (state.isMobile || state.draftLength === 0) return null;
  return state.expanded ? `${withMod('Enter')} to send` : 'Shift+Enter for a new line';
}
