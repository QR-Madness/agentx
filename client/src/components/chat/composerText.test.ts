import { describe, it, expect } from 'vitest';
import { backgroundBlocked, composerKeyHint, composerPlaceholder } from './composerText';

const rest = { running: false, expanded: false, isMobile: false };

describe('composerPlaceholder', () => {
  it('says who is addressed, and nothing about keys', () => {
    expect(composerPlaceholder({ ...rest, agentName: 'Scout' })).toBe('Message Scout…');
    expect(composerPlaceholder({ ...rest, agentName: 'Scout', isMobile: true })).toBe('Message Scout…');
  });

  it('falls back to a plain noun when no agent is named', () => {
    expect(composerPlaceholder(rest)).toBe('Message the agent…');
    expect(composerPlaceholder({ ...rest, agentName: '' })).toBe('Message the agent…');
  });

  it('names the project before the agent', () => {
    expect(composerPlaceholder({ ...rest, agentName: 'Scout', projectName: 'Field study' }))
      .toBe('Message in Field study…');
  });

  it('keeps the keys in the expanded box, where Enter changes meaning', () => {
    expect(composerPlaceholder({ ...rest, expanded: true }))
      .toBe('Draft freely — Enter for a new line, Ctrl+Enter to send');
    expect(composerPlaceholder({ ...rest, expanded: true, isMobile: true }))
      .toBe('Draft freely — the send button submits');
  });

  it('says a running turn is being steered, whatever else holds', () => {
    for (const expanded of [false, true]) {
      for (const isMobile of [false, true]) {
        expect(composerPlaceholder({ running: true, expanded, isMobile, projectName: 'Field study' }))
          .toBe('Steer the running agent…');
      }
    }
  });
});

describe('composerKeyHint', () => {
  it('gives no hint for an empty box', () => {
    expect(composerKeyHint({ draftLength: 0, expanded: false, isMobile: false })).toBeNull();
    expect(composerKeyHint({ draftLength: 0, expanded: true, isMobile: false })).toBeNull();
  });

  it('says how to make a new line once there is a draft', () => {
    expect(composerKeyHint({ draftLength: 1, expanded: false, isMobile: false }))
      .toBe('Shift+Enter for a new line');
  });

  it('says how to send from the expanded box, where Enter is the new line', () => {
    expect(composerKeyHint({ draftLength: 12, expanded: true, isMobile: false }))
      .toBe('Ctrl+Enter to send');
  });

  it('gives no hint on a phone, where the keyboard has its own return key', () => {
    expect(composerKeyHint({ draftLength: 12, expanded: false, isMobile: true })).toBeNull();
    expect(composerKeyHint({ draftLength: 12, expanded: true, isMobile: true })).toBeNull();
  });
});

describe('backgroundBlocked', () => {
  it('says why a message cannot go to the background', () => {
    expect(backgroundBlocked({ media: 0, starting: false })).toBeNull();
    expect(backgroundBlocked({ media: 1, starting: false })).toMatch(/Images and audio/);
    expect(backgroundBlocked({ media: 0, starting: true })).toMatch(/still starting/);
  });
});
