import { describe, expect, it } from 'vitest';
import { humanizeSettingKey } from './settingLabel';

describe('humanizeSettingKey', () => {
  it('reads as a name, a segment at a time', () => {
    expect(humanizeSettingKey('search.max_results')).toBe('Search · Max results');
  });

  it('calls the memory of every prompt what the help calls it', () => {
    expect(humanizeSettingKey('salient_core_enabled')).toBe('Key facts enabled');
    expect(humanizeSettingKey('reflex_core_limit')).toBe('Key procedures limit');
  });

  it('says "Start task", like the button in the Deck', () => {
    expect(humanizeSettingKey('ambassador.dispatch.enabled')).toBe('Ambassador · Start task · Enabled');
  });
});
