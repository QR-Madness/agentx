/** The profile editor shows the tools an agent really gets (the backend's `Agent._may_use`). */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';

import { ToolAccessSection } from './ToolAccessSection';

const tool = (server: string, name: string, alwaysAllowed = false) => ({ server, name, description: '', alwaysAllowed });
const TOOLS = [tool('_internal', 'use_skill', true), tool('_internal', 'checkpoint'), tool('mail', 'send')];
const listed = vi.hoisted(() => ({ tools: [] as unknown[] }));

vi.mock('../../lib/hooks', () => ({ useMCPTools: () => ({ loading: false, tools: listed.tools }) }));

beforeEach(() => {
  listed.tools = TOOLS;
});
afterEach(cleanup);

function shown(allowedTools: string[] | null, blockedTools: string[] = []) {
  render(
    <ToolAccessSection
      allowedTools={allowedTools}
      setAllowedTools={() => {}}
      blockedTools={blockedTools}
      setBlockedTools={() => {}}
    />,
  );
  return Object.fromEntries(
    ['use_skill', 'checkpoint', 'send'].map(name => [name, screen.getByText(name, { selector: '.profile-tool-name' }).textContent!.slice(name.length)]),
  );
}

describe('ToolAccessSection', () => {
  it('marks nothing without an allow-list', () => {
    expect(shown(null)).toEqual({ use_skill: '', checkpoint: '', send: '' });
  });

  it('marks what an allow-list turns off, and what it keeps', () => {
    expect(shown(['mail.send'])).toEqual({ use_skill: 'kept', checkpoint: 'off', send: '' });
  });

  it('does not mark a kept tool whose name an allowed one has', () => {
    listed.tools = [...TOOLS, tool('mail', 'use_skill')];
    render(<ToolAccessSection allowedTools={['mail.use_skill']} setAllowedTools={() => {}} blockedTools={[]} setBlockedTools={() => {}} />);
    expect(screen.getAllByText('use_skill', { selector: '.profile-tool-name' }).map(row => row.textContent)).toEqual(['use_skilloff', 'use_skill']);
  });

  it('shows a blocked tool as off, kept or not', () => {
    expect(shown(['mail.send'], ['_internal.use_skill'])).toEqual({ use_skill: 'off', checkpoint: 'off', send: '' });
  });
});
