/**
 * The Relay menu: actions in groups. The composer's chips are the controls for mode,
 * memory, team and model, so the menu has those only where the chips are hidden.
 */

import { beforeEach, describe, it, expect, vi } from 'vitest';
import { act, cleanup, render, screen, within } from '@testing-library/react';
import { createRef, type ComponentProps } from 'react';
import { RelayMenu } from './RelayMenu';

const state = vi.hoisted(() => ({ phone: false, jobs: [] as unknown[], runs: [] as unknown[] }));

vi.mock('../../../lib/hooks', () => ({ useIsMobile: () => state.phone }));
vi.mock('../../../lib/api', () => ({
  api: {
    listBackgroundChats: async () => ({ jobs: state.jobs }),
    listChatRuns: async () => ({ runs: state.runs }),
  },
}));
vi.mock('../../../contexts/ConversationContext', () => ({ useConversation: () => ({ tabs: [], resumeRun: vi.fn() }) }));
vi.mock('../../../contexts/NotificationContext', () => ({ useNotify: () => ({ notify: vi.fn(), notifyError: vi.fn() }) }));

const props: ComponentProps<typeof RelayMenu> = {
  isOpen: true, onClose: vi.fn(), anchorRef: createRef<HTMLButtonElement>(),
  onEnhance: vi.fn(), isEnhancing: false,
  backgroundArmed: false, onToggleBackground: vi.fn(),
  onAttachFile: vi.fn(), onAttachImage: vi.fn(), visionEnabled: true,
  onAttachAudio: vi.fn(), onRecordVoice: vi.fn(), audioEnabled: true,
  onOpenProject: vi.fn(), onAutoTitle: vi.fn(),
  thinkingMode: '', onThinkingModeChange: vi.fn(), thinkingModeOptions: [], ownThinking: null, agentRemembers: true,
  useMemory: true, canToggleMemory: true, onToggleMemory: vi.fn(),
  showSoloToggle: true, soloMode: false, onToggleSolo: vi.fn(),
  modelLabel: 'Default model', modelOverridden: false, onOpenModelPicker: vi.fn(),
  contextChip: { label: '12% context', warn: false, title: '' }, onOpenState: vi.fn(),
};

const show = async (over: Partial<typeof props> = {}) => {
  await act(async () => { render(<RelayMenu {...props} {...over} />); });
};
const groups = () => screen.getAllByRole('group').map(group => group.firstElementChild?.textContent);
const row = (name: RegExp) => [...screen.queryAllByRole('button', { name }), ...screen.queryAllByRole('switch', { name })][0];

beforeEach(() => { Object.assign(state, { phone: false, jobs: [], runs: [] }); vi.clearAllMocks(); });

describe('RelayMenu', () => {
  it('has the actions in groups, and leaves the chat’s settings to the Options panel', async () => {
    await show();
    expect(groups()).toEqual(['Attach or record', 'Conversation', 'Background']);
    for (const name of [/^Thinking/, /^Model/]) expect(screen.queryByRole('button', { name })).toBeNull();
    for (const name of [/^Memory/, /^Teammates/]) expect(screen.queryByRole('switch', { name })).toBeNull();
    expect(screen.queryByText('12% context')).toBeNull();
  });

  it('takes the keyboard focus, and gives it back to its button', async () => {
    for (const phone of [false, true]) {
      state.phone = phone;
      const page = (isOpen: boolean) => <><button>Relay</button><RelayMenu {...props} isOpen={isOpen} /></>;
      const { rerender, unmount } = render(page(false));
      screen.getByText('Relay', { selector: 'button' }).focus();
      await act(async () => { rerender(page(true)); });
      expect(screen.getByRole('dialog', { name: /^Relay/ })).toHaveFocus();
      row(/^Rewrite draft/).focus();
      await act(async () => { rerender(page(false)); });
      expect(screen.getByText('Relay', { selector: 'button' })).toHaveFocus();
      unmount();
    }
  });

  it('has the chat controls on a phone, where the Options panel is not', async () => {
    state.phone = true;
    await show();
    expect(groups()[0]).toBe('Chat controls');
    expect(row(/^Thinking ?Auto/)).toBeEnabled();
    expect(row(/^Model ?Default model/)).toBeEnabled();
    expect(screen.getByText('12% context')).toBeInTheDocument();
    expect(row(/^Teammates/)).toBeChecked();
    expect(row(/^Teammates/)).not.toHaveClass('on');  // emphasis is for what was changed
    row(/^Teammates/).click();
    expect(props.onToggleSolo).toHaveBeenCalledOnce();
    row(/^Memory/).click();
    expect(props.onToggleMemory).toHaveBeenCalledOnce();
  });

  it('marks a chat in which the agent works alone', async () => {
    state.phone = true;
    await show({ soloMode: true });
    expect(row(/^Teammates ?Off/)).not.toBeChecked();
    expect(row(/^Teammates/)).toHaveClass('on');
  });

  it('shows memory as set, not as unavailable, once the chat has started', async () => {
    state.phone = true;
    await show({ canToggleMemory: false });
    expect(row(/^Memory/)).toBeChecked();
    expect(row(/^Memory/)).toBeDisabled();
    expect(row(/^Memory/)).toHaveClass('locked');
  });

  it('says why an action is not there yet', async () => {
    await show({ enhanceBlocked: 'Write one first', titleBlocked: 'No messages yet' });
    for (const [name, why] of [[/^Rewrite draft/, 'Write one first'], [/^Generate chat title/, 'No messages yet']] as const) {
      expect(row(name)).toBeDisabled();
      expect(within(row(name)).getByText(why)).toBeInTheDocument();
    }
  });

  it('says that a file starts a project, or names the one it goes to', async () => {
    await show();
    expect(within(row(/^Add file/)).getByText('Starts a project')).toBeInTheDocument();
    cleanup();
    await show({ hasProject: true, projectName: 'Garden' });
    expect(row(/^Add file to project/)).toBeInTheDocument();
    expect(within(row(/^Project/)).getByText('Garden')).toBeInTheDocument();
  });

  it('turns the background on for the next message, also before one is written', async () => {
    await show();
    expect(row(/^Run next message/)).not.toBeChecked();
    row(/^Run next message/).click();
    expect(props.onToggleBackground).toHaveBeenCalledOnce();
  });

  it('lists background runs only when there are some', async () => {
    await show();
    expect(screen.queryByText('Background runs')).toBeNull();
    cleanup();
    state.jobs = [{ job_id: 'j1', status: 'done', message: 'Weigh both options', response: 'The second one.' }];
    await show();
    expect(screen.getByText('Background runs')).toBeInTheDocument();
    expect(screen.getByText('Weigh both options')).toBeInTheDocument();
  });

  // They arrive when the menu is already open. The popover grows upward, the sheet scrolls.
  it.each([[false, 'above'], [true, 'below']])('puts the runs where they move no row (phone: %s)', async (phone, place) => {
    Object.assign(state, { phone, jobs: [{ job_id: 'j1', status: 'done', message: 'Weigh both options' }] });
    await show();
    const runs = screen.getByText('Background runs');
    const after = runs.compareDocumentPosition(row(/^Attach image/)) & Node.DOCUMENT_POSITION_FOLLOWING;
    expect(after ? 'above' : 'below').toBe(place);
  });
});
