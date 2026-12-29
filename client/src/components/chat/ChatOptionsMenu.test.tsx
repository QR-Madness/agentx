import type { ComponentProps } from 'react';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { THINKING_MODE_OPTIONS } from '../../lib/thinkingModes';
import { ChatOptionsMenu } from './ChatOptionsMenu';

const settings = vi.hoisted(() => ({ model: null as string | null }));
vi.mock('../common/modelCatalog', () => ({ fetchGlobalDefaultModel: async () => settings.model }));

const props: ComponentProps<typeof ChatOptionsMenu> = {
  modelLabel: 'gemini-3-flash', modelOverridden: false, onOpenModelPicker: vi.fn(), agentHasModel: true,
  agentRemembers: true, useMemory: true, canToggleMemory: true, onToggleMemory: vi.fn(),
  showSoloToggle: true, soloMode: false, onToggleSolo: vi.fn(),
  thinkingMode: '', onThinkingModeChange: vi.fn(), thinkingModeOptions: THINKING_MODE_OPTIONS, ownThinking: null,
};
const show = (over: Partial<typeof props> = {}) => render(<ChatOptionsMenu {...props} {...over} />);
const open = async (name: string | RegExp = 'Options') => {
  await act(async () => { fireEvent.click(screen.getByRole('button', { name })); });
};
const row = () => screen.getAllByRole('button', { hidden: true }).map(button => button.textContent);

describe('ChatOptionsMenu', () => {
  beforeEach(() => vi.clearAllMocks());
  afterEach(cleanup);

  it('is one button while the chat runs the agent’s own way', () => {
    show();
    expect(row()).toEqual(['Options']);
    expect(screen.queryByRole('dialog')).toBeNull();
  });

  it('keeps in view what was changed for this chat', () => {
    show({ modelOverridden: true, useMemory: false, soloMode: true, thinkingMode: 'research' });
    expect(row()).toEqual(['Options', 'gemini-3-flash', 'Memory off', 'Solo', 'Research']);
    expect(screen.getByRole('button', { name: 'Memory off' })).toHaveClass('warn');
    expect(screen.getByRole('button', { name: 'Research' })).toHaveClass('active');
  });

  it('opens the panel from a changed value too, and changes nothing by that', async () => {
    show({ soloMode: true });
    await open('Solo');
    expect(screen.getByRole('dialog', { name: 'Options for this chat' })).toBeInTheDocument();
    expect(props.onToggleSolo).not.toHaveBeenCalled();
  });

  it('says of each setting what it does now', async () => {
    show();
    await open();
    expect(screen.getByRole('button', { name: 'Model gemini-3-flash' })).toHaveAccessibleDescription("The agent's own");
    expect(screen.getByRole('switch', { name: 'Memory' })).toHaveAccessibleDescription('Learns from this chat, and recalls others');
    expect(screen.getByRole('switch', { name: 'Teammates' })).toHaveAccessibleDescription('The agent may hand work to them');
    expect(screen.getByRole('button', { name: 'Thinking Auto' })).toHaveAccessibleDescription('Picked for each message');
  });

  it.each([
    ['Only in this chat', { modelOverridden: true, agentHasModel: false }, 'gemini-3-flash'],
    ["The agent's own", {}, 'gemini-3-flash'],
    ['The default from Settings', { agentHasModel: false, modelLabel: 'Default model' }, 'claude-sonnet-5-6'],
  ])('names the model and where it comes from: %s', async (hint, over, name) => {
    settings.model = 'anthropic:claude-sonnet-5-6';
    show(over);
    await open();
    expect(screen.getByRole('button', { name: `Model ${name}` })).toHaveAccessibleDescription(hint);
  });

  it('says "Default model" while Settings name none', async () => {
    settings.model = null;
    show({ agentHasModel: false, modelLabel: 'Default model' });
    await open();
    expect(screen.getByRole('button', { name: 'Model Default model' })).toBeInTheDocument();
  });

  it('switches memory and teammates, and shows them switched', async () => {
    show({ useMemory: false, soloMode: true });
    await open();
    const [memory, teammates] = ['Memory', 'Teammates'].map(name => screen.getByRole('switch', { name }));
    expect([memory, teammates].map(control => control.getAttribute('aria-checked'))).toEqual(['false', 'false']);
    expect(memory).toHaveAccessibleDescription('This chat is gone once you close it');
    expect(teammates).toHaveAccessibleDescription('The agent works alone');
    fireEvent.click(memory);
    fireEvent.click(teammates);
    expect(props.onToggleMemory).toHaveBeenCalledOnce();
    expect(props.onToggleSolo).toHaveBeenCalledOnce();
  });

  it('says why memory can no longer be switched', async () => {
    show({ canToggleMemory: false });
    await open();
    const memory = screen.getByRole('switch', { name: 'Memory' });
    expect(memory).toBeDisabled();
    expect(memory).toBeChecked();
    expect(memory).toHaveAccessibleDescription('Learns from this chat, and recalls others. Chosen when the chat started');
  });

  it('has no teammates where there are none', async () => {
    show({ showSoloToggle: false, soloMode: true });
    expect(row()).toEqual(['Options']);
    await open();
    expect(screen.queryByRole('switch', { name: 'Teammates' })).toBeNull();
  });

  it('gives way to the model picker', async () => {
    show();
    await open();
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: /^Model / })); });
    expect(props.onOpenModelPicker).toHaveBeenCalledOnce();
    expect(screen.queryByRole('dialog')).toBeNull();
  });

  it('offers the thinking modes, and stays open for the next change', async () => {
    show();
    await open();
    await act(async () => {
      fireEvent.pointerDown(screen.getByRole('button', { name: 'Thinking Auto' }), { button: 0, pointerType: 'mouse' });
    });
    await act(async () => { fireEvent.click(screen.getByRole('menuitemradio', { name: /^Research/ })); });
    expect(props.onThinkingModeChange).toHaveBeenCalledExactlyOnceWith('research');
    expect(screen.getByRole('dialog', { name: 'Options for this chat' })).toBeInTheDocument();
  });
});
