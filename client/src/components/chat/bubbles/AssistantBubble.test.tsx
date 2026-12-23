import { describe, it, expect, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import { AssistantBubble } from './AssistantBubble';
import type { ConversationMessage } from '../../../lib/messages';

vi.mock('../../common/modelCatalog', () => ({
  fetchModelsOnce: () => Promise.resolve([]),
}));

type Assistant = Extract<ConversationMessage, { type: 'assistant' }>;

function assistant(p: Partial<Assistant> = {}): Assistant {
  return {
    id: 'a1',
    type: 'assistant',
    content: 'Both readings fit the drop.',
    timestamp: new Date().toISOString(),
    ...p,
  };
}

describe('AssistantBubble', () => {
  it('renders the name, the answer and its actions', () => {
    const { container } = render(<AssistantBubble message={assistant()} agentName="AgentX" />);
    expect(screen.getByText('AgentX')).toBeInTheDocument();
    expect(screen.getByText('Both readings fit the drop.')).toBeInTheDocument();
    expect(container.querySelector('.message-actions-container')).not.toBeNull();
  });

  it('keeps the reasoning collapsed so the answer leads', () => {
    render(<AssistantBubble message={assistant({ thinking: 'One step.' })} agentName="AgentX" />);
    expect(screen.getByRole('button', { name: /Thinking/ })).toHaveAttribute('aria-expanded', 'false');
  });

  it('draws no text and no actions for a part that only reasoned and called tools', () => {
    const { container } = render(
      <AssistantBubble message={assistant({ content: '  ', thinking: 'I will note the claim first.' })} agentName="AgentX" />,
    );
    // The name and the reasoning stay; there is nothing to copy or ask about.
    expect(screen.getByText('AgentX')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Thinking/ })).toBeInTheDocument();
    expect(container.querySelector('.message-content-markdown')).toBeNull();
    expect(container.querySelector('.message-actions-container')).toBeNull();
  });
});
