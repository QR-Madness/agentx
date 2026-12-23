import { describe, it, expect } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { ThinkingBubble } from './ThinkingBubble';

const REASONING = 'The claim has two readings.\n\nThe first predicts a change; the second does not.';

describe('ThinkingBubble', () => {
  it('rests as one collapsed row that names its step count', () => {
    const { container } = render(<ThinkingBubble thinking={REASONING} />);
    const row = screen.getByRole('button', { name: /Thinking/ });
    expect(row).toHaveAttribute('aria-expanded', 'false');
    expect(row).toHaveTextContent('2 steps');
    expect(container.querySelector('.thinking-content')).toBeNull();
    expect(container.querySelector('.thinking-bubble.streaming')).toBeNull();
  });

  it('opens to the reasoning, one paragraph per step', () => {
    const { container } = render(<ThinkingBubble thinking={REASONING} />);
    fireEvent.click(screen.getByRole('button', { name: /Thinking/ }));
    expect(screen.getByRole('button', { name: /Thinking/ })).toHaveAttribute('aria-expanded', 'true');
    expect(container.querySelectorAll('.thinking-paragraph')).toHaveLength(2);
    expect(screen.getByText('The claim has two readings.')).toBeInTheDocument();
  });

  it('neither counts nor draws a blank paragraph', () => {
    // A trailing break is what a stream leaves between two paragraphs.
    const { container } = render(<ThinkingBubble thinking={'One step.\n\n\n\n   \n\n'} defaultExpanded />);
    expect(screen.getByRole('button', { name: /Thinking/ })).toHaveTextContent('1 step');
    expect(container.querySelectorAll('.thinking-paragraph')).toHaveLength(1);
  });

  it('is open and marked live while the reasoning is being written', () => {
    const { container } = render(<ThinkingBubble thinking={REASONING} isStreaming />);
    const row = screen.getByRole('button', { name: /Thinking/ });
    expect(row).toHaveAttribute('aria-expanded', 'true');
    // The live state is the only one that takes color; the count waits for the end.
    expect(container.querySelector('.thinking-bubble.streaming')).not.toBeNull();
    expect(row).not.toHaveTextContent(/step/);
    expect(container.querySelectorAll('.thinking-paragraph')).toHaveLength(2);
  });

  it('says the agent is reasoning before the first words arrive', () => {
    const { container } = render(<ThinkingBubble thinking="" isStreaming />);
    expect(screen.getByRole('button', { name: /Thinking/ })).toBeInTheDocument();
    expect(container.querySelector('.thinking-bubble.streaming')).not.toBeNull();
    expect(container.querySelector('.thinking-content')).toBeNull();
  });

  it('folds when the reasoning ends, and is no longer marked live', () => {
    const { container, rerender } = render(<ThinkingBubble thinking={REASONING} isStreaming />);
    rerender(<ThinkingBubble thinking={REASONING} isStreaming={false} />);
    const row = screen.getByRole('button', { name: /Thinking/ });
    expect(row).toHaveAttribute('aria-expanded', 'false');
    expect(row).toHaveTextContent('2 steps');
    expect(container.querySelector('.thinking-bubble.streaming')).toBeNull();
    expect(container.querySelector('.thinking-content')).toBeNull();
  });

  it('stays as the reader left it when the reasoning ends', () => {
    const { rerender } = render(<ThinkingBubble thinking={REASONING} isStreaming />);
    const row = screen.getByRole('button', { name: /Thinking/ });
    fireEvent.click(row); // closed by the reader
    fireEvent.click(row); // and opened again
    rerender(<ThinkingBubble thinking={REASONING} isStreaming={false} />);
    expect(screen.getByRole('button', { name: /Thinking/ })).toHaveAttribute('aria-expanded', 'true');
  });

  it('opens again when the agent starts to reason a second time', () => {
    const { rerender } = render(<ThinkingBubble thinking={REASONING} isStreaming />);
    rerender(<ThinkingBubble thinking={REASONING} isStreaming={false} />);
    rerender(<ThinkingBubble thinking="A second look at the first reading." isStreaming />);
    expect(screen.getByRole('button', { name: /Thinking/ })).toHaveAttribute('aria-expanded', 'true');
  });

  it('renders nothing when there is no reasoning to show', () => {
    expect(render(<ThinkingBubble thinking="" />).container).toBeEmptyDOMElement();
    // A model that opened its reasoning and wrote only a line break.
    expect(render(<ThinkingBubble thinking={'  \n\n '} />).container).toBeEmptyDOMElement();
  });
});
