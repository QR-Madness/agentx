import { describe, it, expect, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { ToolExecutionBlock } from './ToolExecutionBlock';

vi.mock('../../contexts/ModalContext', () => ({
  useModal: () => ({ openModal: vi.fn() }),
}));

describe('ToolExecutionBlock', () => {
  it('rests as one row: the name and what it was asked', () => {
    const { container } = render(
      <ToolExecutionBlock
        toolName="checkpoint"
        toolCallId="call_0001"
        arguments={{ summary: 'Claim noted.' }}
        status="completed"
        result={{ content: '{"ok": true}', success: true, durationMs: 12.06 }}
      />,
    );
    expect(container.querySelector('.tool-execution-block.status-completed')).not.toBeNull();
    // The display name, with the function name one hover away.
    expect(screen.getByText('Checkpoint')).toHaveAttribute('title', 'checkpoint');
    expect(screen.getByText('summary: "Claim noted."')).toBeInTheDocument();
    expect(container.querySelector('.tool-execution-details')).toBeNull();
    // Nobody waited for it, so its time is in the details.
    expect(container.textContent).not.toContain('ms');
    fireEvent.click(screen.getByText('Checkpoint'));
    expect(container.querySelector('.tool-execution-details .result-duration')).toHaveTextContent(/^12ms$/);
  });

  it('tells how long it took when that was a wait', () => {
    for (const [durationMs, told] of [[999.9, ''], [1000, '1.0s'], [2412, '2.4s']] as const) {
      const { container, unmount } = render(
        <ToolExecutionBlock toolName="checkpoint" toolCallId="call_0006" arguments={{}} status="completed" result={{ content: '{}', success: true, durationMs }} />,
      );
      expect(container.querySelector('.tool-execution-meta')?.textContent, String(durationMs)).toBe(told);
      unmount();
    }
  });

  it('shows a connected server\'s tool under the name its server gave it', () => {
    render(
      <ToolExecutionBlock toolName="linear_create_issue" toolCallId="call_0005" arguments={{}} status="completed" />,
    );
    expect(screen.getByText('linear_create_issue')).toBeInTheDocument();
  });

  it('marks a preview that it cut', () => {
    render(
      <ToolExecutionBlock
        toolName="scratchpad_note"
        toolCallId="call_0002"
        arguments={{ note: 'A rule that is easy to state is not thereby easy to follow.' }}
        status="completed"
      />,
    );
    expect(screen.getByText(/^note: "A rule that is easy to state is not the…$/)).toBeInTheDocument();
  });

  it('makes a failed call the one loud row', () => {
    const { container } = render(
      <ToolExecutionBlock
        toolName="consult_archive"
        toolCallId="call_0003"
        arguments={{ shelf: 'earlier drafts' }}
        status="failed"
        result={{ content: '{"error": "no such tool"}', success: false, durationMs: 2 }}
      />,
    );
    expect(container.querySelector('.tool-execution-block.status-failed')).not.toBeNull();
    expect(container.querySelector('.tool-execution-meta .meta-failed')).toHaveTextContent('Failed');
  });

  it('names its toggle and opens to the function name and the arguments', () => {
    const { container } = render(
      <ToolExecutionBlock
        toolName="checkpoint"
        toolCallId="call_0004"
        arguments={{ summary: 'Claim noted.' }}
        status="completed"
      />,
    );
    const toggle = screen.getByRole('button', { name: 'Show the details of Checkpoint' });
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    fireEvent.click(toggle);
    expect(screen.getByRole('button', { name: 'Hide the details of Checkpoint' })).toHaveAttribute('aria-expanded', 'true');
    expect(container.querySelector('.tool-execution-details .args-json')).toHaveTextContent('"summary": "Claim noted."');
    // The details name the function the model called.
    expect(container.querySelector('.tool-execution-details .tool-execution-id code')).toHaveTextContent('checkpoint');
  });
});
