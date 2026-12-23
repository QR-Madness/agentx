import { describe, it, expect } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { MemoryInjectionBlock } from './MemoryInjectionBlock';

const QUESTION = 'Is a rule that is easy to state easy to follow?';
const turns = [
  { timestamp: '2026-12-19T17:55:00Z', role: 'user', content: 'Steelman the case for writing the conclusion first.' },
  { timestamp: '2026-12-16T17:55:00Z', role: 'user', content: 'Give me a checklist for reading a study.' },
];

describe('MemoryInjectionBlock', () => {
  it('rests as one row that says what was supplied, not what was asked', () => {
    const { container } = render(
      <MemoryInjectionBlock facts={[]} entities={[]} relevantTurns={turns} queryUsed={QUESTION} />,
    );
    expect(screen.getByText('Memory')).toBeInTheDocument();
    expect(screen.getByText('2 turns')).toBeInTheDocument();
    // The query is nearly always the message right above the row.
    expect(screen.queryByText(QUESTION, { exact: false })).toBeNull();
    expect(container.querySelector('.memory-content')).toBeNull();
  });

  it('names its toggle and reports whether it is open', () => {
    render(<MemoryInjectionBlock facts={[]} entities={[]} relevantTurns={turns} queryUsed={QUESTION} />);
    const toggle = screen.getByRole('button', { name: 'Show what memory supplied' });
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    fireEvent.click(toggle);
    expect(screen.getByRole('button', { name: 'Hide what memory supplied' })).toHaveAttribute('aria-expanded', 'true');
  });

  it('opens to the query and the turns it supplied', () => {
    render(<MemoryInjectionBlock facts={[]} entities={[]} relevantTurns={turns} queryUsed={QUESTION} />);
    fireEvent.click(screen.getByText('Memory'));
    expect(screen.getByText(QUESTION)).toBeInTheDocument();
    expect(screen.getByText('Steelman the case for writing the conclusion first.')).toBeInTheDocument();
  });

  it('says so when nothing relevant was found', () => {
    render(<MemoryInjectionBlock facts={[]} entities={[]} relevantTurns={[]} queryUsed={QUESTION} />);
    expect(screen.getByText('nothing relevant')).toBeInTheDocument();
  });
});
