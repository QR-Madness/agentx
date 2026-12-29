import { describe, it, expect } from 'vitest';
import { fireEvent, render, screen, within } from '@testing-library/react';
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
    expect(screen.getByText(`Looked for: ${QUESTION}`)).toBeInTheDocument();
    expect(screen.getByText('Steelman the case for writing the conclusion first.')).toBeInTheDocument();
  });

  it('opens to plain lists: who said it and when, the facts, and what each entity is', () => {
    const facts = [{ claim: 'The committee meets on Mondays', confidence: 0.83, source: 'extraction' }];
    const entities = [{ name: 'Ada', type: 'Person' }, { name: 'The hall', type: 'Entity' }];
    const said = [...turns, { timestamp: '2026-12-16T17:56:00Z', role: 'assistant', content: 'Begin with the question it asks.' }];
    const { container } = render(<MemoryInjectionBlock facts={facts} entities={entities} relevantTurns={said} queryUsed={QUESTION} />);
    expect(screen.getByText('1 fact')).toBeInTheDocument();
    expect(screen.getByText('2 entities')).toBeInTheDocument();
    fireEvent.click(screen.getByText('Memory'));
    const list = (name: string) => within(screen.getByRole('list', { name })).getAllByRole('listitem').map((item) => item.textContent);
    expect(list('From past chats')).toEqual([
      expect.stringMatching(/^Steelman the case for writing the conclusion first\.You, .*\d/), expect.stringMatching(/You, /),
      expect.stringMatching(/^Begin with the question it asks\.Agent, /),
    ]);
    expect(list('Facts')).toEqual(['The committee meets on Mondays']);
    expect(list('Entities')).toEqual(['Ada person', 'The hall']);
    expect(container.textContent).not.toMatch(/83|%|extraction/);
  });

  it('says so when nothing relevant was found', () => {
    render(<MemoryInjectionBlock facts={[]} entities={[]} relevantTurns={[]} queryUsed={QUESTION} />);
    expect(screen.getByText('nothing relevant')).toBeInTheDocument();
    fireEvent.click(screen.getByText('Memory'));
    expect(screen.getByText('Memory holds nothing that fits.')).toBeInTheDocument();
    expect(screen.queryByRole('list')).toBeNull();
  });
});
