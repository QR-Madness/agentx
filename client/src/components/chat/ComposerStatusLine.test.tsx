import { describe, it, expect } from 'vitest';
import { render } from '@testing-library/react';
import { ComposerStatusLine } from './ComposerStatusLine';

const context = { label: '12% context', warn: false, title: 'Context: 1,200 / 10,000 tokens' };

function line(ui: React.ReactElement) {
  const { container } = render(ui);
  const row = container.querySelector('.input-stats');
  if (!row) throw new Error('the status line did not render');
  return row;
}

describe('ComposerStatusLine', () => {
  it('stands empty at rest, so the row keeps its place', () => {
    const row = line(<ComposerStatusLine draftLength={0} expanded={false} isMobile={false} />);
    expect(row.textContent).toBe('');
    expect(row.querySelector('.input-stats-hint')).toBeNull();
    expect(row.querySelector('.input-stats-figures')).not.toBeNull();
  });

  it('shows the size of a draft and the key hint once there is one', () => {
    const row = line(<ComposerStatusLine draftLength={25} expanded={false} isMobile={false} />);
    expect(row.querySelector('.input-stats-hint')?.textContent).toBe('Shift+Enter for a new line');
    expect(row.querySelector('.input-stats-figures')?.textContent).toBe('25 chars · ~7 tokens');
  });

  it('counts one as one', () => {
    const row = line(<ComposerStatusLine draftLength={1} expanded={false} isMobile={false} />);
    expect(row.querySelector('.input-stats-figures')?.textContent).toBe('1 char · ~1 token');
  });

  it('gives the send key in the expanded box and no key on a phone', () => {
    const expanded = line(<ComposerStatusLine draftLength={25} expanded isMobile={false} />);
    expect(expanded.querySelector('.input-stats-hint')?.textContent).toBe('Ctrl+Enter to send');
    const phone = line(<ComposerStatusLine draftLength={25} expanded={false} isMobile />);
    expect(phone.querySelector('.input-stats-hint')).toBeNull();
    expect(phone.querySelector('.input-stats-figures')?.textContent).toBe('25 chars · ~7 tokens');
  });

  it('keeps context usage at rest, with no separator of its own', () => {
    const row = line(
      <ComposerStatusLine draftLength={0} expanded={false} isMobile={false} context={context} />,
    );
    // The dot between figures is the stylesheet's; alone, the figure starts the line.
    expect(row.textContent).toBe('12% context');
    expect(row.querySelector('[title="Context: 1,200 / 10,000 tokens"]')).not.toBeNull();
  });

  it('puts each figure in an element of its own, for the stylesheet to separate', () => {
    const row = line(
      <ComposerStatusLine draftLength={8} expanded={false} isMobile={false} context={context}>
        <button type="button">state: 2 goals</button>
      </ComposerStatusLine>,
    );
    const figures = row.querySelector('.input-stats-figures');
    expect(Array.from(figures?.children ?? []).map((el) => el.textContent)).toEqual([
      '8 chars · ~2 tokens',
      '12% context',
      'state: 2 goals',
    ]);
  });

  it('warns on a very long draft and on a nearly full context', () => {
    const row = line(
      <ComposerStatusLine
        draftLength={4001}
        expanded={false}
        isMobile={false}
        context={{ ...context, label: '91% context', warn: true }}
      />,
    );
    const [draft, usage] = Array.from(row.querySelector('.input-stats-figures')?.children ?? []);
    expect(draft.className).toBe('warning');
    expect(usage.className).toBe('warning');
    const short = line(<ComposerStatusLine draftLength={4000} expanded={false} isMobile={false} />);
    expect(short.querySelector('.warning')).toBeNull();
  });
});
