import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { SettingsNav } from './SettingsNav';

describe('SettingsNav', () => {
  it('leads on to Connectors & Tools, below Overview and when it is searched for', async () => {
    const onOpenTools = vi.fn();
    render(<SettingsNav activeSection="overview" onSectionChange={vi.fn()} onOpenTools={onOpenTools} />);
    const names = () => screen.getAllByRole('button').map(b => b.textContent);
    expect(names().slice(0, 2)).toEqual(['Overview', 'Connectors & Tools']);
    const search = screen.getByPlaceholderText('Search settings...');
    for (const words of ['mcp', 'Connectors & T', 'skills']) {
      await userEvent.clear(search);
      await userEvent.type(search, words);
      expect(names()).toContain('Connectors & Tools');
    }
    await userEvent.click(screen.getByRole('button', { name: 'Connectors & Tools' }));
    expect(onOpenTools).toHaveBeenCalledOnce();
    await userEvent.clear(search);
    await userEvent.type(search, 'temperature');
    expect(names()).not.toContain('Connectors & Tools');
  });
});
