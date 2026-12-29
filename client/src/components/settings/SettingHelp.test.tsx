import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import { SettingHelp } from './SettingHelp';

describe('SettingHelp', () => {
  afterEach(cleanup);

  it('shows the marks of a help text as what they mean', () => {
    render(<SettingHelp label="Extraction model" help={{
      summary: 'Reads what you say.',
      how: '`inherit` follows the **Fast Utility** role. It is felt on *every* message, 2 * 3 times.',
    }} />);
    fireEvent.click(screen.getByRole('button', { name: 'About Extraction model' }));
    const body = screen.getByText(/follows the/);
    expect(body).toHaveTextContent('inherit follows the Fast Utility role. It is felt on every message, 2 * 3 times.');
    expect([...body.children].map(child => [child.localName, child.textContent])).toEqual([
      ['code', 'inherit'], ['strong', 'Fast Utility'], ['em', 'every'],
    ]);
  });
});
