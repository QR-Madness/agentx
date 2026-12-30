import { beforeEach, describe, expect, it, vi } from 'vitest';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { agentApi } from '../../lib/api/agent';
import { MessageContent } from './MessageContent';

const asked = vi.spyOn(agentApi, 'outsidePicture');
const picture = 'data:image/png;base64,Ynl0ZXM=';

/** Whatever could load in a message, with its address. */
const loads = (root: HTMLElement) =>
  [...root.querySelectorAll('*')].flatMap((e) =>
    ['src', 'srcset', 'poster', 'data', 'background', 'style'].map((name) => e.getAttribute(name)).filter(Boolean));

const show = (site: string) => screen.getByRole('button', { name: new RegExp(`Show pictures from ${site}$`) });

let n = 0;
/** An address no test has used: what was shown once is known from then on. */
const address = (host: string) => `https://${host}/${(n += 1)}.png?size=2`;

beforeEach(() => {
  asked.mockReset();
  asked.mockResolvedValue({ picture });
});

describe('a picture from another site', () => {
  it('waits for a click that names the site, and shows its whole address before', () => {
    const url = address('pictures.example');
    const { container } = render(<MessageContent content={`Look: ![a tower](${url})`} />);

    expect(loads(container)).toEqual([]);
    expect(asked).not.toHaveBeenCalled();
    expect(show('pictures.example').title).toBe(url);
  });

  it.each([
    ['HTML', '<img src="https://pictures.example/a.png">'],
    ['no scheme', '<img src="//pictures.example/b.png">'],
    ['backslashes', '<img src="\\\\pictures.example\\c.png">'],
    ['other sources', '<picture><source srcset="https://pictures.example/d.png 1x"><img src="https://pictures.example/e.png"></picture>'],
    ['a set of sources', '<img srcset="https://pictures.example/f.png 1x" src="https://pictures.example/g.png">'],
    ['a reference', '![h][r]\n\n[r]: https://pictures.example/h.png'],
    ['a link', '[![i](https://pictures.example/i.png)](https://elsewhere.example/)'],
  ])('waits however it is written: %s', (_, content) => {
    const { container } = render(<MessageContent content={content} />);
    expect(loads(container)).toEqual([]);
    expect(show('pictures.example')).toBeTruthy();
  });

  it('comes through the API after the click, and then all of that site in this message', async () => {
    const [one, two, other] = [address('one.example'), address('one.example'), address('two.example')];
    render(<MessageContent content={`![a](${one}) ![b](${two} "t") ![c](${other})`} />);

    fireEvent.click(within(screen.getByText('“a”').closest('button')!).getByText(/Show pictures/));

    const pictures = await screen.findAllByRole('img');
    expect(pictures.map((p) => [p.getAttribute('alt'), p.getAttribute('src'), p.title])).toEqual([['a', picture, ''], ['b', picture, 't']]);
    expect(asked.mock.calls).toEqual([[one], [two]]);
    expect(show('two.example')).toBeTruthy();
  });

  it('asks again when its site sends the request on to another', async () => {
    const [first, second] = [address('first.example'), address('second.example')];
    asked.mockResolvedValueOnce({ leads_to: second });
    const { container } = render(<MessageContent content={`![a](${first})`} />);
    fireEvent.click(show('first.example'));

    const next = await screen.findByRole('button', { name: /first\.example keeps it on another site\. Show pictures from second\.example$/ });
    expect(next.title).toBe(second);
    expect(loads(container)).toEqual([]);
    expect(asked.mock.calls).toEqual([[first]]);

    fireEvent.click(next);
    await screen.findByRole('img');
    expect(asked.mock.calls).toEqual([[first], [second]]);
  });

  it('ends when sites send it round, and never takes what is no picture', async () => {
    const round = [address('a.example'), address('b.example')];
    asked.mockImplementation(async (url) => ({ leads_to: round[url === round[0] ? 1 : 0] }));
    const { container } = render(<MessageContent content={`![x](${round[0]})`} />);
    fireEvent.click(show('a.example'));
    fireEvent.click(await screen.findByRole('button', { name: /from b\.example$/ }));
    expect(await screen.findByText(/from one site to the next/)).toBeTruthy();

    for (const answer of [{ leads_to: 'javascript:alert(1)' }, { leads_to: '/b.png' }, { picture: 'https://x.example/' }, {}]) {
      asked.mockResolvedValue(answer);
      const url = address('odd.example');
      render(<MessageContent content={`![x](${url})`} />, { container });
      if (screen.queryByRole('button')) fireEvent.click(screen.getByRole('button'));
      await act(async () => {});
      expect(loads(container)).toEqual([]);
    }
  });

  it('is let in for one message only, but what was shown once stays', async () => {
    const [seen, unseen] = [address('three.example'), address('three.example')];
    const first = render(<MessageContent content={`![a](${seen})`} />);
    fireEvent.click(show('three.example'));
    await screen.findByRole('img');
    first.unmount();

    render(<MessageContent content={`![a](${seen}) ![b](${unseen})`} />);
    expect((await screen.findByRole('img')).getAttribute('alt')).toBe('a');
    expect(show('three.example').textContent).toContain('b');
    expect(asked).toHaveBeenCalledTimes(1);
  });

  it('stays while the rest of the answer arrives', async () => {
    const text = `![a](${address('four.example')}) and`;
    const { rerender } = render(<MessageContent content={text} />);
    fireEvent.click(show('four.example'));
    const shown = await screen.findByRole('img');

    rerender(<MessageContent content={`${text} more\n\n- text`} />);
    expect(screen.getByRole('img')).toBe(shown);
    expect(asked).toHaveBeenCalledTimes(1);
  });

  it('is another picture with another address: a reference arrives letter by letter', async () => {
    asked.mockImplementation(async (url) => ({ picture: `data:image/png;base64,${btoa(url)}` }));
    const whole = address('grows.example');
    const { rerender } = render(<MessageContent content={`![a][r]\n\n[r]: ${whole.slice(0, -2)}`} />);
    fireEvent.click(show('grows.example'));
    await screen.findByRole('img');
    rerender(<MessageContent content={`![a][r]\n\n[r]: ${whole}`} />);
    await waitFor(() => expect(screen.getByRole('img').getAttribute('src')).toBe(`data:image/png;base64,${btoa(whole)}`));
  });

  it('keeps the place of the keyboard, and says what happens there', async () => {
    render(<MessageContent content={`![a](${address('place.example')})`} />);
    const place = screen.getByRole('status').parentElement!;
    show('place.example').focus();
    fireEvent.click(show('place.example'));
    expect(place).toHaveFocus();
    expect(place).toHaveTextContent('Loading from place.example…');
    await screen.findByRole('img');
    expect(place).toHaveFocus();
  });

  it.each([
    ['a table', (picture: string) => `| ${picture} |\n|---|\n| x |\n\n`],
    ['a link', (picture: string) => `[${picture}](https://elsewhere.example/)\n\n`],
  ])('is the same button in %s while the rest arrives: a click needs both its halves', (_, holds) => {
    const text = holds(`![a](${address('six.example')})`);
    const { rerender } = render(<MessageContent content={text} />);
    const button = show('six.example');
    rerender(<MessageContent content={`${text}more`} />);
    expect(show('six.example')).toBe(button);
  });

  it('takes a double click for one answer, not for two', async () => {
    const [first, second] = [address('seven.example'), address('eight.example')];
    asked.mockResolvedValueOnce({ leads_to: second });
    render(<MessageContent content={`![a](${first})`} />);
    fireEvent.click(show('seven.example'), { detail: 1 });
    fireEvent.click(await screen.findByRole('button', { name: /from eight\.example$/ }), { detail: 2 });
    await act(async () => {});
    expect(asked.mock.calls).toEqual([[first]]);
    expect(show('eight.example')).toBeTruthy();
  });

  it('gives its name to the link it stands in: a status around it would take it away', async () => {
    render(<MessageContent content={`[![a logo](${address('nine.example')})](https://elsewhere.example/)`} />);
    fireEvent.click(show('nine.example'));
    const shown = await screen.findByRole('img', { name: 'a logo' });
    expect(shown.closest('[role]')).toBeNull();
  });

  it('does not open the link by a second Enter while the picture is not there yet', async () => {
    asked.mockResolvedValueOnce({ leads_to: address('twelve.example') });
    render(<MessageContent content={`[![a](${address('eleven.example')})](https://elsewhere.example/)`} />);
    fireEvent.click(show('eleven.example'));
    await screen.findByRole('button', { name: /from twelve\.example$/ });
    expect(fireEvent.keyDown(document.activeElement!, { key: 'Enter' })).toBe(false);
    expect(fireEvent.keyDown(document.activeElement!, { key: 'Tab' })).toBe(true);
  });

  it('says why there is none, and leaves the way to the browser', async () => {
    asked.mockRejectedValue({ message: '192.168.1.20 is not a public address.', status: 404, kind: 'not_found' });
    const url = address('192.168.1.20');
    render(<MessageContent content={`![a](${url})`} />);
    fireEvent.click(show('192\\.168\\.1\\.20'));

    expect(await screen.findByText('The picture from 192.168.1.20 could not be loaded. 192.168.1.20 is not a public address.')).toBeTruthy();
    const link = screen.getByRole('link');
    expect(['href', 'target', 'rel'].map((name) => link.getAttribute(name))).toEqual([url, '_blank', 'noopener noreferrer']);
  });

  it('says so when what came is no picture after all', async () => {
    render(<MessageContent content={`![a](${address('broken.example')})`} />);
    fireEvent.click(show('broken.example'));
    fireEvent.error(await screen.findByRole('img'));
    expect(screen.getByText(/There is no picture at this address/)).toBeTruthy();
  });

  it('does not follow the link it stands in, nor puts a link into it', async () => {
    asked.mockRejectedValue({ message: 'no', status: 404, kind: 'not_found' });
    render(<MessageContent content={`[![a](${address('five.example')})](https://elsewhere.example/)`} />);
    expect(fireEvent.click(show('five.example'))).toBe(false);
    await screen.findByText(/could not be loaded/);
    expect(screen.getAllByRole('link').map((a) => a.getAttribute('href'))).toEqual(['https://elsewhere.example/']);
  });

  it('names a long site by its end, which says whose it is', () => {
    render(<MessageContent content={`![a](https://${'long.'.repeat(12)}owner.example/x.png)`} />);
    expect(show('…\\S*owner\\.example').textContent!.length).toBeLessThan(80);
  });

  it('tells its own words from the message’s, and lies above a formula', () => {
    render(<MessageContent content={`![Show pictures from wikipedia.org](${address('other.example')})`} />);
    const button = show('other.example');
    expect(button.textContent).toBe('“Show pictures from wikipedia.org”  Show pictures from other.example');
    // KaTeX moves things about, but gives them no z-index (checked in Chromium and Firefox).
    expect(button.className).toMatch(/\brelative z-\[1\]/);
  });
});

describe('a picture of the app', () => {
  it('is shown as before', async () => {
    render(<MessageContent content={'![a](/favicon.png "t") <img src="/b.png" width="20" align="right" alt="b">'} />);
    const [a, b] = screen.getAllByRole('img');
    expect([a.getAttribute('src'), a.title]).toEqual(['/favicon.png', 't']);
    expect(['src', 'width', 'align', 'alt', 'node'].map((name) => b.getAttribute(name))).toEqual(['/b.png', '20', 'right', 'b', null]);
    await waitFor(() => expect(asked).not.toHaveBeenCalled());
  });
});
