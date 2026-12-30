import { describe, it, expect, vi } from 'vitest';
import { render } from '@testing-library/react';
import katex from 'katex';
import { MessageContent, normalizeMathDelimiters } from './MessageContent';
import styles from './MessageContent.css?raw';

/**
 * Locks the markdown plugin-ordering contract: rehype-raw (raw HTML like
 * `<br/>`), rehype-sanitize (formatting only), rehype-katex (math), and
 * rehype-highlight (code) must all keep working together. If the plugin order
 * regresses, one of these breaks.
 */
describe('MessageContent', () => {
  it('renders raw <br/> inside a table cell as a line break', () => {
    const { container } = render(
      <MessageContent content={'| Col |\n| --- |\n| a<br/>b |'} />
    );
    expect(container.querySelector('table')).toBeTruthy();
    expect(container.querySelector('td br')).toBeTruthy();
  });

  it('still renders inline math via KaTeX', () => {
    const { container } = render(<MessageContent content={'mass-energy $x^2$ here'} />);
    expect(container.querySelector('.katex')).toBeTruthy();
  });

  it('still highlights fenced code', () => {
    const { container } = render(
      <MessageContent content={'```js\nconst x = 1;\n```'} />
    );
    expect(container.querySelector('pre code .hljs-keyword')?.textContent).toBe('const');
  });

  it('renders inline math with \\( \\) delimiters via KaTeX', () => {
    const { container } = render(<MessageContent content={'energy \\(E = mc^2\\) here'} />);
    expect(container.querySelector('.katex')).toBeTruthy();
  });

  it('renders display math with \\[ \\] delimiters via KaTeX', () => {
    const { container } = render(<MessageContent content={'\\[ \\int_0^1 x\\,dx \\]\n\n$$\nE = mc^2\n$$'} />);
    expect(container.querySelector('.katex')).toBeTruthy();
    expect(container.querySelector('.katex-display')).toBeTruthy();
  });
});

describe('formulas', () => {
  // Our `katex` is there for its stylesheet alone; rehype-katex draws with its own. 0.18 renamed
  // the classes, and with the newer stylesheet a box was a stroke through the number.
  it('are drawn with the classes that the stylesheet knows', () => {
    const formula = '\\boxed{x^2} + \\sqrt{y} + \\overline{ab}';
    const classes = (root: Element) => [...new Set([...root.querySelectorAll('.katex-html *')].flatMap(e => [...e.classList]))].sort();
    const own = document.createElement('div');
    own.innerHTML = katex.renderToString(formula);
    expect(classes(own).length).toBeGreaterThan(10);
    expect(classes(render(<MessageContent content={`$${formula}$`} />).container)).toEqual(classes(own));
  });
});

describe('a formula of several lines', () => {
  it.each([
    ['by itself', '\\[\n\\begin{align*}\na &= b \\\\\nc &= d\n\\end{align*}\n\\]'],
    ['with a number', '\\[\na = b\n+ c \\tag{1}\n\\],'],
    ['in a list', '1. First\n   \\[\na = b\n- c\n\\]\n2. Second'],
    ['behind a number that begins no list', 'Exercise\n2. \\[\na\n= b\n\\]'],
    ['in a quote', '> \\[\n> a\n> > b\n> \\]\n> so'],
    ['with words around it', 'So: \\[\na\n= b\n\\] where'],
  ])('is a display formula, and the text behind it stays: %s', (_, text) => {
    const { container: c } = render(<MessageContent content={`Before\n\n${text}\n\nAfter **bold**.`} />);
    expect([c.querySelectorAll('.katex-display').length, c.querySelectorAll('.katex-error').length]).toEqual([1, 0]);
    expect(c.querySelector('strong')?.textContent).toBe('bold');
  });

  it('leaves the other formulas inside the text', () => {
    const { container: c } = render(<MessageContent content={'So $a$, \\(b\\), $$c$$, \\[ d \\] and $$$$$ e $$$$$ hold, and $$$ is dear.'} />);
    expect([c.querySelectorAll('.katex').length, c.querySelectorAll('.katex-display').length]).toEqual([5, 0]);
  });
});

describe('HTML in a message', () => {
  const html = (content: string) => render(<MessageContent content={content} />).container;

  it('keeps formatting', () => {
    const c = html('<details><summary>More</summary>text</details>\n\nH<sub>2</sub>O, x<sup>2</sup>, <kbd>Ctrl</kbd>, <b>bold</b>, <mark>marked</mark>, <u>underlined</u>, <small>small</small>');
    for (const tag of ['details summary', 'sub', 'sup', 'kbd', 'b', 'mark', 'u', 'small']) expect(c.querySelector(tag), tag).toBeTruthy();
  });

  it.each([
    ['a script', '<script>window.x = 1</script>', 'script'],
    ['a frame', '<iframe srcdoc="<p>x</p>"></iframe>', 'iframe'],
    ['an embedded object', '<object data="x"></object><embed src="x">', 'object, embed'],
    ['a form', '<form action="https://example.test"><input name="q"><textarea></textarea><select></select><button>Go</button></form>', 'form, button, textarea, select, input:not([type=checkbox])'],
    ['a window', '<dialog open>x</dialog>', 'dialog'],
    ['a player', '<video src="https://example.test/x.mp4"></video><audio src="https://example.test/x.mp3"></audio>', 'video, audio'],
    ['a style sheet', '<style>.nav-pill { display: none }</style>', 'style'],
    ['a page setting', '<base href="https://example.test"><meta http-equiv="refresh"><link rel="stylesheet" href="x">', 'base, meta, link'],
    ['a drawing', '<svg><a href="https://example.test"><text>x</text></a></svg>', 'svg'],
  ])('drops %s', (_, content, selector) => {
    const c = html(`before\n\n${content}\n\nafter`);
    expect(c.querySelector(selector)).toBeNull();
    expect(c.textContent).toContain('before');
    expect(c.textContent).toContain('after');
    expect(c.textContent).not.toMatch(/window\.x|nav-pill/);
  });

  it('drops what an allowed element could carry: styles, classes, ids, names, keys and addresses that run code', () => {
    const c = html('<b id="root" class="fixed" style="position:fixed" title="kept" accesskey="s" tabindex="1">x</b> <i id="not-user-content-x">i</i> <a href="javascript:alert(1)">y</a> <img src="data:text/html,x" name="body" alt="z">');
    const b = c.querySelector('b')!;
    expect([b.id, b.className, b.getAttribute('style'), b.title]).toEqual(['', '', null, 'kept']);
    expect(c.querySelector('a')!.getAttribute('href')).toBeFalsy();
    expect(c.querySelector('img')!.getAttribute('src')).toBeFalsy();
    expect(c.querySelector('[name], [accesskey], [tabindex], [id]')).toBeNull();
  });

  it('gives a formula no links, images, ids or styles', () => {
    const c = html('$\\href{https://example.test}{a}$ $\\includegraphics{https://example.test/x.png}$ $\\htmlId{root}{b}$ $\\htmlStyle{position:fixed}{c}$ $x^2$');
    expect(c.querySelector('.katex')).toBeTruthy();
    expect(c.querySelector('a, img, [id], [style*="fixed"]')).toBeNull();
  });

  it.each([
    ['https://example.test', '_blank'], ['//example.test/x', '_blank'], ['/settings', '_blank'], ['#user-content-x', null],
  ])('opens %s without replacing the app', (href, target) => {
    expect(html(`<a href="${href}">x</a>`).querySelector('a')!.getAttribute('target')).toBe(target);
  });

  it('gives an empty link no address, which would load the app again', () => {
    expect(html('[x]()').querySelector('a')!.hasAttribute('href')).toBe(false);
  });

  it.each([
    ['a field in a drawing', '<svg><input>x</input></svg>'],
    ['a template in a drawing', '<svg><template></template></svg>'],
    ['thousands of nested quotes', '>'.repeat(4000)],
  ])('shows %s, which cannot be rendered, as it was written', (_, broken) => {
    const quiet = vi.spyOn(console, 'error').mockImplementation(() => {});
    expect(html(`${broken}\n\nafter`).textContent).toBe(`${broken}\n\nafter`);
    quiet.mockRestore();
  });

  it('tries again once the text has changed, as it does while an answer arrives', () => {
    const quiet = vi.spyOn(console, 'error').mockImplementation(() => {});
    const { container, rerender } = render(<MessageContent content={'Never write `<svg><template>'} />);
    rerender(<MessageContent content={'Never write `<svg><template>`, **ever**'} />);
    expect(container.querySelector('strong')?.textContent).toBe('ever');
    quiet.mockRestore();
  });

  it('leaves code that shows HTML as it is', () => {
    const c = html('`<iframe>` and\n\n```html\n<script>x</script>\n```');
    expect(c.textContent).toContain('<iframe>');
    expect(c.querySelector('pre code')!.textContent).toContain('<script>x</script>');
  });

  it('keeps a footnote and its note linked both ways, and a task list its boxes', () => {
    const c = html('A claim[^1].\n\n- [x] done\n\n[^1]: The source.');
    const links = [...c.querySelectorAll('a[href^="#"]')].map(a => a.getAttribute('href')!.slice(1));
    expect(links.length).toBe(2);
    for (const id of links) expect(c.querySelector(`[id="${id}"]`), id).toBeTruthy();
    expect(c.querySelector('input[type=checkbox]')).toBeTruthy();
  });

  it("leads from a footnote to its own message's note", () => {
    const { container: c } = render(<><MessageContent content={'One[^1].\n\n[^1]: First.'} /><MessageContent content={'Two[^1].\n\n[^1]: Second.'} /></>);
    const notes = [...c.querySelectorAll('sup a')].map(a => c.querySelector(`[id="${a.getAttribute('href')!.slice(1)}"]`)?.textContent);
    expect(notes.map(n => n?.trim().split('.')[0])).toEqual(['First', 'Second']);
  });
});

describe('normalizeMathDelimiters', () => {
  it('converts \\( \\) to $ and \\[ \\] to $$', () => {
    expect(normalizeMathDelimiters('a \\(x^2\\) b')).toBe('a $x^2$ b');
    expect(normalizeMathDelimiters('\\[ y \\]')).toBe('$$y$$');
  });

  it.each<[string, string, string]>([
    ['by itself', 'So\n\n\\[\na &= b \\\\[4pt]\nc\n\\]\n\nthen', 'So\n\n$$$$$$$a &= b \\\\[4pt] c$$$$$$$\n\nthen'],
    ['with empty lines', '\\[\n\na\n\nb\n\n\\]', '$$$$$$$a b$$$$$$$'],
    ['with a full stop', '\\[\na\nb\n\\].', '$$$$$$$a b.$$$$$$$'],
    ['with words behind it', '\\[ a\nb \\] where', '$$$$$$$a b$$$$$$$ where'],
    ['with words in front of it', 'So: \\[\na\n- b\n\\]\nholds', 'So: $$$$$$$a - b$$$$$$$\nholds'],
    ['with comments', '\\[\na % first\n= 5\\% \\\\% second\n% third\nb\n\\]', '$$$$$$$a = 5\\% \\\\ b$$$$$$$'],
    ['in a list', '1. First\n   \\[\na\n- b\n\\]\n2. Next', '1. First\n   $$$$$$$a - b$$$$$$$\n2. Next'],
    ['that begins a list item', 'So\n- 2. \\[ a\nb \\]\n- c', 'So\n- 2. $$$$$$$a b$$$$$$$\n- c'],
    ['behind a number that begins no list', 'Exercise\n2. \\[\na\nb\n\\]', 'Exercise\n2. $$$$$$$a b$$$$$$$'],
    ['in a quote, with a line that begins with the sign >', '> \\[\n> a\n> > b\n> \\]', '> $$$$$$$a > b$$$$$$$'],
    ['in a quote in a list', '- > \\[ a\n  > b \\]', '- > $$$$$$$a b$$$$$$$'],
    ['with the line ends of Windows', 'So: \\[\r\na\r\nb\r\n\\]\r\n\r\nthen', 'So: $$$$$$$a b$$$$$$$\r\n\r\nthen'],
    ['behind code', 'Run `x` or\n```\ny\n```\n\\[\na\nb\n\\]', 'Run `x` or\n```\ny\n```\n$$$$$$$a b$$$$$$$'],
    ['behind a fence of four backticks, which keeps its lines', '````md\n```tex\n\\[\na\nb\n\\]\n```\n````\n\\[\na\nb\n\\]', '````md\n```tex\n\\[\na\nb\n\\]\n```\n````\n$$$$$$$a b$$$$$$$'],
    ['in front of a fence of tildes', '\\[\na\nb\n\\]\n~~~\nx\n~~~', '$$$$$$$a b$$$$$$$\n~~~\nx\n~~~'],
    ['in front of a fence that is still open', '\\[\na\nb\n\\]\n```tex\nx', '$$$$$$$a b$$$$$$$\n```tex\nx'],
  ])('puts a display formula of several lines on one line %s', (_, text, expected) => {
    expect(normalizeMathDelimiters(text)).toBe(expected);
  });

  it.each<[string, string, string]>([
    ['one line', '\\[\nx\n\\].', '$$x$$.'],
    ['a sentence', 'so \\[ a\nb \\], and', 'so $$a\nb$$, and'],
    ['a table', '| \\[ a\nb \\] |', '| $$a\nb$$ |'],
    ['the line of code', '`x` \\[\na\nb\n\\]', '`x` $$a\nb$$'],
    ['brackets in words', '- Type \\[\n- Then x\n- Type \\]', '- Type $$- Then x\n- Type$$'],
    ['brackets that were only escaped', '- \\[ ] open\n\nSo \\[ x \\]', '- $$] open\n\nSo \\[ x$$'],
    ['nothing but comments', '\\[\n% a\n% b\n\\]', '$$% a\n% b$$'],
    ['a fence that is still open', '- ```tex\n  \\[\n  a\n  b\n  \\]', '- ```tex\n  $$a\n  b$$'],
    ['a fence of tildes', '- > ~~~\n  > x `y`\n  > \\[ a\n  > b \\]', '- > ~~~\n  > x `y`\n  > $$a\n  > b$$'],
  ])('leaves the lines alone in %s', (_, text, expected) => {
    expect(normalizeMathDelimiters(text)).toBe(expected);
  });

  it('leaves backslash-bracket sequences inside code untouched', () => {
    expect(normalizeMathDelimiters('`\\(x\\)`')).toBe('`\\(x\\)`');
    expect(normalizeMathDelimiters('```\n\\[x\\]\n```')).toBe('```\n\\[x\\]\n```');
  });

  it('leaves existing $-delimited math alone', () => {
    expect(normalizeMathDelimiters('$x^2$ and $$y$$')).toBe('$x^2$ and $$y$$');
  });

  it('escapes currency $ so it does not collide with math delimiters', () => {
    expect(normalizeMathDelimiters('It costs $20 to run \\[\\frac{a}{b}\\].'))
      .toBe('It costs \\$20 to run $$\\frac{a}{b}$$.');
    // $$ display delimiters are left intact
    expect(normalizeMathDelimiters('$$y=2$$')).toBe('$$y=2$$');
  });
});

describe('MessageContent currency + math', () => {
  it('does not blank the message when currency mixes with math', () => {
    const { container } = render(
      <MessageContent content={'It costs $20 to compute \\(x^2\\).'} />
    );
    // math still renders…
    expect(container.querySelector('.katex')).toBeTruthy();
    // …and the currency text survives
    expect(container.textContent).toContain('$20');
  });
});

// Checked in Chromium, Firefox and WebKitGTK with 182 messages: nothing of an ordinary one is cut, nor a focus ring.
describe('a message draws between its own top and bottom only', () => {
  const css = styles.replace(/\/\*[^]*?\*\//g, '');
  const onScreen = css.replace(/@media[^{]*\{(?:[^{}]*\{[^{}]*\})*[^{}]*\}/g, '');
  const cuts = [...onScreen.matchAll(/([^{}]+)\{([^{}]*clip-path:[^{}]*)\}/g)]
    .map(([, selector, body]) => [selector.trim(), /clip-path:\s*([^;]+);/.exec(body)?.[1].trim()]);

  it('by one rule, which nothing further down takes back', () => {
    expect(cuts).toEqual([['.message-content-markdown', 'inset(-.8em -100vw)']]);
  });

  it('and ends below a picture that floats in it, which would be cut otherwise', () => {
    expect(onScreen).toMatch(/\.message-content-markdown::after\s*\{[^}]*clear: both;/);
  });

  it('and is whole on paper', () => {
    expect(css).toMatch(/@media print\s*\{\s*\.message-content-markdown\s*\{\s*clip-path: none;/);
  });
});
