import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeRaw from 'rehype-raw';
import rehypeSanitize, { defaultSchema, type Options as SanitizeSchema } from 'rehype-sanitize';
import rehypeHighlight from 'rehype-highlight';
import rehypeKatex from 'rehype-katex';
import { Copy, Check } from 'lucide-react';
import { stripThinkingTags } from '../../lib/messages';
import { ErrorBoundary } from '../ErrorBoundary';
import { InLink, MessagePicture, MessagePictures } from './MessagePicture';
import 'katex/dist/katex.min.css';
import './MessageContent.css';

interface MessageContentProps {
  content: string;
  className?: string;
}

/**
 * The HTML that a message may hold: formatting, by the library's list (it follows GitHub's)
 * and a few plain elements more. A message can repeat text from anywhere (a web page, a
 * document, a tool's answer), so nothing in it may act on the app. An id or a name could
 * stand in for one of the page's own objects, and `accesskey` and `tabindex` take a key or a
 * place from them: only the ids of footnotes stay, which are made below. A picture has one
 * address, the one that `MessagePicture` asks about, so `<picture>` loses its other sources.
 */
const withheld = new Set<unknown>(['id', 'name', 'accessKey', 'tabIndex']);
const anyElement = (defaultSchema.attributes?.['*'] ?? []).filter(name => !withheld.has(name));
const MESSAGE_HTML: SanitizeSchema = {
  ...defaultSchema,
  tagNames: [
    ...(defaultSchema.tagNames ?? []).filter(name => name !== 'picture' && name !== 'source'),
    'abbr', 'caption', 'cite', 'figcaption', 'figure', 'mark', 'small', 'u', 'wbr',
  ],
  attributes: {
    ...defaultSchema.attributes,
    '*': [...anyElement, ['id', /^user-content-/, 'footnote-label']],
    code: [['className', /^language-./, 'math-display']],
  },
  clobber: [],
  strip: ['script', 'style'],
};

/** What stands around a display formula for `displayFormulas`: more dollars than a price level has. */
const DISPLAY = '$$$$$$$';
/** The blanks and the marks of quotes and lists that a line begins with. */
const MARKS = String.raw`^(?:[ \t>]|(?:[-*+]|\d{1,9}[.)])[ \t])*`;
const LINE_START = new RegExp(MARKS);
/**
 * Where code may begin that `normalizeMathDelimiters` does not cut out: a fence of tildes, or one of
 * three backticks that is still open, of which the cutting leaves the last.
 */
const PERHAPS_CODE = new RegExp(`${MARKS}~~~|^\``, 'm');

/**
 * A `\[ \]` formula of several lines, on one. With `$$` right beside it, its first line would be a
 * fence for remark-math, which takes the rest of the message for the formula, and a line that
 * begins with a minus would be a list. On one line it is neither, and nothing around it moves.
 *
 * '' if it should stay as it is: when `\[` neither opens its line nor ends it with `\]` at the start
 * of another, for it may stand in a sentence, where remark-math reads it right; and when there is a
 * second `\[` inside, for then the first was only an escaped bracket.
 */
function onOneLine(body: string, before: string): string {
  const marks = LINE_START.exec(before)![0];
  const signsAlone = /^[ \t\r]*\n[^]*\n[ \t>]*$/.test(body);
  if ((marks !== before && !signsAlone) || /(?<!\\)\\\[/.test(body)) return '';
  const quote = new RegExp(`^(?:[ \\t]*>){0,${marks.split('>').length - 1}}`);
  return body.split('\n')
    .map((line, i) => (i ? line.replace(quote, '') : line))
    .map(line => line.replace(/((?:^|[^\\])(?:\\\\)*)%.*/, '$1').trim()) // a comment would take the rest
    .filter(Boolean)
    .join(' ');
}

type MarkdownNode = {
  type: string;
  children?: MarkdownNode[];
  position?: { start: { offset?: number } };
  data?: { hProperties?: { className?: string[] } };
};

/** Gives the formulas between `DISPLAY` lines of their own; remark-math shows them inside the text. */
function displayFormulas() {
  return (tree: MarkdownNode, file: { value: unknown }) => {
    const text = String(file.value);
    const look = (node: MarkdownNode) => {
      if (node.type === 'inlineMath' && text.startsWith(DISPLAY, node.position?.start.offset)) {
        node.data = { ...node.data, hProperties: { className: ['math-display'] } };
      }
      node.children?.forEach(look);
    };
    look(tree);
  };
}

/**
 * Convert LaTeX bracket delimiters to the dollar form `remark-math` understands.
 * Many models emit `\( ... \)` (inline) and `\[ ... \]` (display) instead of
 * `$ ... $` / `$$ ... $$`, which would otherwise render as plain text.
 *
 * Fenced code blocks and inline code spans are protected so we never rewrite
 * literal backslashes inside code samples.
 *
 * Also escapes currency-style `$` (a `$` directly before a digit, e.g. "$20")
 * to `\$` so remark-math doesn't treat it as a math delimiter — an unescaped
 * stray `$` collides with real `$...$` math and splits expressions, producing
 * KaTeX "Expected EOF, got '}'" errors.
 */
export function normalizeMathDelimiters(src: string): string {
  // Split on (and keep) fenced code blocks and inline code; odd-indexed
  // segments are the captured code spans and are left untouched.
  const segments = src.split(/(````[\s\S]*?````|```[\s\S]*?```|`[^`\n]*`)/g);
  let perhapsCode = false;
  return segments
    .map((seg, i) => {
      if (i % 2 === 1) return seg;
      const from = perhapsCode ? 0 : seg.search(PERHAPS_CODE);
      perhapsCode = from >= 0;
      return seg
        .replace(/\\\[([\s\S]+?)\\\]([.,;:]?)/g, (_m, body, mark, at) => {
          const formula = body.trim();
          const beside = `$$${formula}$$${mark}`;
          if (!formula.includes('\n') || (perhapsCode && from <= at)) return beside;
          const start = seg.lastIndexOf('\n', at) + 1;
          const line = start || !i ? onOneLine(body, seg.slice(start, at)) : ''; // else its line begins before the code
          return line ? `${DISPLAY}${line}${mark}${DISPLAY}` : beside;
        })
        .replace(/\\\(([\s\S]+?)\\\)/g, (_m, body) => `$${body.trim()}$`)
        // Escape currency $ (not already escaped, not part of $$).
        .replace(/(?<![\\$])\$(?=\d)/g, '\\$');
    })
    .join('');
}

const MessageContentImpl: React.FC<MessageContentProps> = ({ content, className = '' }) => {
  const [copiedCode, setCopiedCode] = React.useState<string | null>(null);
  // Think-tag strip is the render-level BACKSTOP: persistence, restore
  // mapping, and the live buffer all strip upstream, but content mapped
  // before those fixes survives in cached tabs — and rehype-raw turns a raw
  // <think> into an unknown DOM element (React error, observed live).
  const normalized = React.useMemo(
    () => normalizeMathDelimiters(stripThinkingTags(content, true)),
    [content],
  );
  // Every message numbers its footnotes from 1: with ids of its own, a link finds its own note.
  const footnotes = `user-content-${React.useId()}-`;

  const handleCopyCode = async (code: string) => {
    await navigator.clipboard.writeText(code);
    setCopiedCode(code);
    setTimeout(() => setCopiedCode(null), 2000);
  };

  return (
    <div className={`message-content-markdown ${className}`}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath, displayFormulas]}
        remarkRehypeOptions={{ clobberPrefix: footnotes }}
        // rehype-raw must run first so raw HTML (e.g. `<br/>` inside table
        // cells — the only way GFM tables express line breaks) is parsed into
        // the tree while the math-* element nodes from remark-math survive.
        // rehype-sanitize comes right after it, before the plugins whose own
        // markup is trusted: rehype-katex renders the math nodes, highlight
        // runs last on code.
        //
        // KaTeX runs non-strict and never throws: a malformed expression (or a
        // stray `$` from currency colliding with delimiters) renders its source
        // in a muted error colour instead of blanking the whole message red.
        // `trust` stays off: its commands would add links, images, ids and styles
        // after the cleaning.
        rehypePlugins={[
          rehypeRaw,
          [rehypeSanitize, MESSAGE_HTML],
          [rehypeKatex, { throwOnError: false, strict: false, trust: false, errorColor: 'var(--text-error, #f87171)' }],
          rehypeHighlight,
        ]}
        components={{
          img: MessagePicture,
          // Custom code block rendering with copy button
          pre({ children, ...props }) {
            const codeElement = React.Children.toArray(children).find(
              (child): child is React.ReactElement => 
                React.isValidElement(child) && child.type === 'code'
            );
            
            // eslint-disable-next-line @typescript-eslint/no-explicit-any
            const codeContent = (codeElement?.props as any)?.children?.toString() || '';
            
            return (
              <div className="code-block-wrapper">
                <button 
                  className="code-copy-btn"
                  onClick={() => handleCopyCode(codeContent)}
                  title="Copy code"
                >
                  {copiedCode === codeContent ? (
                    <Check size={14} />
                  ) : (
                    <Copy size={14} />
                  )}
                </button>
                <pre {...props}>{children}</pre>
              </div>
            );
          },
          // Style inline code
          code({ className, children, ...props }) {
            const isInline = !className;
            return (
              <code 
                className={`${className || ''} ${isInline ? 'inline-code' : ''}`} 
                {...props}
              >
                {children}
              </code>
            );
          },
          // A link opens in a new tab, whatever its form, or it would replace the app. Only
          // one into the page itself stays here (a footnote's); an empty one leads nowhere.
          a({ href, children, ...props }) {
            const leaves = !!href && !href.startsWith('#');
            return (
              <a 
                href={href || undefined} 
                target={leaves ? '_blank' : undefined}
                rel={leaves ? 'noopener noreferrer' : undefined}
                {...props}
              >
                <InLink.Provider value={true}>{children}</InLink.Provider>
              </a>
            );
          },
          // Style tables
          table({ children, ...props }) {
            return (
              <div className="table-wrapper">
                <table {...props}>{children}</table>
              </div>
            );
          },
        }}
      >
        {normalized}
      </ReactMarkdown>
    </div>
  );
};

/**
 * What can't be shown as Markdown is shown as it was written. Without this, one broken piece
 * of HTML in an answer took the whole page down, and again after every reload.
 */
const MessageContentOrText: React.FC<MessageContentProps> = (props) => (
  <ErrorBoundary
    resetKey={props.content}
    fallback={() => (
      <div className={`message-content-markdown whitespace-pre-wrap ${props.className ?? ''}`}>
        {stripThinkingTags(props.content, true)}
      </div>
    )}
  >
    <MessagePictures>
      <MessageContentImpl {...props} />
    </MessagePictures>
  </ErrorBoundary>
);

// Memoized: ReactMarkdown re-parses the AST on every render, which is
// expensive for any non-trivial message. The component only depends on
// `content` + `className` props (internal copy state is local), so shallow
// equality is exactly what we want.
export const MessageContent = React.memo(MessageContentOrText);

export default MessageContent;
