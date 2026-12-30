/**
 * A picture in a message. One from another site waits for a click that names the site: a message
 * can repeat what any page or document says, so showing it contacts nobody else. The page's policy
 * (index.html) holds such a picture back too, here and in all else that draws one (a diagram).
 *
 * The click lets in the site's pictures in this message, and the API fetches them. If a site sends
 * the request on to another one, that one is asked about in the same way.
 */

import {
  createContext, useContext, useEffect, useMemo, useRef, useState, type ComponentProps, type ReactNode,
} from 'react';
import { ImageIcon, ImageOff } from 'lucide-react';
import { apiErrorMessage } from '../../lib/api/errors';
import { isKnownPicture, resolveOutsidePicture } from '../../lib/mediaImage';

const LetIn = createContext<{ sites: ReadonlySet<string>; letIn: (site: string) => void }>({
  sites: new Set(),
  letIn: () => {},
});

/** Goes around one message: what the reader lets in counts for it alone. */
export function MessagePictures({ children }: { children: ReactNode }) {
  const [sites, setSites] = useState<ReadonlySet<string>>(() => new Set());
  const value = useMemo(
    () => ({ sites, letIn: (site: string) => setSites((known) => new Set(known).add(site)) }),
    [sites],
  );
  return <LetIn.Provider value={value}>{children}</LetIn.Provider>;
}

/** Goes around what a link holds: a link can't stand in another one. */
export const InLink = createContext(false);

/** The address, if it leads to another site than the app's own. */
function outside(src: string | undefined): URL | null {
  if (!src) return null;
  try {
    const url = new URL(src, window.location.href);
    return /^https?:$/.test(url.protocol) && url.origin !== window.location.origin ? url : null;
  } catch {
    return null;
  }
}

/** Of a long name the end says whose site it is. */
const siteName = (host: string) => (host.length > 48 ? `…${host.slice(-47)}` : host);

type Attributes = Omit<ComponentProps<'img'>, 'src'>;

export function MessagePicture({ src, node: _node, ...img }: ComponentProps<'img'> & { node?: unknown }) {
  const address = outside(src);
  if (!address) return <img {...img} src={src} alt={img.alt ?? ''} />;
  return <OutsidePicture key={address.href} address={address} img={img} />;
}

const ROW =
  'my-1 inline-flex max-w-full flex-wrap items-center justify-start gap-x-2 gap-y-0.5 rounded-lg border border-line ' +
  'bg-surface-sunken px-3 py-2 text-left align-middle text-xs text-fg-muted';
const MAX_SITES = 4;

function OutsidePicture({ address, img }: { address: URL; img: Attributes }) {
  const { sites, letIn } = useContext(LetIn);
  const inLink = useContext(InLink);
  const place = useRef<HTMLSpanElement>(null);
  const [way, setWay] = useState([address]); // where it was looked for; the last is where it may be
  const [found, setFound] = useState<{ src?: string; why?: string }>({});
  const at = way[way.length - 1];
  const site = siteName(at.host);
  const agreed = sites.has(at.host) || isKnownPicture(at.href);

  useEffect(() => {
    if (!agreed) return;
    let alive = true;
    resolveOutsidePicture(at.href).then(
      (result) => {
        if (!alive) return;
        const next = outside(result);
        if (result.startsWith('data:image/')) setFound({ src: result });
        else if (next && way.length < MAX_SITES) setWay([...way, next]);
        else setFound({ why: 'It is sent from one site to the next.' });
      },
      (err) => alive && setFound({ why: apiErrorMessage(err) }),
    );
    return () => {
      alive = false;
    };
  }, [agreed, at.href, way]);

  // In quotation marks: the message says this, not the app.
  const called = img.alt && <><span className="min-w-0 truncate text-fg-secondary">“{img.alt}”</span>{' '}</>;

  let shown: ReactNode;
  if (found.src) {
    const broken = () => setFound({ why: 'There is no picture at this address.' });
    shown = <img {...img} src={found.src} alt={img.alt ?? ''} onError={broken} />;
  } else if (found.why) {
    shown = (
      <span className={ROW}>
        <ImageOff size={14} className="shrink-0" aria-hidden="true" />
        {called}
        <span className="min-w-0 break-words">The picture from {site} could not be loaded. {found.why}</span>{' '}
        {!inLink && <a href={at.href} target="_blank" rel="noopener noreferrer">Open it in the browser</a>}
      </span>
    );
  } else if (agreed) {
    shown = (
      <span className={ROW}>
        <ImageIcon size={14} className="shrink-0 animate-pulse" aria-hidden="true" />
        <span className="min-w-0 break-words">Loading from {site}…</span>
      </span>
    );
  } else {
    shown = (
      <button
        type="button"
        // On a layer of its own: a formula can draw over what stands near it, such as the site's name.
        className={`${ROW} relative z-[1] cursor-pointer hover:border-line-strong`}
        title={at.href}
        onClick={(e) => {
          e.preventDefault(); // it may stand in a link
          if (e.detail > 1) return; // the other half of a double click: what it meets appeared meanwhile, unread
          letIn(at.host);
          place.current?.focus({ preventScroll: true }); // the button goes, the reader's place stays
        }}
      >
        <ImageIcon size={14} className="shrink-0" aria-hidden="true" />
        {called}
        {way.length > 1 && (
          <span className="min-w-0 break-words">{siteName(way[way.length - 2].host)} keeps it on another site.</span>
        )}{' '}
        <span className="min-w-0 break-words text-accent">Show pictures from {site}</span>
      </button>
    );
  }
  const speaks = agreed && !found.src;
  return (
    <span
      ref={place}
      tabIndex={-1}
      className="outline-none"
      // The focus may stand in a link now, and Firefox would open that by the next Enter.
      onKeyDown={(e) => e.key === 'Enter' && e.target === place.current && !found.src && e.preventDefault()}
    >
      {!speaks && shown}
      {/* Beside the picture, not around it: a link or a heading takes no name from a status. */}
      <span role="status">{speaks && shown}</span>
    </span>
  );
}
