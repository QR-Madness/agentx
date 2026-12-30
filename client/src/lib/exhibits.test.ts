import { describe, it, expect, vi } from 'vitest';
import { ambassadorApi } from './api/ambassador';
import { exhibitFromWire, citationExhibitFromWebSearch } from './exhibits';

describe('exhibitFromWire', () => {
  it('coerces table cells to strings', () => {
    const ex = exhibitFromWire({
      id: 'e1',
      elements: [{ type: 'table', columns: ['M', 'Cost'], rows: [['opus', 0.4 as unknown as string]] }],
    });
    const el = ex.elements[0];
    expect(el.type).toBe('table');
    expect(el.type === 'table' && el.rows).toEqual([['opus', '0.4']]);
  });

  it('defaults citation source kind to passive and keeps active', () => {
    const ex = exhibitFromWire({
      id: 'e2',
      elements: [{ type: 'citation', sources: [{ label: 'A', kind: 'active' }, { label: 'B' }] }],
    });
    const el = ex.elements[0];
    expect(el.type === 'citation' && el.sources.map((s) => s.kind)).toEqual(['active', 'passive']);
  });

  it('drops an unrecognized source_type', () => {
    const ex = exhibitFromWire({
      id: 'e3',
      elements: [{ type: 'citation', sources: [{ label: 'A', source_type: 'bogus' }] }],
    });
    expect(ex.elements[0].type === 'citation' && ex.elements[0].sources[0].source_type).toBe(undefined);
  });

  it('maps an image element (url/alt) for a generated image', () => {
    const ex = exhibitFromWire({
      id: 'e4',
      elements: [{ type: 'image', url: '/api/workspaces/ws_home/documents/doc_1/raw', alt: 'a sunset' }],
    });
    const el = ex.elements[0];
    expect(el.type).toBe('image');
    expect(el.type === 'image' && el.url).toBe('/api/workspaces/ws_home/documents/doc_1/raw');
    expect(el.type === 'image' && el.alt).toBe('a sunset');
  });

  it('maps audio and video elements (url/caption)', () => {
    const ex = exhibitFromWire({
      id: 'e5',
      elements: [
        { type: 'audio', url: '/api/workspaces/w/documents/d1/raw', caption: 'spoken summary' },
        { type: 'video', url: '/api/workspaces/w/documents/d2/raw' },
      ],
    });
    expect(ex.elements.map((e) => e.type)).toEqual(['audio', 'video']);
    const audio = ex.elements[0];
    expect(audio.type === 'audio' && audio.url).toBe('/api/workspaces/w/documents/d1/raw');
    expect(audio.type === 'audio' && audio.caption).toBe('spoken summary');
  });

  it('maps a text element (markdown content)', () => {
    const ex = exhibitFromWire({
      id: 'e6',
      elements: [{ type: 'text', content: '**Verdict:** ship it', title: 'Summary' }],
    });
    const el = ex.elements[0];
    expect(el.type).toBe('text');
    expect(el.type === 'text' && el.content).toBe('**Verdict:** ship it');
  });

  it('honors the grid layout and degrades unknown layouts to stack', () => {
    const grid = exhibitFromWire({
      id: 'e7',
      layout: 'grid',
      elements: [{ type: 'text', content: 'a' }],
    });
    expect(grid.layout).toBe('grid');
    const unknown = exhibitFromWire({
      id: 'e8',
      layout: 'carousel',
      elements: [{ type: 'text', content: 'a' }],
    });
    expect(unknown.layout).toBe('stack');
  });
});

describe('citationExhibitFromWebSearch', () => {
  it('maps results to passive web sources, deduped by URL', () => {
    const ex = citationExhibitFromWebSearch(
      [
        { title: 'A', url: 'https://a' },
        { title: 'B', url: 'https://b' },
        { title: 'A again', url: 'https://a' }, // dup url
        { title: '', url: '' }, // blank → skipped
      ],
      'exh_src_1',
    );
    expect(ex).not.toBeNull();
    expect(ex!.id).toBe('exh_src_1');
    const el = ex!.elements[0];
    expect(el.type).toBe('citation');
    if (el.type === 'citation') {
      expect(el.sources).toHaveLength(2);
      expect(el.sources.every((s) => s.kind === 'passive' && s.source_type === 'web')).toBe(true);
      expect(el.sources.map((s) => s.url)).toEqual(['https://a', 'https://b']);
    }
  });

  it('returns null for empty / non-array input', () => {
    expect(citationExhibitFromWebSearch([], 'x')).toBeNull();
    expect(citationExhibitFromWebSearch(undefined, 'x')).toBeNull();
    expect(citationExhibitFromWebSearch([{ title: '', url: '' }], 'x')).toBeNull();
  });
});

describe('a media element of a restored exhibit', () => {
  // It is made from the agent's call as it was written, also when the server refused it.
  const urlOf = (type: string, url: string) => {
    const [element] = exhibitFromWire({ id: 'x', elements: [{ type, url }] }).elements;
    return 'url' in element ? element.url : undefined;
  };

  it.each(['image', 'audio', 'video'])('%s keeps the path of a stored file', (type) => {
    expect(urlOf(type, '/api/workspaces/ws_home/documents/doc-1/raw')).toBe('/api/workspaces/ws_home/documents/doc-1/raw');
  });

  it.each([
    'https://other.example/x', '//other.example/x', '.other.example/x', '@other.example/x', ':1@other.example/x',
    '/api/config', '/api/workspaces/w/documents/d/raw?x=1', '/api/workspaces/../w/documents/d/raw',
    '/api/workspaces/w/documents/d/raw\n', ' /api/workspaces/w/documents/d/raw', '',
  ])('asks for nothing else: %j', (url) => {
    for (const type of ['image', 'audio', 'video']) expect(urlOf(type, url)).toBe('');
  });
});

describe('fetchMediaBlob', () => {
  it('takes a path of the server, never an address', async () => {
    const asked = vi.spyOn(globalThis, 'fetch');
    for (const path of ['.other.example/x', '@other.example/x', 'https://other.example/x', '']) {
      await expect(ambassadorApi.fetchMediaBlob(path)).rejects.toMatchObject({ message: 'Not a stored file' });
    }
    expect(asked).not.toHaveBeenCalled();
    asked.mockRestore();
  });
});
