import { beforeEach, describe, expect, it, vi } from 'vitest';
import { request } from './api/core';
import { isKnownPicture, resolveOutsidePicture } from './mediaImage';

vi.mock('./api/core', async (original) => ({ ...(await original<object>()), request: vi.fn() }));

beforeEach(() => vi.mocked(request).mockReset());

describe('a picture from another site', () => {
  it('is asked for once, with a request that no element of a page can send', async () => {
    const url = 'https://pictures.example/a.png?q=1&r=2';
    vi.mocked(request).mockResolvedValue({ picture: 'data:image/png;base64,AA==' });
    expect(isKnownPicture(url)).toBe(false);
    expect([await resolveOutsidePicture(url), await resolveOutsidePicture(url)]).toEqual(Array(2).fill('data:image/png;base64,AA=='));
    expect(vi.mocked(request).mock.calls).toEqual([['/api/outside-picture', { method: 'POST', body: JSON.stringify({ url }) }]]);
    expect(isKnownPicture(url)).toBe(true);
  });

  it('can be asked for again when it did not come', async () => {
    const url = 'https://pictures.example/b.png';
    vi.mocked(request).mockRejectedValueOnce({ message: 'The site did not answer.', status: 404, kind: 'not_found' });
    await expect(resolveOutsidePicture(url)).rejects.toMatchObject({ message: 'The site did not answer.' });
    expect(isKnownPicture(url)).toBe(false);
  });
});
