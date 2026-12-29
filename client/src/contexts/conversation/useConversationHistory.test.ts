import { act, renderHook } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import type { ConversationTab } from '../../lib/storage';

const api = vi.hoisted(() => ({ deleteConversation: vi.fn(), listConversations: vi.fn() }));
vi.mock('../../lib/api', async (original) => ({ ...(await original<object>()), api }));
vi.mock('../../lib/projectSync', () => ({ syncLocalProjectLinksOnce: async () => {} }));
import { useConversationHistory } from './useConversationHistory';

describe('deleting an open conversation', () => {
  it.each([['done', false], ['refused', true]])('closes its tab and says when the server did not do it: %s', async (_, refused) => {
    api.listConversations.mockResolvedValue({ conversations: [] });
    if (refused) api.deleteConversation.mockRejectedValue(new Error('Try again.'));
    else api.deleteConversation.mockResolvedValue({});
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const closeTab = vi.fn();
    const { result } = renderHook(() => useConversationHistory({
      activeServer: null, initializedServerId: { current: null }, setTabs: vi.fn(), setActiveTabId: vi.fn(), closeTab,
      tabs: [{ id: 't1', title: 'Moral luck', sessionId: 'c1', messages: [] } as unknown as ConversationTab],
    }));
    let told: unknown = null;
    await act(async () => { await result.current.deleteConversation('t1').catch((err: Error) => { told = err.message; }); });
    expect(closeTab).toHaveBeenCalledWith('t1');
    expect(told).toBe(refused ? 'Try again.' : null);
  });
});
