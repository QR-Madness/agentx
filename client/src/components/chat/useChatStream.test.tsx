/** Whose name stands over what a turn writes: the server says at its start who answers. */

import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, renderHook } from '@testing-library/react';
import { useChatStream } from './useChatStream';
import { NotificationProvider } from '../../contexts/NotificationContext';
import { api } from '../../lib/api';
import { dispatchSseEvent, type StreamCallbacks } from '../../lib/api/streaming';
import type { ConversationMessage } from '../../lib/messages';

afterEach(() => { vi.restoreAllMocks(); });

describe('who answers', () => {
  function chat() {
    const names: Array<string | undefined> = [];
    let callbacks: StreamCallbacks | null = null;
    vi.spyOn(api, 'streamChat').mockImplementation((_request, given: StreamCallbacks) => { callbacks = given; return { abort: () => {} }; });
    const { result } = renderHook(() => useChatStream({
      agentName: 'Ada',
      appendMessage: (m: ConversationMessage) => { if (m.type === 'assistant') names.push(m.agentName); },
      updateMessage: () => {},
    }), { wrapper: NotificationProvider });
    return {
      names, speaker: () => result.current.state.speaker,
      send: () => act(() => { result.current.send({ message: '@Bo, is it so?' }); }),
      told: (type: string, data: Record<string, unknown>) => act(() => { dispatchSseEvent(type, data, callbacks!, new AbortController()); }),
    };
  }
  const usesATool = { tool: 'recall', tool_call_id: 'c', arguments: {} };

  it('is the agent that was called, from the first part to the last', () => {
    const { names, speaker, send, told } = chat();
    send();
    expect(speaker()).toBeNull();
    told('start', { task_id: 't', model: 'x:y', agent_name: 'Bo' });
    expect(speaker()).toBe('Bo');
    told('chunk', { content: 'Let me look.' });
    told('tool_call', usesATool);
    told('chunk', { content: 'It is.' });
    told('done', { task_id: 't', session_id: 's', total_time_ms: 5 });
    expect(names).toEqual(['Bo', 'Bo']);
  });

  it('also stands over an error, and is asked anew with the next message', () => {
    const { names, speaker, send, told } = chat();
    send();
    told('start', { task_id: 't', model: 'x:y', agent_name: 'Bo' });
    told('error', { error: 'It broke' });
    send();
    expect(speaker()).toBeNull();
    told('error', { error: 'It broke before anybody answered' });
    expect(names).toEqual(['Bo', 'Ada']);
  });
});
