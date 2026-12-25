import { afterEach, describe, expect, it, vi } from 'vitest';
import { request } from './core';
import { mcpApi } from './mcp';

vi.mock('./core', async original => ({ ...(await original<object>()), request: vi.fn() }));

afterEach(() => vi.clearAllMocks());

describe('listMCPTools', () => {
  it('reads what the server says of a tool', async () => {
    vi.mocked(request).mockResolvedValue({
      tools: [
        { name: 'use_skill', description: 'Open a skill', server_name: '_internal', input_schema: { type: 'object' }, always_allowed: true },
        { name: 'send', description: 'Send a letter', server_name: 'mail' }, // an older server does not say
      ],
    });
    expect((await mcpApi.listMCPTools()).tools).toEqual([
      { name: 'use_skill', description: 'Open a skill', server: '_internal', inputSchema: { type: 'object' }, alwaysAllowed: true },
      { name: 'send', description: 'Send a letter', server: 'mail', inputSchema: undefined, alwaysAllowed: false },
    ]);
  });
});
