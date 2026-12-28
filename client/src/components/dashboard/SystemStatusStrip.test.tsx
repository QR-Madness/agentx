import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

const state = vi.hoisted(() => ({
  providers: [] as { name: string; status: string }[],
  health: {} as Record<string, { status: string }>,
  servers: [] as { name: string; status: string; auto_connect?: boolean }[],
  failed: {} as Record<string, Error>,
}));
vi.mock('../../lib/hooks', () => ({
  useHealth: () => ({ data: { api: { status: 'healthy' }, memory: { postgres: { status: 'healthy' }, redis: { status: 'unhealthy' } } }, loading: false, error: state.failed.health, refresh: vi.fn() }),
  useProviders: () => ({ providers: state.providers, loading: false, error: state.failed.providers, refresh: vi.fn() }),
  useProvidersHealth: () => ({ providers: state.health, loading: false, error: state.failed.ping, refresh: vi.fn() }),
  useMCPServers: () => ({ servers: state.servers, loading: false, error: state.failed.servers, refresh: vi.fn() }),
  useMemoryStats: () => ({ stats: null, loading: false, refresh: vi.fn() }),
}));
vi.mock('../../contexts/ConversationContext', () => ({ useConversation: () => ({ serverConversations: [] }) }));
import { SystemStatusStrip } from './SystemStatusStrip';

const pill = (label: string) => {
  const element = document.querySelector(`.strip-pill[title^="${label}"]`)!;
  return [element.className.replace('strip-pill tone-', ''), element.querySelector('.strip-pill-sub')?.textContent];
};

describe('SystemStatusStrip', () => {
  afterEach(() => { cleanup(); state.failed = {}; });

  it('is red for what is down, not for what nobody set up', () => {
    state.providers = [];
    state.servers = [];
    render(<SystemStatusStrip />);
    expect(pill('PostgreSQL')).toEqual(['online', undefined]);
    expect(pill('Redis')).toEqual(['offline', undefined]);
    expect(pill('Providers')).toEqual(['unused', 'none']);
    expect(pill('Connectors')).toEqual(['unused', 'none']);
    expect(screen.queryByText('Agent')).toBeNull();
  });

  it('says how many of them can be reached', () => {
    state.providers = [{ name: 'one', status: 'configured' }, { name: 'two', status: 'configured' }];
    state.health = { one: { status: 'healthy' }, two: { status: 'unhealthy' } };
    state.servers = [{ name: 'files', status: 'disconnected' }];
    render(<SystemStatusStrip />);
    expect(pill('Providers')).toEqual(['warning', '1/2']);
    expect(pill('Connectors')).toEqual(['warning', '0/1']);
  });

  it('is amber for a connector that dropped, not for one that somebody disconnected', () => {
    state.servers = [{ name: 'files', status: 'connected' }, { name: 'notes', status: 'disconnected', auto_connect: false }];
    const { rerender } = render(<SystemStatusStrip />);
    expect(pill('Connectors')).toEqual(['online', '1/2']);
    state.servers = [{ name: 'files', status: 'connected' }, { name: 'notes', status: 'disconnected', auto_connect: true }];
    rerender(<SystemStatusStrip />);
    expect(pill('Connectors')).toEqual(['warning', '1/2']);
  });

  it('says "unknown" when a request failed, not "none"', () => {
    state.providers = [];
    state.servers = [];
    state.failed = { providers: new Error('No answer about providers'), servers: new Error('No answer about connectors') };
    const { rerender } = render(<SystemStatusStrip />);
    expect(pill('Providers')).toEqual(['warning', 'unknown']);
    expect(pill('Connectors')).toEqual(['warning', 'unknown']);
    expect(screen.getByText('No answer about providers')).toBeInTheDocument();
    expect(screen.getByText('No answer about connectors')).toBeInTheDocument();
    expect(screen.queryByText(/^None /)).toBeNull();

    // The API doesn't answer: it is down, and what it reports on is not known.
    state.providers = [{ name: 'one', status: 'configured' }];
    state.failed = { health: new Error('down'), ping: new Error('down') };
    rerender(<SystemStatusStrip />);
    expect(pill('API')).toEqual(['offline', undefined]);
    expect(pill('PostgreSQL')).toEqual(['warning', 'unknown']);
    expect(pill('Providers')).toEqual(['warning', 'unknown']);
  });
});
