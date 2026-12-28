import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

// One object each: the panel loads again when one of them changes.
const fixed = vi.hoisted(() => ({
  workspaces: [] as object[],
  profiles: { profiles: [] },
  notify: { notify: () => {}, notifyError: () => {}, notifySuccess: () => {} },
  confirm: async () => true,
  conversation: { tabs: [], activeTab: null, serverConversations: [], addTab: () => ({}), refreshHistory: () => {} },
}));
vi.mock('../../contexts/AgentProfileContext', () => ({ useAgentProfile: () => fixed.profiles }));
vi.mock('../../contexts/ConversationContext', () => ({ useConversation: () => fixed.conversation }));
vi.mock('../../contexts/NotificationContext', () => ({ useNotify: () => fixed.notify }));
vi.mock('../ui/ConfirmDialog', () => ({ useConfirm: () => fixed.confirm }));
vi.mock('../../lib/api', async (original) => {
  const real = await original<{ api: object }>();
  return { ...real, api: {
    ...real.api,
    listWorkspaces: async () => ({ workspaces: fixed.workspaces }),
    listDocuments: async () => ({ documents: [] }),
    listWorkspaceConversations: async () => ({ conversations: [] }),
    getConfig: async () => ({}),
  } };
});
import { WorkspacesPanel } from './WorkspacesPanel';

const HOME = { id: 'ws_home', name: 'Home', document_count: 3, used_bytes: 10 };

describe('WorkspacesPanel', () => {
  afterEach(cleanup);

  it('says what a project is while there is none, also when Home has files', async () => {
    fixed.workspaces = [HOME];
    render(<WorkspacesPanel />);
    expect(await screen.findByRole('button', { name: 'New project' })).toBeInTheDocument();
    expect(screen.getByText('A project keeps files, instructions and conversations together.')).toBeInTheDocument();
    expect(screen.getByText('Personal media · 3 files')).toBeInTheDocument();
  });

  it('opens the first project', async () => {
    fixed.workspaces = [HOME, { id: 'ws_1', name: 'Field study', document_count: 0, used_bytes: 0 }];
    render(<WorkspacesPanel />);
    expect(await screen.findAllByText('Field study')).toHaveLength(2);  // in the list, and its page
    expect(screen.queryByRole('button', { name: 'New project' })).toBeNull();
  });
});
