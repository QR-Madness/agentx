import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

// One object each: the panel loads again when one of them changes.
const fixed = vi.hoisted(() => ({
  workspaces: [] as object[],
  documents: [] as object[],
  chats: { conversations: [] as object[], total: 0 },
  mobile: false,
  profiles: { profiles: [] },
  notify: { notify: vi.fn(), notifyError: vi.fn(), notifySuccess: vi.fn() },
  confirm: async () => true,
  conversation: {
    tabs: [] as object[], activeTab: null, serverConversations: [],
    addTab: vi.fn(() => ({ id: 'new-tab' })), switchTab: vi.fn(), restoreConversation: vi.fn(), refreshHistory: () => {},
  },
  api: {
    listWorkspaces: vi.fn(), listDocuments: vi.fn(),
    renameWorkspace: vi.fn(), uploadDocument: vi.fn(), reingestDocument: vi.fn(),
  },
}));
vi.mock('../../contexts/AgentProfileContext', () => ({ useAgentProfile: () => fixed.profiles }));
vi.mock('../../contexts/ConversationContext', () => ({ useConversation: () => fixed.conversation }));
vi.mock('../../contexts/NotificationContext', () => ({ useNotify: () => fixed.notify }));
vi.mock('../ui/ConfirmDialog', () => ({ useConfirm: () => fixed.confirm }));
vi.mock('../../lib/hooks', async (original) => ({ ...(await original<object>()), useIsMobile: () => fixed.mobile }));
vi.mock('../../lib/api', async (original) => {
  const real = await original<{ api: object }>();
  return { ...real, api: {
    ...real.api,
    ...fixed.api,
    listWorkspaceConversations: async () => fixed.chats,
    getConfig: async () => ({}),
  } };
});
import { UPLOAD_EXTENSIONS } from '../../lib/api';
import { useEscapeToClose } from '../../contexts/ModalContext';
import { WorkspacesPanel } from './WorkspacesPanel';

const HOME = { id: 'ws_home', name: 'Home', document_count: 3, used_bytes: 10 };
const LONG = 'A field study of how people weigh luck when they judge each other, second edition';
const project = (name = 'Field study') => ({ id: 'ws_1', name, document_count: 0, used_bytes: 0 });
const file = (over: object = {}) => ({
  id: 'doc_1', workspace_id: 'ws_1', filename: 'notes.md', size_bytes: 5, tags: [], summary: '', status: 'ready', error: null, ...over,
});
const chat = (over: object = {}) => ({ conversation_id: 'c1', title: 'Moral luck', last_message_at: null, message_count: 2, ...over });

describe('WorkspacesPanel', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    Object.assign(fixed, { workspaces: [HOME, project()], documents: [], chats: { conversations: [], total: 0 }, mobile: false });
    fixed.conversation.tabs = [];
    fixed.api.listWorkspaces.mockImplementation(async () => ({ workspaces: fixed.workspaces }));
    fixed.api.listDocuments.mockImplementation(async () => ({ documents: fixed.documents }));
    fixed.api.renameWorkspace.mockResolvedValue({});
    fixed.api.uploadDocument.mockResolvedValue({});
    fixed.api.reingestDocument.mockResolvedValue({});
    fixed.conversation.restoreConversation.mockResolvedValue('t1');
  });
  afterEach(cleanup);

  it('says what a project is while there is none, also when Home has files', async () => {
    fixed.workspaces = [HOME];
    render(<WorkspacesPanel />);
    expect(await screen.findByRole('button', { name: 'New project' })).toBeInTheDocument();
    expect(screen.getByText('A project keeps files, instructions and conversations together.')).toBeInTheDocument();
    expect(screen.getByText('Personal media · 3 files')).toBeInTheDocument();
  });

  it('opens the first project when the one asked for is gone, without asking for its files', async () => {
    fixed.workspaces = [HOME, project(), { ...project('Garden'), id: 'ws_2' }];
    render(<WorkspacesPanel initialWorkspaceId="ws_gone" />);
    expect(await screen.findAllByText('Field study')).toHaveLength(2);
    await screen.findByText('No files yet.');
    expect(fixed.api.listDocuments.mock.calls).toEqual([['ws_1']]);
  });

  it.each([['ws_2', 'Garden'], ['ws_home', 'Home']])('opens the one asked for: %s', async (id, name) => {
    fixed.workspaces = [HOME, project(), { ...project('Garden'), id: 'ws_2' }];
    render(<WorkspacesPanel initialWorkspaceId={id} />);
    expect(await screen.findAllByText(name)).toHaveLength(2);
    expect(fixed.api.listDocuments.mock.calls).toEqual([[id]]);
  });

  it('opens the first project', async () => {
    render(<WorkspacesPanel />);
    expect(await screen.findAllByText('Field study')).toHaveLength(2);  // in the list, and its page
    expect(screen.queryByRole('button', { name: 'New project' })).toBeNull();
  });

  // jsdom measures nothing: these are the classes that stack a button's parts and cut the name.
  it('stacks a row, cuts a long name and has all of it on hover', async () => {
    fixed.workspaces = [project(LONG)];
    fixed.chats = { conversations: [chat({ title: `${LONG}, discussed` })], total: 1 };
    render(<WorkspacesPanel />);
    const conversation = await screen.findByTitle(`${LONG}, discussed`);
    const [inList, heading] = screen.getAllByTitle(LONG);
    for (const row of [inList, conversation]) {
      expect(row.tagName).toBe('BUTTON');
      expect(row).toHaveClass('flex', 'flex-col', 'items-start', 'min-w-0');
    }
    expect(within(inList).getByText(LONG)).toHaveClass('min-w-0', 'truncate');
    expect(within(inList).getByText(LONG).parentElement).toHaveClass('w-full', 'min-w-0');
    expect(within(conversation).getByText(`${LONG}, discussed`)).toHaveClass('w-full', 'truncate');
    expect(heading).toHaveTextContent(LONG);
  });

  describe('renaming', () => {
    const startRenaming = async () => {
      const user = userEvent.setup();
      render(<WorkspacesPanel />);
      await user.click(await screen.findByRole('button', { name: 'Rename project' }));
      const input = screen.getByDisplayValue('Field study');
      await user.clear(input);
      await user.type(input, 'Garden');
      return { user, input };
    };
    const tick = () => screen.queryByRole('button', { name: 'Save name' });

    it('saves with a click on the tick', async () => {
      const { user } = await startRenaming();
      await user.click(tick()!);
      expect(fixed.api.renameWorkspace.mock.calls).toEqual([['ws_1', 'Garden']]);
      await waitFor(() => expect(tick()).toBeNull());
    });

    // WebKit, the webview of the macOS and Linux apps, gives a pressed button no focus.
    it('keeps the focus in the input while the tick is pressed', async () => {
      await startRenaming();
      expect(fireEvent.mouseDown(tick()!)).toBe(false);
    });

    it('saves with Tab to the tick and Enter', async () => {
      const { user } = await startRenaming();
      await user.tab();
      expect(tick()).toHaveFocus();
      await user.keyboard('{Enter}');
      expect(fixed.api.renameWorkspace.mock.calls).toEqual([['ws_1', 'Garden']]);
    });

    it('saves with Enter in the input', async () => {
      const { user } = await startRenaming();
      await user.keyboard('{Enter}');
      expect(fixed.api.renameWorkspace).toHaveBeenCalledTimes(1);
    });

    it('cancels with Escape, also on the tick, and when the focus leaves', async () => {
      const { user, input } = await startRenaming();
      // Taken: the drawer around the hub closes on an Escape nobody took.
      expect(fireEvent.keyDown(input, { key: 'Escape' })).toBe(false);
      expect(tick()).toBeNull();
      await user.click(screen.getByRole('button', { name: 'Rename project' }));
      await user.tab();
      await user.keyboard('{Escape}');
      expect(tick()).toBeNull();
      await user.click(screen.getByRole('button', { name: 'Rename project' }));
      await user.click(screen.getByPlaceholderText(/^Standing guidance/));
      expect(tick()).toBeNull();
      expect(fixed.api.renameWorkspace).not.toHaveBeenCalled();
    });
  });

  // The drawer around the hub closes on an Escape that nobody took.
  describe('Escape', () => {
    const Drawer = ({ onClose }: { onClose: () => void }) => {
      useEscapeToClose(onClose);
      return <WorkspacesPanel />;
    };

    it.each([
      ['a new project', 'New', () => screen.queryByPlaceholderText('Project name…')],
      ['the name', 'Rename project', () => screen.queryByRole('button', { name: 'Save name' })],
      ['the description', 'Add a description…', () => screen.queryByPlaceholderText('What is this project about?')],
      ['a new document', 'New document', () => screen.queryByPlaceholderText('notes.md')],
      ["a file's name", 'Rename notes.md', () => screen.queryByRole('textbox', { name: 'File name' })],
    ])('cancels %s and leaves the hub open', async (_, opener, form) => {
      fixed.documents = [file()];
      const user = userEvent.setup();
      const onClose = vi.fn();
      render(<Drawer onClose={onClose} />);
      await screen.findByText('notes.md');
      await user.click(screen.getByRole('button', { name: opener }));
      expect(form()).toBeInTheDocument();
      await user.keyboard('Draft{Escape}');
      expect(form()).toBeNull();
      expect(onClose).not.toHaveBeenCalled();
      await user.keyboard('{Escape}');  // nothing left to cancel
      expect(onClose).toHaveBeenCalledTimes(1);
    });

    it.each([
      ['New', 'Create project'], ['New document', 'Create'],
    ])('does so from the button of the form too: %s', async (opener, submit) => {
      const user = userEvent.setup();
      const onClose = vi.fn();
      render(<Drawer onClose={onClose} />);
      await screen.findByText('No files yet.');
      await user.click(screen.getByRole('button', { name: opener }));
      await user.keyboard('Draft');
      await user.tab();
      expect(screen.getByRole('button', { name: submit })).toHaveFocus();
      await user.keyboard('{Escape}');
      expect(screen.queryByRole('button', { name: submit })).toBeNull();
      expect(onClose).not.toHaveBeenCalled();
    });
  });

  describe('the way to the chat', () => {
    const pages: string[] = [];
    const onNavigate = (e: Event) => { pages.push((e as CustomEvent<string>).detail); };
    beforeEach(() => { pages.length = 0; window.addEventListener('agentx:navigate', onNavigate); });
    afterEach(() => window.removeEventListener('agentx:navigate', onNavigate));
    const open = async (name: RegExp) => {
      fixed.chats = { conversations: [chat()], total: 1 };
      const onClose = vi.fn();
      render(<WorkspacesPanel onClose={onClose} />);
      await userEvent.click(await screen.findByRole('button', { name }));
      return onClose;
    };

    it('leads to the Chat page from a conversation', async () => {
      const onClose = await open(/^Moral luck/);
      expect(fixed.conversation.restoreConversation).toHaveBeenCalledWith('c1');
      expect(pages).toEqual(['agentx']);
      expect(onClose).toHaveBeenCalledTimes(1);
    });

    it('leads there when the conversation already has a tab', async () => {
      fixed.conversation.tabs = [{ id: 't9', sessionId: 'c1' }];
      await open(/^Moral luck/);
      expect(fixed.conversation.switchTab).toHaveBeenCalledWith('t9');
      expect(pages).toEqual(['agentx']);
    });

    it('leads there from a new chat', async () => {
      const onClose = await open(/New chat in this project/);
      expect(fixed.conversation.addTab).toHaveBeenCalledTimes(1);
      expect(pages).toEqual(['agentx']);
      expect(onClose).toHaveBeenCalledTimes(1);
    });

    it('stays when the conversation cannot be opened', async () => {
      fixed.conversation.restoreConversation.mockRejectedValue(new Error('gone'));
      const onClose = await open(/^Moral luck/);
      expect(fixed.notify.notifyError).toHaveBeenCalled();
      expect(pages).toEqual([]);
      expect(onClose).not.toHaveBeenCalled();
    });
  });

  describe("a row's buttons", () => {
    const buttons = async () => {
      fixed.documents = [file()];
      fixed.chats = { conversations: [chat()], total: 1 };
      render(<WorkspacesPanel initialWorkspaceId="ws_1" />);
      await screen.findByText('Moral luck');
      return ['Rename notes.md', 'Remove notes.md', 'Remove from project'].map(name => screen.getByRole('button', { name }));
    };

    it('show on hover and while the keyboard is in the row, not after a click', async () => {
      for (const button of await buttons()) {
        expect(button).toHaveClass('opacity-0', 'group-hover:opacity-100', 'group-has-[:focus-visible]:opacity-100', 'focus-visible:opacity-100');
        expect(button.className).not.toContain('focus-within');
        expect(button.closest('li')).toHaveClass('group');
      }
    });

    it('always show on a phone', async () => {
      fixed.mobile = true;
      for (const button of await buttons()) expect(button).not.toHaveClass('opacity-0');
    });

    it("follow the same rule for a project's delete button in the list", async () => {
      render(<WorkspacesPanel initialWorkspaceId="ws_1" />);
      const button = await screen.findByRole('button', { name: 'Delete Field study' });
      expect(button).toHaveClass('opacity-0', 'group-hover:opacity-100', 'group-has-[:focus-visible]:opacity-100', 'focus-visible:opacity-100');
      expect(button.parentElement).toHaveClass('group');
    });
  });

  describe('uploading', () => {
    const upload = async (...names: string[]) => {
      render(<WorkspacesPanel />);
      await screen.findByText('No files yet.');
      const input = document.querySelector<HTMLInputElement>('input[type=file]')!;
      expect(input.accept).toBe('');  // the server decides, and may take more than usual
      fixed.api.listWorkspaces.mockClear();
      fixed.api.listDocuments.mockClear();
      await act(async () => { fireEvent.change(input, { target: { files: names.map(name => new File(['x'], name)) } }); });
      await waitFor(() => expect(fixed.api.listWorkspaces).toHaveBeenCalled());
      expect(fixed.api.listDocuments).toHaveBeenCalledWith('ws_1');
    };

    const refusal = (message: string, status: number) => ({ message, status, kind: 'server' });
    const UNSUPPORTED = refusal(
      `file type not supported (allowed: ${UPLOAD_EXTENSIONS.join(', ')})`, 415);
    const TOO_LARGE = refusal('file is 60000000 bytes; per-file limit is 52428800', 413);
    const said = () => fixed.notify.notify.mock.calls.map(([{ title, message }]) => [title, message]);

    it('goes on after a file that fails, refreshes, and says how many failed and why', async () => {
      fixed.api.uploadDocument.mockImplementation(async (_: string, { name }: File) => {
        if (name === 'big.md') throw TOO_LARGE;
        if (name === 'a.exe') throw UNSUPPORTED;
        return {};
      });
      await upload('a.exe', 'big.md', 'c.md');
      expect(fixed.api.uploadDocument.mock.calls.map(([, { name }]) => name)).toEqual(['a.exe', 'big.md', 'c.md']);
      expect(said()).toEqual([[
        '2 of 3 files not uploaded',
        'file type not supported · file is 60000000 bytes; per-file limit is 52428800',
      ]]);
    });

    it('refreshes when the only file fails, and is silent when none does', async () => {
      fixed.api.uploadDocument.mockRejectedValueOnce(UNSUPPORTED);
      await upload('a.exe');
      expect(said()).toEqual([['Upload failed', 'file type not supported']]);
      cleanup();
      fixed.notify.notify.mockClear();
      await upload('a.md', 'b.md');
      expect(said()).toEqual([]);
    });

    it('names a reason once, cuts a long one, and stops at three', async () => {
      const reasons = [UNSUPPORTED, UNSUPPORTED, refusal('x'.repeat(200), 500), TOO_LARGE, refusal('file is empty', 415), refusal('gone', 404)];
      for (const reason of reasons) fixed.api.uploadDocument.mockRejectedValueOnce(reason);
      await upload('1', '2', '3', '4', '5', '6');
      expect(said()).toEqual([[
        '6 of 6 files not uploaded',
        `file type not supported · ${'x'.repeat(89)}… · file is 60000000 bytes; per-file limit is 52428800 · and 2 more`,
      ]]);
    });
  });

  it('says how many conversations there are when it shows only some', async () => {
    fixed.chats = { conversations: [chat(), chat({ conversation_id: 'c2', title: 'Blame' })], total: 240 };
    render(<WorkspacesPanel />);
    expect(await screen.findByText('2 of 240')).toBeInTheDocument();
    cleanup();
    fixed.chats = { ...fixed.chats, total: 2 };
    render(<WorkspacesPanel />);
    await screen.findByText('Blame');
    expect(screen.getByText(/^Conversations/)).toHaveTextContent(/^Conversations2$/);
  });

  it('offers a retry for a document that failed or stalled, not for one at work', async () => {
    fixed.documents = [
      file({ id: 'd1', filename: 'failed.md', status: 'failed' }),
      file({ id: 'd2', filename: 'stalled.md', status: 'pending', stalled: true }),
      file({ id: 'd3', filename: 'working.md', status: 'pending', stalled: false }),
      file({ id: 'd4', filename: 'older-server.md', status: 'pending' }),
    ];
    render(<WorkspacesPanel />);
    await screen.findByText('failed.md');
    expect(screen.getAllByRole('button', { name: /^Retry ingesting/ }).map(b => b.getAttribute('aria-label')))
      .toEqual(['Retry ingesting failed.md', 'Retry ingesting stalled.md']);
    await userEvent.click(screen.getByRole('button', { name: 'Retry ingesting stalled.md' }));
    expect(fixed.api.reingestDocument).toHaveBeenCalledWith('ws_1', 'd2');
  });
});
