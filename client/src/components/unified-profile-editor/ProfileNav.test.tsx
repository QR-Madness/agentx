import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ProfileNav } from './ProfileNav';

const profiles = [
  { id: 'p1', agentId: 'calm-fern', name: 'Reader', tags: [], avatar: 'sparkles' },
  { id: 'p2', agentId: 'quick-reed', name: 'Writer', tags: [], avatar: 'sparkles' },
];
vi.mock('../../contexts/AgentProfileContext', () => ({ useAgentProfile: () => ({ profiles, reorderProfiles: vi.fn() }) }));
vi.mock('../../contexts/AlloyWorkflowContext', () => ({ useAlloyWorkflow: () => ({ workflows: [] }) }));

describe('ProfileNav, in manual order', () => {
  beforeEach(() => localStorage.setItem('agentx:profile-nav-mode', 'manual'));
  afterEach(() => { cleanup(); localStorage.clear(); });

  // On the handle, Enter and Space pick a row up and put it down. They used to open the profile as well.
  it('opens a profile by Enter on its row, and not by Enter on its handle', () => {
    const onSelectProfile = vi.fn();
    render(<ProfileNav selectedProfileId={null} isCreatingNew={false} onSelectProfile={onSelectProfile} onCreateNew={vi.fn()} />);
    const handle = screen.getByRole('button', { name: 'Reorder Writer' });
    fireEvent.keyDown(handle, { key: 'Enter' });
    fireEvent.keyDown(handle, { key: ' ' });
    expect(onSelectProfile).not.toHaveBeenCalled();
    fireEvent.keyDown(handle.parentElement!, { key: 'Enter' });
    expect(onSelectProfile.mock.calls).toEqual([['p2']]);
  });
});
