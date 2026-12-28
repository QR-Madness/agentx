import { describe, it, expect, vi, beforeEach } from 'vitest';
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { ConsolidationSettingsPanel } from './ConsolidationSettingsPanel';
import { SettingsManifestProvider } from '../unified-settings/SettingsManifestContext';
import { scrollToAnchor } from '../../lib/scrollToAnchor';

const notify = vi.hoisted(() => ({ notify: vi.fn(), notifyError: vi.fn(), notifySuccess: vi.fn(), dismiss: vi.fn() }));
vi.mock('../../contexts/NotificationContext', () => ({ useNotify: () => notify }));

vi.mock('../ui/ConfirmDialog', () => ({ useConfirm: () => vi.fn().mockResolvedValue(false) }));

// The model pickers open a catalog modal; a plain readout is enough here.
vi.mock('../common/ModelPickerField', () => ({
  ModelPickerField: ({ label, value }: { label: string; value: string }) => (
    <div data-testid={`model-${label}`}>{value || 'inherit'}</div>
  ),
}));

const mockGetSettings = vi.fn();
const mockSave = vi.fn();
const mockManifest = vi.fn();

vi.mock('../../lib/api', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>();
  return {
    ...actual,
    api: {
      getConsolidationSettings: () => mockGetSettings(),
      updateConsolidationSettings: (changed: unknown) => mockSave(changed),
      getModelRoles: vi.fn().mockResolvedValue({ roles: {}, members: [] }),
      resetMemory: vi.fn(),
      clearStuckJobs: vi.fn(),
      getSettingsManifest: () => mockManifest(),
    },
  };
});

const NOTE = /No effect on Anthropic models/;

/** The stages with a Temperature slider, in the order the panel renders them. */
const STAGES = ['combined_extraction', 'contradiction', 'correction', 'procedural_distill'] as const;
type Stage = (typeof STAGES)[number];

function settingsWith(models: Partial<Record<Stage, string>>) {
  return {
    feature_default_model: '',
    extraction_enabled: true,
    contradiction_detection_enabled: true,
    correction_detection_enabled: true,
    ...Object.fromEntries(STAGES.map(stage => [`${stage}_model`, models[stage] ?? ''])),
  };
}

/** Whether a slider's `aria-describedby` resolves to the note text. */
function isNoted(slider: HTMLElement): boolean {
  const ids = (slider.getAttribute('aria-describedby') ?? '').split(' ').filter(Boolean);
  return ids.some(id => NOTE.test(document.getElementById(id)?.textContent ?? ''));
}

async function notedStages(): Promise<boolean[]> {
  render(<ConsolidationSettingsPanel onConsolidate={vi.fn()} />);
  await userEvent.click(await screen.findByRole('button', { name: /^Advanced/ }));
  const sliders = await screen.findAllByRole('slider', { name: 'Temperature' });
  expect(sliders).toHaveLength(STAGES.length);
  return sliders.map(isNoted);
}

beforeEach(() => {
  vi.clearAllMocks();
  mockSave.mockResolvedValue({ success: true, updated: [] });
});

describe('ConsolidationSettingsPanel — temperature notes', () => {
  it('notes each stage whose own model is a direct Anthropic model', async () => {
    mockGetSettings.mockResolvedValue(settingsWith({
      combined_extraction: 'anthropic:claude-3-5-haiku-latest',
      contradiction: 'openrouter:anthropic/claude-3.5-haiku',
      correction: 'role:deep_reasoning',
      procedural_distill: 'anthropic:claude-3-5-haiku-latest',
    }));
    expect(await notedStages()).toEqual([true, false, false, true]);
  });

  it('follows each stage to its own model, not a neighbour', async () => {
    mockGetSettings.mockResolvedValue(settingsWith({
      combined_extraction: 'inherit',
      contradiction: 'anthropic:claude-3-5-haiku-latest',
      correction: 'anthropic:claude-3-5-haiku-latest',
      procedural_distill: 'vercel:anthropic/claude-3.5-haiku',
    }));
    expect(await notedStages()).toEqual([false, true, true, false]);
  });

  it('shows no note while every stage inherits, even under an Anthropic bulk default', async () => {
    // The bulk default applies only after the stage's role, which resolves server-side.
    mockGetSettings.mockResolvedValue({
      ...settingsWith({}),
      feature_default_model: 'anthropic:claude-3-5-haiku-latest',
    });
    expect(await notedStages()).toEqual([false, false, false, false]);
  });
});

describe('ConsolidationSettingsPanel — everyday first', () => {
  const shipped = { ...settingsWith({}), correction_max_tokens: 2000, job_promote_interval: 60 };

  const show = async (settings: Record<string, unknown> = {}, onConsolidate = vi.fn(), standard: Record<string, unknown> = shipped) => {
    mockGetSettings.mockResolvedValue({ ...standard, ...settings });
    mockManifest.mockResolvedValue({
      version: 2, generated_at: '2026-08-02T00:00:00Z', counts: { total: 0 }, sections: [],
      entries: Object.entries(standard).map(([key, value]) => ({
        key, store: 'memory', type: typeof value, default: value, value, secret: false,
        writable_via: '/api/memory/settings', ui_section: 'memory-consolidation',
      })),
    });
    render(<SettingsManifestProvider><ConsolidationSettingsPanel onConsolidate={onConsolidate} /></SettingsManifestProvider>);
    return screen.findByRole('button', { name: /^Advanced/ });
  };

  it('opens on the choices, with the rest folded away', async () => {
    const advanced = await show();
    expect(advanced).toHaveAttribute('aria-expanded', 'false');
    for (const name of ['Learn from chats', 'Compare new facts with known ones', 'Act on corrections', 'Key facts']) {
      expect(screen.getByRole('checkbox', { name })).toBeInTheDocument();
    }
    expect(screen.queryByRole('spinbutton')).toBeNull();
    expect(screen.queryByRole('slider')).toBeNull();
  });

  it('says how many of the folded settings were changed', async () => {
    expect(await show()).toHaveTextContent(/^Advanced$/);
    cleanup();
    const advanced = await show({ correction_max_tokens: 500, job_promote_interval: 5, extraction_enabled: true });
    await waitFor(() => expect(advanced).toHaveTextContent('Advanced · 2 changed'));
  });

  it('opens them for a search that leads to one', async () => {
    const advanced = await show();
    const scrolled = vi.fn();
    Element.prototype.scrollIntoView = scrolled;
    await waitFor(() => expect(document.querySelector('[data-setting="memory:job_promote_interval"]')).not.toBeNull());
    scrollToAnchor('setting', 'memory:job_promote_interval');
    await waitFor(() => expect(advanced).toHaveAttribute('aria-expanded', 'true'));
    await waitFor(() => expect(scrolled).toHaveBeenCalledOnce());
  });

  it('with learning off, hides nothing and says what that means', async () => {
    await show();
    const all = () => [...document.querySelectorAll('[data-setting], [data-testid^="model-"]')]
      .map(row => row.getAttribute('data-setting') ?? row.getAttribute('data-testid'));
    await waitFor(() => expect(all()).toContain('memory:correction_detection_enabled'));
    const on = all();
    expect(screen.queryByText(/Nothing new is learned while this is off/)).toBeNull();
    cleanup();
    await show({ extraction_enabled: false });
    expect(screen.getByText(/Nothing new is learned while this is off/)).toBeInTheDocument();
    await waitFor(() => expect(all()).toEqual(on));
    expect(on).toContain('model-Model that reads the messages');
    expect(screen.getByRole('button', { name: 'Run now' })).toBeInTheDocument();
  });

  it('counts no step as changed that was told to follow the default', async () => {
    const inheriting = { ...shipped, ...Object.fromEntries(STAGES.map(stage => [`${stage}_model`, 'inherit'])) };
    const advanced = await show({ contradiction_model: 'openrouter:a/b', correction_model: '' }, vi.fn(), inheriting);
    await waitFor(() => expect(advanced).toHaveTextContent('Advanced · 1 changed'));
    await userEvent.click(advanced);
    await userEvent.click(screen.getByRole('button', { name: 'Use for every step' }));
    expect(advanced).toHaveTextContent(/^Advanced$/);
    await waitFor(() => expect(mockSave).toHaveBeenCalledWith({ contradiction_model: 'inherit', correction_model: 'inherit' }), { timeout: 2000 });
  });

  it('says what a run did', async () => {
    const learn = vi.fn().mockResolvedValue({ success: true, duration_ms: 1, errors: [], results: { consolidate: { facts: 3, entities: 1 } } });
    await show({ job_consolidate_interval: 20 }, learn);
    const run = screen.getByRole('button', { name: 'Run now' });
    expect(run).toHaveAccessibleDescription('Run now instead of waiting for the next 20-minute check.');
    await userEvent.click(run);
    expect(learn).toHaveBeenCalledWith(['consolidate']);
    await waitFor(() => expect(notify.notify).toHaveBeenCalledWith({ kind: 'success', message: 'Learned 3 facts and 1 entity.' }));
  });

  it('saves a choice made a moment ago before it runs', async () => {
    const learn = vi.fn().mockResolvedValue({ results: { consolidate: { facts: 0, entities: 0 } } });
    await show({ extraction_enabled: false }, learn);
    await userEvent.click(screen.getByRole('checkbox', { name: 'Learn from chats' }));
    await userEvent.click(screen.getByRole('button', { name: 'Run now' }));
    await waitFor(() => expect(learn).toHaveBeenCalledOnce());
    expect(mockSave).toHaveBeenCalledWith({ extraction_enabled: true });
    expect(mockSave.mock.invocationCallOrder[0]).toBeLessThan(learn.mock.invocationCallOrder[0]);
  });
});
