import { describe, it, expect, vi, beforeEach } from 'vitest';
import { cleanup, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { RecallSettingsPanel } from './RecallSettingsPanel';
import { SettingsManifestProvider } from '../unified-settings/SettingsManifestContext';

vi.mock('../../contexts/NotificationContext', () => {
  const value = { notify: vi.fn(), notifyError: vi.fn(), notifySuccess: vi.fn(), dismiss: vi.fn() };
  return { useNotify: () => value };
});

// The model pickers open a catalog modal; stand them in with a plain readout.
// The stub forwards the manifest anchor, because whether the panel *passes* a
// binding is exactly what the golden section got wrong: its two model pickers
// shipped unbound, so search could find those keys and not land on them.
vi.mock('../common/ModelPickerField', () => ({
  ModelPickerField: ({ label, value, binding }: {
    label: string; value: string;
    binding?: { entry: { store: string; key: string } } | null;
  }) => (
    <div
      data-testid={`model-${label}`}
      data-setting={binding ? `${binding.entry.store}:${binding.entry.key}` : undefined}
    >
      {value || 'inherit'}
    </div>
  ),
}));

const SHIPPED = {
  recall_enable_hybrid: true,
  recall_enable_entity_centric: true,
  recall_enable_query_expansion: true,
  recall_enable_hyde: true,
  recall_enable_self_query: true,
  recall_formulate_enabled: true,
  recall_formulate_model: '',
  recall_formulate_below: 0,
  recall_formulate_timeout: 2,
  cross_encoder_enabled: true,
  cross_encoder_model: 'cross-encoder/ms-marco-MiniLM-L-6-v2',
  recall_candidate_pool: 50,
  recall_ce_max_demotion: 2,
  recall_hybrid_bm25_weight: 0.3,
  recall_hybrid_vector_weight: 0.7,
  recall_entity_similarity_threshold: 0.65,
  recall_entity_max_entities: 5,
  recall_expansion_max_variants: 3,
  recall_hyde_model: '',
  recall_hyde_temperature: 0.7,
  recall_hyde_max_tokens: 150,
  recall_self_query_model: '',
  recall_self_query_temperature: 0.2,
  recall_self_query_max_tokens: 200,
  recall_min_confidence: 0.5,
  recall_hybrid_rrf_k: 60,
  recall_first_person_guard: false,
  recall_first_person_penalty: 0.5,
};

const mockGetRecall = vi.fn();
const mockUpdateRecall = vi.fn().mockResolvedValue({ success: true, updated: [] });
const mockManifest = vi.fn();

vi.mock('../../lib/api', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>();
  return {
    ...actual,
    api: {
      getRecallSettings: () => mockGetRecall(),
      updateRecallSettings: (p: unknown) => mockUpdateRecall(p),
      getSettingsManifest: () => mockManifest(),
    },
  };
});

/** A manifest entry per recall key, so the panel can bind every control. */
function manifestFor(overrides: Record<string, unknown> = {}) {
  const values = { ...SHIPPED, ...overrides };
  return {
    version: 2,
    generated_at: '2026-08-02T00:00:00Z',
    counts: { total: Object.keys(SHIPPED).length },
    entries: Object.entries(SHIPPED).map(([key, shipped]) => ({
      key,
      store: 'memory' as const,
      type: typeof shipped,
      default: shipped,
      value: (values as Record<string, unknown>)[key],
      secret: false,
      writable_via: '/api/memory/recall-settings',
      ui_section: 'memory-recall',
      ...(key === 'recall_candidate_pool'
        ? { constraints: { min: 10, max: 200, step: 1 }, tier: 'essential' as const,
            help: { summary: 'How many candidates the reranker scores.' } }
        : {}),
    })),
  };
}

function renderPanel() {
  return render(
    <SettingsManifestProvider>
      <RecallSettingsPanel />
    </SettingsManifestProvider>
  );
}

beforeEach(() => {
  vi.clearAllMocks();
  mockGetRecall.mockResolvedValue({ ...SHIPPED });
  mockManifest.mockResolvedValue(manifestFor());
});

describe('RecallSettingsPanel', () => {
  it('opens on the ways to search, with their knobs folded away', async () => {
    renderPanel();
    const advanced = await screen.findByRole('button', { name: /^Advanced/ });
    expect(advanced).toHaveAttribute('aria-expanded', 'false');
    expect(screen.getAllByRole('checkbox')).toHaveLength(7);
    expect(screen.queryByRole('spinbutton')).toBeNull();
    await userEvent.click(advanced);
    expect(screen.getByRole('spinbutton', { name: 'Rank fusion k' })).toBeInTheDocument();
  });

  it('keeps all the knobs of one way in one part, and only of the ways that are on', async () => {
    mockGetRecall.mockResolvedValue({ ...SHIPPED, recall_enable_self_query: false });
    renderPanel();
    await screen.findByRole('button', { name: /^Advanced/ });
    const part = (title: string) => screen.queryAllByRole('heading', { name: title, level: 4, hidden: true })[0]?.parentElement;
    expect(part('Take dates and names from the question')).toBeUndefined();
    const answer = within(part('Imagine the answer first') as HTMLElement);
    expect(answer.getByTestId('model-Model')).toBeInTheDocument();
    expect(answer.getByRole('slider', { name: 'Temperature', hidden: true })).toBeInTheDocument();
    expect(answer.getByRole('spinbutton', { name: 'Max tokens', hidden: true })).toBeInTheDocument();
    const again = within(part('Ask again for a follow-up') as HTMLElement);
    expect(again.getByTestId('model-Model')).toBeInTheDocument();
    expect(again.getByRole('spinbutton', { name: 'Ask again when the best match scores below', hidden: true })).toBeInTheDocument();
    expect(again.getByRole('spinbutton', { name: 'Wait for the model, in seconds', hidden: true })).toBeInTheDocument();
  });

  it('counts the changed settings that Advanced shows, and no others', async () => {
    const changed = { recall_candidate_pool: 120, recall_hyde_model: 'openrouter:a/b' };
    mockGetRecall.mockResolvedValue({ ...SHIPPED, ...changed, recall_enable_hyde: false });
    renderPanel();
    const advanced = await screen.findByRole('button', { name: /^Advanced/ });
    await waitFor(() => expect(advanced).toHaveTextContent('Advanced · 1 changed'));
    cleanup();
    mockGetRecall.mockResolvedValue({ ...SHIPPED, ...changed, recall_enable_hyde: true });
    renderPanel();
    await waitFor(() => expect(screen.getByRole('button', { name: /^Advanced/ })).toHaveTextContent('Advanced · 2 changed'));
  });

  it('takes bounds and help from the manifest, not from local literals', async () => {
    renderPanel();
    const pool = await screen.findByRole('spinbutton', { name: 'Results to rank', hidden: true });
    expect(pool).toHaveAttribute('min', '10');
    expect(pool).toHaveAttribute('max', '200');
    expect(screen.getByRole('button', { name: 'About Results to rank', hidden: true })).toBeInTheDocument();
  });

  it('marks a changed setting and resets it to the shipped default', async () => {
    mockGetRecall.mockResolvedValue({ ...SHIPPED, recall_candidate_pool: 120 });
    mockManifest.mockResolvedValue(manifestFor({ recall_candidate_pool: 120 }));
    renderPanel();

    await screen.findByRole('spinbutton', { name: 'Results to rank', hidden: true });
    await waitFor(() =>
      expect(screen.getAllByLabelText('Changed from the default').length).toBeGreaterThan(0)
    );

    await userEvent.click(
      screen.getByRole('button', { name: 'Reset Results to rank to default', hidden: true })
    );
    await waitFor(() =>
      expect(screen.getByRole('spinbutton', { name: 'Results to rank', hidden: true })).toHaveValue(50)
    );
  });

  it('offers a retry when the settings fail to load', async () => {
    mockGetRecall.mockRejectedValue(new Error('backend down'));
    renderPanel();
    expect(await screen.findByRole('button', { name: 'Try again' })).toBeInTheDocument();
  });

  it('renders without a manifest at all', async () => {
    // The manifest is metadata: if it never arrives, the controls still work.
    mockManifest.mockRejectedValue(new Error('no manifest'));
    renderPanel();

    expect(await screen.findByRole('spinbutton', { name: 'Results to rank', hidden: true })).toHaveValue(50);
    expect(screen.queryByRole('button', { name: /^About/ })).not.toBeInTheDocument();
  });

  it('binds its model pickers too — the golden section has no unanchored keys', async () => {
    // HyDE and Self-Query each own a model. They shipped unbound because the
    // picker sat outside the field kit; search could find them and then drop
    // the user at the top of the section.
    const { container } = renderPanel();
    await screen.findByRole('spinbutton', { name: 'Results to rank', hidden: true });

    for (const key of ['recall_hyde_model', 'recall_self_query_model']) {
      expect(container.querySelector(`[data-setting="memory:${key}"]`)).toBeInTheDocument();
    }
  });
});

describe('RecallSettingsPanel — temperature notes', () => {
  const NOTE = /No effect on Anthropic models/;

  it('notes HyDE alone when only its model is a direct Anthropic model', async () => {
    mockGetRecall.mockResolvedValue({
      ...SHIPPED,
      recall_hyde_model: 'anthropic:claude-3-5-haiku-latest',
      recall_self_query_model: 'openrouter:anthropic/claude-3.5-haiku',
    });
    renderPanel();
    const [hyde, selfQuery] = await screen.findAllByRole('slider', { name: 'Temperature', hidden: true });
    expect(hyde).toHaveAccessibleDescription(NOTE);
    expect(selfQuery).not.toHaveAccessibleDescription(NOTE);
  });

  it('notes Self-Query alone when HyDE inherits its model', async () => {
    mockGetRecall.mockResolvedValue({
      ...SHIPPED,
      recall_hyde_model: 'inherit',
      recall_self_query_model: 'anthropic:claude-3-5-haiku-latest',
    });
    renderPanel();
    const [hyde, selfQuery] = await screen.findAllByRole('slider', { name: 'Temperature', hidden: true });
    expect(hyde).not.toHaveAccessibleDescription(NOTE);
    expect(selfQuery).toHaveAccessibleDescription(NOTE);
  });
});
