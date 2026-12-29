/**
 * What memory learns from chats, and how. The page opens on the choices that decide what
 * AgentX does; how it does it (models, limits, thresholds, intervals, repairs) is folded
 * away under Advanced, whose title says how many of those were changed. Every setting that
 * the manifest places on this page has its control here.
 */

import { useState, useEffect, useId } from 'react';
import { RefreshCw, X, RotateCcw } from 'lucide-react';
import { useApi, useSettingsAutosave } from '../../lib/hooks';
import { ConsolidationSettings, api, type ConsolidateResult, type ModelRoleMember, type ModelRoleName } from '../../lib/api';
import { useNotify } from '../../contexts/NotificationContext';
import { Badge, Button, Checkbox, Label } from '../ui';
import { useConfirm } from '../ui/ConfirmDialog';
import { SettingsSection, SaveStatusChip } from '../settings/fields';
import { useSettingsManifest } from '../unified-settings/SettingsManifestContext';
import { describeRun } from '../../lib/learningRun';
import { countOf } from '../../lib/format';
import { SettingsPart, memoryFields } from './memoryFields';

const CONSOLIDATE_JOBS: { id: string; label: string }[] = [
  { id: 'consolidate', label: 'Facts and entities' },
  { id: 'patterns', label: 'Strategies that worked' },
  { id: 'promote', label: 'Share lasting facts with all chats' },
];

/** The stage models that follow their role, or the default above them, unless one is named.
 *  (`trajectory_compression_model` is on Conversation Context: "use for all" must not reach it.) */
const STAGE_MODELS = [
  'combined_extraction_model', 'contradiction_model', 'correction_model', 'procedural_distill_model',
] as const satisfies readonly (keyof ConsolidationSettings)[];

const ROLE_LABELS: Record<ModelRoleName, string> = {
  fast_utility: 'Fast Utility',
  deep_reasoning: 'Deep Reasoning',
  summarizer: 'Summarizer',
};

/** Autosave draft shape (index signature required by useSettingsAutosave). */
type ConsolidationDraft = ConsolidationSettings & Record<string, unknown>;

/** Human-readable tail of a provider:model id. */
function shortModel(id: string): string {
  const idx = id.indexOf(':');
  return idx >= 0 ? id.slice(idx + 1) : id;
}

/**
 * Effective-model chip under a stage's model picker (GET /api/models/roles).
 * Explicit values render nothing — the picker already shows them; stages
 * following their role get an accent badge, unset stages note the fallback chain.
 */
function StageRoleChip({
  members,
  member,
}: {
  members: ModelRoleMember[] | undefined;
  member: string;
}) {
  const m = members?.find(x => x.member === member);
  if (!m || m.following === 'explicit') return null;
  return (
    <div className="setting-hint">
      {m.following === 'role' ? (
        <Badge variant="accent" size="sm" title={m.effective}>
          Following {ROLE_LABELS[m.role]} · {shortModel(m.effective)}
        </Badge>
      ) : (
        <span>Follows the default model</span>
      )}
    </div>
  );
}

export function ConsolidationSettingsPanel({
  onConsolidate,
}: {
  onConsolidate: (jobs?: string[]) => Promise<ConsolidateResult>;
}) {
  const { notify, notifySuccess, notifyError } = useNotify();
  const confirm = useConfirm();
  const manifest = useSettingsManifest();
  const [consolidating, setConsolidating] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [consolidateJobs, setConsolidateJobs] = useState<string[]>(['consolidate']);
  const jobIdPrefix = useId();

  const { settings, loading, error, status, update, flush, refresh } =
    useSettingsAutosave<ConsolidationDraft>({
      load: async () => (await api.getConsolidationSettings()) as ConsolidationDraft,
      save: changed => api.updateConsolidationSettings(changed),
      onError: err => notifyError(err, 'Consolidation settings'),
    });

  // Effective-model/role chips for the stage pickers; re-fetched after each
  // successful save so the chips track the just-saved stage models.
  const { data: modelRoles, refresh: refreshModelRoles } = useApi(() => api.getModelRoles(), []);
  const roleMembers = modelRoles?.members;
  useEffect(() => {
    if (status === 'saved') void refreshModelRoles();
  }, [status, refreshModelRoles]);

  const handleConsolidate = async () => {
    setConsolidating(true);
    try {
      // A choice made a moment ago counts for this run, so it is saved first.
      if (await flush()) notify(describeRun(await onConsolidate(consolidateJobs)));
    } catch (err) {
      notifyError(err, 'Learning');
    } finally {
      setConsolidating(false);
    }
  };

  const handleReinitMemory = async () => {
    const proceed = await confirm({
      title: 'Read every chat again?',
      body: 'Every message counts as unread, and memory learns from all of them again. That takes model calls for every chat.',
      confirmLabel: 'Continue',
      danger: true,
    });
    if (!proceed) return;

    const deleteMemories = await confirm({
      title: 'Also delete existing memories?',
      body: 'Delete all existing entities, facts, and strategies, and rebuild from scratch? What you had forgotten stays forgotten. Choose "Keep memories" to keep existing memories and just reprocess conversations.',
      confirmLabel: 'Delete & rebuild',
      cancelLabel: 'Keep memories',
      danger: true,
    });

    setResetting(true);
    try {
      const result = await api.resetMemory(deleteMemories);
      let message = `Reset ${countOf(result.conversations_reset, 'conversation')} for reprocessing`;
      if (deleteMemories && result.memories_deleted !== undefined) {
        message += `, deleted ${countOf(result.memories_deleted, 'memory', 'memories')}`;
      }
      notifySuccess(message);
    } catch (err) {
      notifyError(err, 'Reset failed');
    } finally {
      setResetting(false);
    }
  };

  const handleClearStuckJobs = async () => {
    try {
      const result = await api.clearStuckJobs();
      notifySuccess(result.message);
    } catch (err) {
      notifyError(err, 'Failed to clear stuck jobs');
    }
  };

  const toggleJob = (job: string) => {
    setConsolidateJobs(prev =>
      prev.includes(job) ? prev.filter(j => j !== job) : [...prev, job]
    );
  };

  if (loading) {
    return (
      <div className="settings-panel">
        <div className="memory-loading">
          <RefreshCw size={24} className="spin" />
          <p>Loading settings...</p>
        </div>
      </div>
    );
  }

  if (!settings) {
    return (
      <div className="settings-panel">
        <div className="memory-error">
          <p>Failed to load settings{error ? `: ${error.message}` : ''}</p>
          <Button variant="ghost" onClick={refresh}>
            <RefreshCw size={16} /> Retry
          </Button>
        </div>
      </div>
    );
  }

  const { value, toggle, number, share, model, temperature, advanced, reset } = memoryFields(
    settings, patch => update(patch as Partial<ConsolidationDraft>), manifest,
  );
  const learning = value('extraction_enabled', true);

  return (
    <div className="settings-panel">
      <SettingsSection
        title="Learning from chats"
        description="After you write, AgentX reads the messages in the background and keeps what is worth knowing: facts, the people and things they are about, and how you like work done."
        actions={<SaveStatusChip status={status} />}
      >
        <div className="settings-grid">
          {toggle('extraction_enabled', 'Learn from chats')}
          {!learning && (
            <p className="setting-hint">
              Nothing new is learned while this is off. The choices in this section apply when it is on
              again, also to what you wrote meanwhile.
            </p>
          )}
          {toggle('contradiction_detection_enabled', 'Compare new facts with known ones', 'A fact is kept once, and a change replaces the old one')}
          {toggle('correction_detection_enabled', 'Act on corrections', '“No, I meant…” fixes what was stored')}
          <div className="setting-row">
            {model('combined_extraction_model', 'Model that reads the messages')}
            <StageRoleChip members={roleMembers} member="combined_extraction" />
          </div>
        </div>
      </SettingsSection>

      <SettingsSection title="In every chat">
        <div className="settings-grid">
          {toggle('salient_core_enabled', 'Key facts', 'The most important facts about you, whatever the question')}
          {toggle('reflex_core_enabled', 'Key procedures', 'The most important rules about how you like work done')}
        </div>
      </SettingsSection>

      <SettingsSection title="Learn now">
        <div className="consolidate-jobs">
          {CONSOLIDATE_JOBS.map(job => {
            const id = `${jobIdPrefix}-${job.id}`;
            return (
              <label key={job.id} className="job-checkbox flex items-center gap-2">
                <Checkbox
                  id={id}
                  checked={consolidateJobs.includes(job.id)}
                  onCheckedChange={() => toggleJob(job.id)}
                />
                <Label htmlFor={id}>{job.label}</Label>
              </label>
            );
          })}
        </div>
        <div className="consolidate-buttons">
          <Button
            variant="secondary"
            onClick={handleConsolidate}
            disabled={consolidating || consolidateJobs.length === 0}
            aria-describedby={`${jobIdPrefix}-run`}
          >
            {consolidating ? <><RefreshCw size={16} className="spin" /> Learning…</> : 'Run now'}
          </Button>
          <span className="setting-hint" id={`${jobIdPrefix}-run`}>
            Run now instead of waiting for the next {value('job_consolidate_interval', 15)}-minute check.
          </span>
        </div>
      </SettingsSection>

      {advanced(() => <>
        <SettingsPart
          title="Models"
          hint="A step without a model of its own follows its role (Settings → Model Roles), then this default, then your default chat model."
        >
          {model('feature_default_model', 'Default model for memory', 'Your default chat model')}
          <Button variant="secondary" onClick={() => reset(STAGE_MODELS)} title="Clear the model of every step">
            Use for every step
          </Button>
        </SettingsPart>

        <SettingsPart title="Reading the messages">
          {temperature('combined_extraction_temperature', 'combined_extraction_model')}
          {number('combined_extraction_max_tokens', 'Max tokens', 2000, 'A group of messages always gets at least 3,000')}
        </SettingsPart>

        <SettingsPart title="Comparing new facts with known ones">
          <div className="setting-row">
            {model('contradiction_model', 'Model')}
            <StageRoleChip members={roleMembers} member="contradiction" />
          </div>
          {temperature('contradiction_temperature', 'contradiction_model')}
          {number('contradiction_max_tokens', 'Max tokens', 2000)}
          {share('semantic_duplicate_threshold', 'May be the same fact from a likeness of', { min: 0.5, step: 0.01 })}
          {share('contradiction_similarity_threshold', 'Compare with facts from a likeness of', { min: 0.1 })}
          {number('contradiction_max_candidates', 'Known facts to compare with, at most', 10)}
        </SettingsPart>

        <SettingsPart title="Corrections">
          <div className="setting-row">
            {model('correction_model', 'Model')}
            <StageRoleChip members={roleMembers} member="correction" />
          </div>
          {temperature('correction_temperature', 'correction_model')}
          {number('correction_max_tokens', 'Max tokens', 2000)}
        </SettingsPart>

        <SettingsPart title="Procedures">
          <div className="setting-row">
            {model('procedural_distill_model', 'Model')}
            <StageRoleChip members={roleMembers} member="procedural_distill" />
          </div>
          {temperature('procedural_distill_temperature', 'procedural_distill_model')}
          {number('procedural_distill_max_tokens', 'Max tokens', 1000)}
          {number('procedural_distill_timeout_s', 'Give up after, in seconds', 90)}
          {number('procedural_distill_batch_limit', 'Corrections per run, at most', 100)}
          {share('procedural_dedupe_threshold', 'The same procedure from a likeness of', { min: 0.5, step: 0.01 })}
          {number('reflex_core_limit', 'Key procedures in a chat, at most', 0)}
        </SettingsPart>

        <SettingsPart title="Facts and entities">
          {toggle('link_autocreate_stub_entities', 'Add an entity for a name that memory does not know')}
          {share('promotion_min_confidence', 'Share a fact with all chats from a confidence of')}
          {number('salient_core_limit', 'Key facts in a chat, at most', 0)}
          {share('salient_core_min_salience', 'A key fact has an importance of at least')}
        </SettingsPart>

        <SettingsPart title="Facts without a connection">
          {toggle('entity_linking_enabled', 'Connect facts that have no connection yet', 'To the people, places and things that memory knows')}
          {number('job_entity_linking_interval', 'How often, in minutes', 30, 'A change applies when the server starts again')}
          {number('entity_linking_max_facts', 'Facts to look at per run, at most', 5000)}
          {number('entity_linking_max_ngram', 'Longest name to look for, in words', 4)}
        </SettingsPart>

        <SettingsPart title="How often, in minutes" hint="A change applies when the server starts again.">
          <div className="settings-grid intervals">
            {number('job_consolidate_interval', 'Learn from messages', 15)}
            {number('job_distill_procedures_interval', 'Write procedures', 30)}
            {number('job_promote_interval', 'Share facts with all chats', 60)}
          </div>
        </SettingsPart>

        <SettingsPart
          title="Repair"
          hint="Reading every chat again takes a model call for each of them. You can keep what memory has or rebuild it from the chats. Stuck jobs are runs that still count as running after a crash."
        >
          <div className="consolidate-buttons">
            <Button variant="ghost" className="reinit-btn" onClick={handleReinitMemory} disabled={resetting}>
              {resetting ? <><RefreshCw size={16} className="spin" /> Resetting…</> : <><RotateCcw size={16} /> Read every chat again…</>}
            </Button>
            <Button variant="ghost" onClick={handleClearStuckJobs}>
              <X size={16} /> Clear stuck jobs
            </Button>
          </div>
        </SettingsPart>
      </>)}
    </div>
  );
}
