/**
 * How agents find what memory holds. The page opens on the ways to search, each a switch;
 * the knobs of the ways that are on sit under Advanced, a part for each, so that all the
 * knobs of one way are in one place. No defaults are typed here: values, bounds and help
 * come from the settings manifest (see memoryFields).
 */

import { RefreshCw } from 'lucide-react';
import { useSettingsAutosave } from '../../lib/hooks';
import { RecallSettings, api } from '../../lib/api';
import { useNotify } from '../../contexts/NotificationContext';
import { Button } from '../ui';
import { useSettingsManifest } from '../unified-settings/SettingsManifestContext';
import { SettingsSection, SaveStatusChip } from '../settings/fields';
import { SettingsPart, memoryFields } from './memoryFields';

/** Autosave draft shape (index signature required by useSettingsAutosave). */
type RecallDraft = RecallSettings & Record<string, unknown>;

export function RecallSettingsPanel() {
  const { notifyError } = useNotify();
  const manifest = useSettingsManifest();
  const { settings, loading, error, status, update, refresh } =
    useSettingsAutosave<RecallDraft>({
      load: async () => (await api.getRecallSettings()) as RecallDraft,
      save: changed => api.updateRecallSettings(changed),
      onError: err => notifyError(err, 'Recall settings'),
    });

  if (loading) {
    return (
      <div className="settings-panel">
        <div className="memory-loading">
          <RefreshCw size={24} className="spin" />
          <span>Loading recall settings...</span>
        </div>
      </div>
    );
  }

  if (!settings) {
    return (
      <div className="settings-panel">
        <div className="memory-error">
          <p>Failed to load recall settings{error ? `: ${error.message}` : ''}</p>
          <Button variant="secondary" onClick={() => refresh()}>Try again</Button>
        </div>
      </div>
    );
  }

  const { value, toggle, number, share, text, model, temperature, advanced } = memoryFields(
    settings, patch => update(patch as Partial<RecallDraft>), manifest,
  );
  const on = (key: keyof RecallSettings) => value(key, false);

  return (
    <div className="settings-panel recall-settings">
      <SettingsSection
        title="How agents find what memory holds"
        description="Each way below searches differently. The results are merged, so turning one on finds more; it replaces nothing."
        actions={<SaveStatusChip status={status} />}
      >
        <div className="settings-grid">
          {toggle('recall_enable_hybrid', 'By words and by meaning', 'Hybrid search: the same words, or a similar sense')}
          {toggle('recall_enable_entity_centric', 'Through people, places and things', 'Facts about whatever the question names')}
          {toggle('recall_enable_query_expansion', 'With other phrasings', '“When is my birthday?” also searches for “birthday is”')}
          {toggle('cross_encoder_enabled', 'Rank the results again', 'A slower, more exact look at the best matches')}
          {toggle('recall_enable_hyde', 'Imagine the answer first', 'HyDE. One model call for each question')}
          {toggle('recall_enable_self_query', 'Take dates and names from the question', 'Self-query. One model call for each question')}
          {toggle('recall_formulate_enabled', 'Ask again for a follow-up', '“And where does she teach?” is restated with whom it means. One model call when the message finds nothing by itself')}
        </div>
      </SettingsSection>

      {advanced(() => <>
        <SettingsPart title="All ways">
          {share('recall_min_confidence', 'Leave out facts below a confidence of')}
        </SettingsPart>
        {on('recall_enable_hybrid') && (
          <SettingsPart title="By words and by meaning">
            {share('recall_hybrid_bm25_weight', 'Weight of the words', { step: 0.1 })}
            {share('recall_hybrid_vector_weight', 'Weight of the meaning', { step: 0.1 })}
            {number('recall_hybrid_rrf_k', 'Rank fusion k', 60)}
          </SettingsPart>
        )}
        {on('recall_enable_entity_centric') && (
          <SettingsPart title="Through people, places and things">
            {share('recall_entity_similarity_threshold', 'The question means an entity from a likeness of', { min: 0.3, max: 0.95 })}
            {number('recall_entity_max_entities', 'Entities per question, at most', 5)}
          </SettingsPart>
        )}
        {on('recall_enable_query_expansion') && (
          <SettingsPart title="With other phrasings">
            {number('recall_expansion_max_variants', 'Phrasings per question, at most', 3)}
          </SettingsPart>
        )}
        {on('cross_encoder_enabled') && (
          <SettingsPart title="Rank the results again">
            {text('cross_encoder_model', 'Cross-encoder model', 'cross-encoder/ms-marco-MiniLM-L-6-v2')}
            {number('recall_candidate_pool', 'Results to rank', 50)}
            {number('recall_ce_max_demotion', 'Places a result may fall, at most', 0)}
          </SettingsPart>
        )}
        {on('recall_enable_hyde') && (
          <SettingsPart title="Imagine the answer first">
            {model('recall_hyde_model', 'Model')}
            {temperature('recall_hyde_temperature', 'recall_hyde_model')}
            {number('recall_hyde_max_tokens', 'Max tokens', 150)}
          </SettingsPart>
        )}
        {on('recall_formulate_enabled') && (
          <SettingsPart title="Ask again for a follow-up">
            {model('recall_formulate_model', 'Model')}
            {number('recall_formulate_below', 'Ask again when the best match scores below', 0)}
            {number('recall_formulate_timeout', 'Wait for the model, in seconds', 2)}
          </SettingsPart>
        )}
        {on('recall_enable_self_query') && (
          <SettingsPart title="Take dates and names from the question">
            {model('recall_self_query_model', 'Model')}
            {temperature('recall_self_query_temperature', 'recall_self_query_model')}
            {number('recall_self_query_max_tokens', 'Max tokens', 200)}
          </SettingsPart>
        )}
        <SettingsPart title="Whose words">
          {toggle('recall_first_person_guard', 'Rank doubtful “I” facts lower', 'Facts that may be about the agent and not about you')}
          {on('recall_first_person_guard') && share('recall_first_person_penalty', 'How much lower')}
        </SettingsPart>
      </>)}
    </div>
  );
}
