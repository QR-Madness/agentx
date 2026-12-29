/**
 * MemoryWorkbench — full-screen, immersive Memory explorer.
 *
 * Replaces the old xxl-drawer `MemoryPanel` (200px rail + single canvas) with a
 * bare `inset:0` surface (the UnifiedSettings pattern — registered in
 * FULLSCREEN_SURFACES so it owns its own backdrop + close) laid out as a top tab
 * bar over a list+detail canvas per area. Channel scoping, an Overview home, and
 * a Procedures area surface data the old panel never showed; the existing
 * editors (EntityDetail / FactDetail) are reused, re-hosted in a roomy detail
 * pane. Mobile collapses the split to one pane at a time.
 */

import { useState, useRef, useEffect } from 'react';
import {
  LayoutDashboard, Users, FileText, Zap, ListChecks, GitBranch, History, Clock,
  Search, RefreshCw, ChevronLeft, X, Download, Upload, AlertTriangle, Check,
  PackageOpen,
} from 'lucide-react';
import { MemoryIcon } from '../common/MemoryIcon';
import {
  useMemoryEntities, useMemoryFacts, useMemoryStrategies, useMemoryProcedures,
  useMemoryStats, useMemoryChannels, useConsolidate, useExportMemory, useImportMemory,
  useExtractMemory,
} from '../../lib/hooks';
import { useConfirm } from '../ui/ConfirmDialog';
import { useIsMobile } from '../../lib/hooks';
import type { MemoryExport, MemoryFact, MemoryStrategy, MemoryProcedure } from '../../lib/api';
import { useNotify } from '../../contexts/NotificationContext';
import { useEscapeToClose } from '../../contexts/ModalContext';
import { downloadJson, readJsonFile, fileTimestamp } from '../../lib/fileTransfer';
import { describeRun, learningIsOff } from '../../lib/learningRun';
import { countOf } from '../../lib/format';
import { JobsPanel } from '../JobsPanel';
import { EntityListView } from './EntityListView';
import { FactListView } from './FactListView';
import { StrategyListView } from './StrategyListView';
import { ProcedureListView } from './ProcedureListView';
import { EntityDetail } from './EntityDetail';
import { FactDetail } from './FactDetail';
import { StrategyDetail } from './StrategyDetail';
import { ProcedureDetail } from './ProcedureDetail';
import { MemoryGraphView } from './MemoryGraphView';
import { UserHistoryTab } from './UserHistoryTab';
import { OverviewPanel } from './OverviewPanel';
import { Pagination } from './Pagination';
import type { MemoryArea } from './types';
import { FACT_STATE_LABEL, type FactStateFilter } from './factWords';
import {
  Button, Input, Slider,
  Select, SelectTrigger, SelectValue, SelectContent, SelectItem,
} from '../ui';
import '../../styles/MemoryPanel.css';
import '../../styles/MemoryWorkbench.css';

const AREAS: { id: MemoryArea; label: string; icon: React.ReactNode }[] = [
  { id: 'overview', label: 'Overview', icon: <LayoutDashboard size={16} /> },
  { id: 'entities', label: 'Entities', icon: <Users size={16} /> },
  { id: 'facts', label: 'Facts', icon: <FileText size={16} /> },
  { id: 'strategies', label: 'Strategies', icon: <Zap size={16} /> },
  { id: 'procedures', label: 'Procedures', icon: <ListChecks size={16} /> },
  { id: 'explore', label: 'Explore', icon: <GitBranch size={16} /> },
  { id: 'user-history', label: 'History', icon: <History size={16} /> },
  { id: 'jobs', label: 'Jobs', icon: <Clock size={16} /> },
];

const ALL_CHANNELS = '_all';

export function MemoryWorkbench({ onClose }: { onClose: () => void }) {
  const isMobile = useIsMobile();
  const [activeArea, setActiveArea] = useState<MemoryArea>('overview');
  const [channel, setChannel] = useState<string>(ALL_CHANNELS);
  const [searchQuery, setSearchQuery] = useState('');
  const [currentPage, setCurrentPage] = useState(1);
  const [confidenceFilter, setConfidenceFilter] = useState(0);
  const [factState, setFactState] = useState<FactStateFilter>('in_use');

  const [selectedEntityId, setSelectedEntityId] = useState<string | null>(null);
  const [selectedFact, setSelectedFact] = useState<MemoryFact | null>(null);
  const [selectedStrategy, setSelectedStrategy] = useState<MemoryStrategy | null>(null);
  const [selectedProcedure, setSelectedProcedure] = useState<MemoryProcedure | null>(null);

  const [consolidateMessage, setConsolidateMessage] = useState<{ type: 'success' | 'error'; text: string } | null>(null);
  // Bumped by reloadAll: the Explore graph runs its own queries and refetches when this changes.
  const [graphRefreshToken, setGraphRefreshToken] = useState(0);

  const { stats, loading: statsLoading, refresh: refreshStats } = useMemoryStats();
  const { channels, refresh: refreshChannels } = useMemoryChannels();
  const channelName = (name: string) => channels.find(c => c.name === name)?.label ?? name;
  const { consolidate, loading: consolidating } = useConsolidate();
  const { mutate: exportMemory, loading: exporting } = useExportMemory();
  const { mutate: importMemory, loading: importing } = useImportMemory();
  const { mutate: extractMemory, loading: extracting } = useExtractMemory();
  const confirm = useConfirm();
  const { notifySuccess, notifyError } = useNotify();

  const fileInputRef = useRef<HTMLInputElement>(null);
  const [pendingImport, setPendingImport] = useState<{ data: MemoryExport; fileName: string } | null>(null);
  const [importMode, setImportMode] = useState<'merge' | 'replace'>('merge');

  const {
    entities, total: entitiesTotal, hasNext: entitiesHasNext,
    loading: entitiesLoading, error: entitiesError, refresh: refreshEntities,
  } = useMemoryEntities(channel, currentPage, searchQuery);

  const {
    facts, total: factsTotal, counts: factCounts, hasNext: factsHasNext,
    loading: factsLoading, error: factsError, refresh: refreshFacts,
  } = useMemoryFacts(channel, currentPage, confidenceFilter / 100, searchQuery, factState);
  const factsInAll = Object.values(factCounts ?? {}).reduce((sum, n) => sum + n, 0);
  const otherStates = factState !== 'all' && factsInAll > (factCounts?.[factState] ?? 0);

  // The last fact of a page can leave the list: forgotten, deleted, or no longer a match.
  useEffect(() => {
    if (activeArea === 'facts' && facts.length === 0 && currentPage > 1) setCurrentPage(currentPage - 1);
  // Only when an answer arrives: until then the list is that of the page before.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [facts]);

  const {
    strategies, total: strategiesTotal, hasNext: strategiesHasNext,
    loading: strategiesLoading, error: strategiesError, refresh: refreshStrategies,
  } = useMemoryStrategies(channel, currentPage);

  const {
    procedures, total: proceduresTotal, hasNext: proceduresHasNext,
    loading: proceduresLoading, error: proceduresError, refresh: refreshProcedures,
  } = useMemoryProcedures(channel, currentPage);

  // ESC to close + body scroll lock (bare full-screen surface owns these).
  useEscapeToClose(onClose);
  useEffect(() => {
    document.body.style.overflow = 'hidden';
    return () => { document.body.style.overflow = ''; };
  }, []);

  const clearSelection = () => {
    setSelectedEntityId(null);
    setSelectedFact(null);
    setSelectedStrategy(null);
    setSelectedProcedure(null);
  };

  const handleAreaChange = (area: MemoryArea) => {
    setActiveArea(area);
    setCurrentPage(1);
    setSearchQuery('');
    setConfidenceFilter(0);
    setFactState('in_use');
    clearSelection();
  };

  const handleChannelChange = (next: string) => {
    setChannel(next);
    setCurrentPage(1);
    clearSelection();
  };

  const openChannelEntities = (next: string) => {
    setChannel(next);
    setCurrentPage(1);
    setSearchQuery('');
    clearSelection();
    setActiveArea('entities');
  };

  // Refetch everything the workbench shows, the Explore graph included, keeping
  // the page, filters and selection. Extract resets the channel instead, so its
  // hooks refetch through their inputs.
  const reloadAll = () => {
    refreshStats();
    refreshChannels();
    refreshEntities();
    refreshFacts();
    refreshStrategies();
    refreshProcedures();
    setGraphRefreshToken(token => token + 1);
  };

  const handleConsolidate = async () => {
    try {
      const result = await consolidate();
      const learned = result.results?.consolidate;
      const [e, f, r] = [learned?.entities, learned?.facts, learned?.relationships].map(n => Number(n ?? 0));
      const { kind, message } = describeRun(result);
      setConsolidateMessage(kind === 'success'
        ? { type: 'success', text: `Extracted ${countOf(e, 'entity', 'entities')}, ${countOf(f, 'fact')}, ${countOf(r, 'relationship')}` }
        : { type: 'error', text: learningIsOff(learned) ? `${message} Turn it on in Settings, under Memory, Consolidation.` : message });
      setTimeout(() => setConsolidateMessage(null), 5000);
    } catch (err) {
      setConsolidateMessage({ type: 'error', text: `Consolidation failed: ${(err as Error).message}` });
      setTimeout(() => setConsolidateMessage(null), 5000);
    }
    // Reload even after a failure: the pipeline runs every job and fails the
    // run if any one fails, so the other jobs may still have written.
    reloadAll();
  };

  const handleExport = async () => {
    const data = await exportMemory({ channel });
    if (!data) { notifyError('Could not export memory', 'Export failed'); return; }
    downloadJson(data, `agentx-memory-${fileTimestamp()}.json`);
    notifySuccess('Memory snapshot downloaded', 'Export complete');
  };

  const handleExtract = async () => {
    if (channel === ALL_CHANNELS) return;
    const dry = await extractMemory({ channels: [channel], dryRun: true });
    if (!dry) { notifyError('Could not preview the extract', 'Extract failed'); return; }
    const total = Object.values(dry.counts).reduce((sum, n) => sum + n, 0);
    const ok = await confirm({
      title: `Extract "${channelName(channel)}"?`,
      body: (
        <>
          <p>
            Exports this channel to the vault, <strong>verifies the artifact</strong>,
            then <strong>removes it from live memory</strong> ({countOf(total, 'item')};
            {' '}{Object.entries(dry.counts).filter(([, n]) => n > 0)
              .map(([k, n]) => `${k.replace(/_/g, ' ')}: ${n.toLocaleString()}`).join(', ') || 'empty'}).
          </p>
          <p>The artifact stays on the server at <code>{dry.file}</code> — nothing is deleted unless it verifies.</p>
          {dry.transcript_rows_left > 0 && (
            <p>
              {dry.transcript_rows_left === 1
                ? '1 message stays in the history: memory does not hold its conversation.'
                : `${dry.transcript_rows_left} messages stay in the history: memory does not hold their conversations.`}
            </p>
          )}
        </>
      ),
      confirmLabel: 'Extract',
      danger: true,
    });
    if (!ok) return;
    const receipt = await extractMemory({ channels: [channel], confirm: true });
    if (!receipt) { notifyError('Could not extract the channel', 'Extract failed'); return; }
    if (!receipt.verified || !receipt.wiped) {
      notifyError(receipt.error ?? 'Verify failed — nothing was deleted; the artifact was kept.', 'Extract aborted');
      return;
    }
    notifySuccess(`Extracted ${channelName(channel)} to the vault (${receipt.file})`, 'Extract complete');
    setChannel(ALL_CHANNELS);
    setCurrentPage(1);
    clearSelection();
    refreshStats();
    refreshChannels();
    refreshEntities();
    refreshFacts();
  };

  const handleFilePicked = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const data = await readJsonFile<MemoryExport>(file);
      if (!data || typeof data.schema_version !== 'number') {
        notifyError('That file is not a memory export', 'Invalid file');
        return;
      }
      setImportMode('merge');
      setPendingImport({ data, fileName: file.name });
    } catch (err) {
      notifyError(err as Error, 'Could not read file');
    }
  };

  const handleConfirmImport = async () => {
    if (!pendingImport) return;
    const result = await importMemory(pendingImport.data, importMode);
    if (!result) { notifyError('Import failed', 'Import error'); return; }
    const created = Object.values(result.imported).reduce((sum, c) => sum + c.created, 0);
    notifySuccess(
      `${importMode === 'replace' ? 'Replaced' : 'Merged'} memory — ${countOf(created, 'new record')}` +
        (result.recomputed_embeddings ? `, ${countOf(result.recomputed_embeddings, 'embedding')} recomputed` : ''),
      'Import complete',
    );
    setPendingImport(null);
    reloadAll();
  };

  // ── Master-detail (desktop: side-by-side; mobile: one pane at a time) ──
  const renderSplit = (hasSelection: boolean, master: React.ReactNode, detail: React.ReactNode) => {
    if (isMobile) {
      if (hasSelection) {
        return (
          <div className="mem-detail is-mobile">
            <button type="button" className="mem-back" onClick={clearSelection}>
              <ChevronLeft size={16} /> Back
            </button>
            {detail}
          </div>
        );
      }
      return <div className="mem-master is-mobile">{master}</div>;
    }
    return (
      <div className={`mem-split${hasSelection ? ' detail-open' : ''}`}>
        <div className="mem-master">{master}</div>
        {hasSelection && <div className="mem-detail">{detail}</div>}
      </div>
    );
  };

  const searchField = (placeholder: string) => (
    <div className="mem-filters">
      <Input
        icon={<Search size={16} />}
        placeholder={placeholder}
        value={searchQuery}
        onChange={e => { setSearchQuery(e.target.value); setCurrentPage(1); }}
      />
    </div>
  );

  const renderArea = () => {
    switch (activeArea) {
      case 'overview':
        return <OverviewPanel stats={stats} loading={statsLoading} onOpenChannel={openChannelEntities} channelName={channelName} />;

      case 'explore':
        return <div className="mem-fill"><MemoryGraphView channel={channel} refreshToken={graphRefreshToken} /></div>;

      case 'user-history':
        return <div className="mem-fill"><UserHistoryTab /></div>;

      case 'jobs':
        return <div className="mem-fill mem-scroll"><JobsPanel /></div>;

      case 'entities':
        return renderSplit(
          !!selectedEntityId,
          <>
            {searchField('Search entities…')}
            <div className="memory-list-container card">
              <EntityListView
                entities={entities} total={entitiesTotal ?? 0}
                loading={entitiesLoading} error={entitiesError}
                selectedEntityId={selectedEntityId} onSelectEntity={setSelectedEntityId}
                channelName={channelName}
              />
            </div>
            <Pagination page={currentPage} hasNext={entitiesHasNext ?? false} onPageChange={setCurrentPage} />
          </>,
          selectedEntityId && (
            <EntityDetail
              entityId={selectedEntityId}
              channelName={channelName}
              onClose={clearSelection}
              onDeleted={() => { clearSelection(); refreshEntities(); refreshStats(); }}
              onRefreshList={refreshEntities}
            />
          ),
        );

      case 'facts':
        return renderSplit(
          !!selectedFact,
          <>
            <div className="mem-filters">
              <Input
                icon={<Search size={16} />}
                placeholder="Search facts…"
                value={searchQuery}
                onChange={e => { setSearchQuery(e.target.value); setCurrentPage(1); }}
              />
              <Select value={factState} onValueChange={v => { setFactState(v as FactStateFilter); setCurrentPage(1); }}>
                <SelectTrigger className="mem-fact-state" aria-label="Which facts">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {(['in_use', 'replaced', 'forgotten'] as const).map(state => (
                    <SelectItem key={state} value={state}>{FACT_STATE_LABEL[state]} ({factCounts?.[state] ?? 0})</SelectItem>
                  ))}
                  <SelectItem value="all">All facts ({factsInAll})</SelectItem>
                </SelectContent>
              </Select>
              <div className="mem-confidence">
                <label>Min confidence: {confidenceFilter}%</label>
                <Slider
                  aria-label="Minimum confidence"
                  min={0} max={100} step={1}
                  value={[confidenceFilter]}
                  onValueChange={([v]) => { setConfidenceFilter(v); setCurrentPage(1); }}
                />
              </div>
            </div>
            <div className="memory-list-container card">
              <FactListView
                facts={facts} total={factsTotal ?? 0}
                loading={factsLoading} error={factsError}
                selectedFactId={selectedFact?.id ?? null} onSelectFact={setSelectedFact}
                channelName={channelName} showState={factState === 'all'}
                onShowAll={otherStates ? () => { setFactState('all'); setCurrentPage(1); } : undefined}
              />
            </div>
            <Pagination page={currentPage} hasNext={factsHasNext ?? false} onPageChange={setCurrentPage} />
          </>,
          selectedFact && (
            <FactDetail
              fact={selectedFact}
              channelName={channelName}
              onClose={clearSelection}
              onDeleted={() => { clearSelection(); refreshFacts(); refreshStats(); refreshChannels(); }}
              onUpdated={updated => { setSelectedFact(updated); refreshFacts(); refreshStats(); refreshChannels(); }}
              onNavigateEntity={id => { clearSelection(); setActiveArea('entities'); setSelectedEntityId(id); }}
            />
          ),
        );

      case 'strategies':
        return renderSplit(
          !!selectedStrategy,
          <>
            <div className="memory-list-container card">
              <StrategyListView
                strategies={strategies} total={strategiesTotal ?? 0}
                loading={strategiesLoading} error={strategiesError}
                selectedStrategyId={selectedStrategy?.id ?? null} onSelectStrategy={setSelectedStrategy}
                channelName={channelName}
              />
            </div>
            <Pagination page={currentPage} hasNext={strategiesHasNext ?? false} onPageChange={setCurrentPage} />
          </>,
          selectedStrategy && <StrategyDetail strategy={selectedStrategy} channelName={channelName} onClose={clearSelection} />,
        );

      case 'procedures':
        return renderSplit(
          !!selectedProcedure,
          <>
            <div className="memory-list-container card">
              <ProcedureListView
                procedures={procedures} total={proceduresTotal ?? 0}
                loading={proceduresLoading} error={proceduresError}
                selectedProcedureId={selectedProcedure?.id ?? null} onSelectProcedure={setSelectedProcedure}
              />
            </div>
            <Pagination page={currentPage} hasNext={proceduresHasNext ?? false} onPageChange={setCurrentPage} />
          </>,
          selectedProcedure && <ProcedureDetail procedure={selectedProcedure} channelName={channelName} onClose={clearSelection} />,
        );

      default:
        return null;
    }
  };

  return (
    <>
      <div className="mem-workbench-backdrop" onClick={onClose} />
      <div className="mem-workbench" role="dialog" aria-modal="true" aria-label="Memory Explorer">
        {/* Header */}
        <header className="mem-header">
          <div className="mem-title">
            <MemoryIcon size={16} className="mem-title-icon" />
            <span>Memory</span>
          </div>
          <div className="mem-header-actions">
            <Select value={channel} onValueChange={handleChannelChange}>
              <SelectTrigger className="mem-channel-select" aria-label="Memory channel">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={ALL_CHANNELS}>Everything</SelectItem>
                {channels.map(c => (
                  <SelectItem key={c.name} value={c.name}>
                    {c.label ?? c.name} · {countOf(c.item_counts.facts, 'fact')}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <Button variant="primary" onClick={handleConsolidate} disabled={consolidating}
              title="Run consolidation to extract entities and facts">
              {consolidating
                ? <><RefreshCw size={16} className="spin" /> Consolidating…</>
                : <><Zap size={16} /> Consolidate</>}
            </Button>
            <Button variant="ghost" onClick={handleExport} disabled={exporting}
              title="Download a round-trippable JSON snapshot">
              {exporting ? <RefreshCw size={16} className="spin" /> : <Download size={16} />}
              <span className="mem-action-label"> Export</span>
            </Button>
            <Button variant="ghost" onClick={() => fileInputRef.current?.click()} disabled={importing}
              title="Import a memory snapshot from JSON">
              <Upload size={16} /><span className="mem-action-label"> Import</span>
            </Button>
            <Button variant="ghost" onClick={handleExtract}
              disabled={extracting || channel === ALL_CHANNELS}
              title={channel === ALL_CHANNELS
                ? 'Select a channel to extract it to the vault'
                : 'Extract this channel: export to the vault, verify, then remove it from live memory'}>
              {extracting ? <RefreshCw size={16} className="spin" /> : <PackageOpen size={16} />}
              <span className="mem-action-label"> Extract</span>
            </Button>
            <Button variant="ghost" onClick={reloadAll}
              disabled={statsLoading} title="Refresh">
              <RefreshCw size={18} className={statsLoading ? 'spin' : ''} />
            </Button>
            <Button variant="ghost" onClick={onClose} title="Close" aria-label="Close Memory">
              <X size={20} />
            </Button>
          </div>
        </header>

        <input ref={fileInputRef} type="file" accept="application/json,.json"
          onChange={handleFilePicked} style={{ display: 'none' }} />

        {/* Tab bar */}
        <nav className="mem-tabs" aria-label="Memory areas">
          {AREAS.map(area => (
            <button
              key={area.id}
              type="button"
              className={`mem-tab${activeArea === area.id ? ' active' : ''}`}
              onClick={() => handleAreaChange(area.id)}
            >
              {area.icon}
              <span>{area.label}</span>
            </button>
          ))}
        </nav>

        {/* Transient banners */}
        {(pendingImport || consolidateMessage) && (
          <div className="mem-banners">
            {pendingImport && (
              <div className={`import-confirm ${importMode === 'replace' ? 'destructive' : ''}`}>
                <div className="import-confirm-head">
                  <Upload size={16} />
                  <span>Import <strong>{pendingImport.fileName}</strong></span>
                  <button className="dismiss-btn" onClick={() => setPendingImport(null)} title="Cancel"><X size={14} /></button>
                </div>
                <div className="import-mode-toggle">
                  <button className={importMode === 'merge' ? 'active' : ''} onClick={() => setImportMode('merge')}>
                    Merge <span>upsert; keeps existing</span>
                  </button>
                  <button className={importMode === 'replace' ? 'active' : ''} onClick={() => setImportMode('replace')}>
                    Replace <span>wipe channel first</span>
                  </button>
                </div>
                {importMode === 'replace' && (
                  <p className="import-warning">
                    <AlertTriangle size={14} /> Replace deletes the snapshot's channel(s) for this user before importing. This cannot be undone.
                  </p>
                )}
                <div className="import-confirm-actions">
                  <Button variant={importMode === 'replace' ? 'danger' : 'primary'} onClick={handleConfirmImport} disabled={importing}>
                    {importing
                      ? <><RefreshCw size={14} className="spin" /> Importing…</>
                      : <><Check size={14} /> {importMode === 'replace' ? 'Replace & Import' : 'Merge Import'}</>}
                  </Button>
                  <Button variant="ghost" onClick={() => setPendingImport(null)} disabled={importing}>Cancel</Button>
                </div>
              </div>
            )}
            {consolidateMessage && (
              <div className={`consolidate-message ${consolidateMessage.type}`}>
                {consolidateMessage.type === 'success' ? <Zap size={16} /> : <X size={16} />}
                <span>{consolidateMessage.text}</span>
                <button className="dismiss-btn" onClick={() => setConsolidateMessage(null)}><X size={14} /></button>
              </div>
            )}
          </div>
        )}

        {/* Active area */}
        <div className="mem-body">{renderArea()}</div>
      </div>
    </>
  );
}

export default MemoryWorkbench;
