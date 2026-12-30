/**
 * RelayMenu — what you can do with the conversation in front of you, behind the
 * composer's Orbit button: rows in groups (attach or record, the conversation,
 * the background), and the runs still going and the finished ones, when there
 * are any. Desktop: a popover above the composer, whose Options panel has the
 * chat's settings (thinking, memory, teammates, model). Phone: a bottom sheet
 * that also has those four, because the composer's row is hidden there.
 *
 * A row at rest is plain. What is on has the accent, and memory off the warning
 * color: emphasis is for state (todo/backlog/interface-calm.md).
 */

import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import type { ComponentProps, ReactNode } from 'react';
import {
  Box,
  Brain,
  ChevronRight,
  Cpu,
  FolderOpen,
  Ghost,
  Gauge,
  Image as ImageIcon,
  Inbox,
  Lock,
  MemoryStick,
  Mic,
  Music,
  NotebookPen,
  Orbit,
  Paperclip,
  Play,
  Radio,
  Sparkles,
  Square,
  Telescope,
  Users,
  UserX,
  WandSparkles,
  X,
} from 'lucide-react';
import { api } from '../../../lib/api';
import type { ActiveChatRun, BackgroundChatJob } from '../../../lib/api';
import { useConversation } from '../../../contexts/ConversationContext';
import { useNotify } from '../../../contexts/NotificationContext';
import { orphanedRuns } from '../../../contexts/conversation/orphanedRuns';
import { DropdownPortal } from '../../ui/DropdownPortal';
import { FocusReturn } from '../../../hooks/useFocusReturn';
import { useIsMobile } from '../../../lib/hooks';
import { RESEARCH_MODE, THINKING_MODE_LABELS } from '../../../lib/thinkingModes';
import type { ChatOptions } from '../ChatOptionsMenu';
import { ThinkingModeMenu } from '../ThinkingModeMenu';
import './RelayMenu.css';

interface RelayMenuProps extends ChatOptions {
  isOpen: boolean;
  onClose: () => void;
  anchorRef: React.RefObject<HTMLButtonElement | null>;
  /** Why the draft can't be rewritten now; undefined when it can. */
  enhanceBlocked?: string;
  onEnhance: () => void;
  isEnhancing: boolean;
  backgroundArmed: boolean;
  onToggleBackground: () => void;
  onJobsChanged?: (jobs: BackgroundChatJob[]) => void;
  /** Open the document picker — attaches files to the conversation's workspace (RAG). */
  onAttachFile?: () => void;
  attachingFile?: boolean;
  /** Open the image picker — attaches images to the next message (vision input). */
  onAttachImage?: () => void;
  uploadingImage?: boolean;
  /** Whether the active model/profile supports vision (gates the image tile). */
  visionEnabled?: boolean;
  /** Open the audio picker — attaches clips to the next message (audio input). */
  onAttachAudio?: () => void;
  /** Start/stop a voice-note recording (undefined when the mic isn't available). */
  onRecordVoice?: () => void;
  uploadingAudio?: boolean;
  recordingVoice?: boolean;
  /** Global audio-input gate (audio.input_enabled) — hides both audio tiles. */
  audioEnabled?: boolean;
  /** Open the Projects hub for this conversation's project. */
  onOpenProject?: () => void;
  /** Name of the conversation's project, if it belongs to one. */
  projectName?: string;
  hasProject?: boolean;
  /** Auto-title the active conversation (LLM). */
  onAutoTitle?: () => void;
  /** Why there is no title to write yet; undefined when there is. */
  titleBlocked?: string;
  titling?: boolean;
  contextChip: { label: string; warn: boolean; title: string } | null;
  /** Open the Conversation State drawer (goals/decisions/threads). */
  onOpenState: () => void;
}

/** One action or setting: an icon, its name, and on the right its value or, when it
    can't be used, why not. */
function RelayRow({
  icon, label, note, on, warn, locked, opens, ...button
}: {
  icon: ReactNode;
  label: string;
  note?: string;
  on?: boolean;
  warn?: boolean;
  /** The setting holds and can no longer change. It is not unavailable, so it isn't dimmed. */
  locked?: boolean;
  /** Leads to a menu or a page of its own. */
  opens?: boolean;
} & ComponentProps<'button'>) {
  return (
    <button
      type="button"
      {...button}
      className={`relay-row${on ? ' on' : ''}${warn ? ' warn' : ''}${locked ? ' locked' : ''}`}
      disabled={button.disabled || locked}
    >
      <span className="relay-row-icon">{icon}</span>
      <span className="relay-row-label">{label}</span>
      {note && <span className="relay-row-note">{note}</span>}
      {locked && <Lock size={12} className="relay-row-mark" aria-hidden />}
      {opens && <ChevronRight size={14} className="relay-row-mark" aria-hidden />}
    </button>
  );
}

function RelayGroup({ title, children }: { title: string; children: ReactNode }) {
  const id = useId();
  return (
    <div className="relay-section" role="group" aria-labelledby={id}>
      <div className="relay-section-title" id={id}>{title}</div>
      {children}
    </div>
  );
}

export function RelayMenu({
  isOpen,
  onClose,
  anchorRef,
  enhanceBlocked,
  onEnhance,
  isEnhancing,
  backgroundArmed,
  onToggleBackground,
  onJobsChanged,
  onAttachFile,
  attachingFile,
  onAttachImage,
  uploadingImage,
  visionEnabled,
  onAttachAudio,
  onRecordVoice,
  uploadingAudio,
  recordingVoice,
  audioEnabled,
  onOpenProject,
  projectName,
  hasProject,
  onAutoTitle,
  titleBlocked,
  titling,
  thinkingMode,
  onThinkingModeChange,
  thinkingModeOptions,
  ownThinking,
  agentRemembers,
  useMemory,
  canToggleMemory,
  onToggleMemory,
  showSoloToggle,
  soloMode,
  onToggleSolo,
  modelLabel,
  modelOverridden,
  onOpenModelPicker,
  contextChip,
  onOpenState,
}: RelayMenuProps) {
  const isMobile = useIsMobile();
  const [jobs, setJobs] = useState<BackgroundChatJob[]>([]);
  const [runs, setRuns] = useState<ActiveChatRun[]>([]);
  const [stopping, setStopping] = useState<string | null>(null);
  const { tabs, resumeRun } = useConversation();
  const { notify, notifyError } = useNotify();

  // Runs still going whose owning tab is closed — the recoverable ones.
  const liveRuns = useMemo(() => orphanedRuns(runs, tabs), [runs, tabs]);

  // Keep the change callback in a ref so the poll effect depends only on
  // `isOpen`. Otherwise an inline `onJobsChanged` from the parent changes
  // identity on every render (e.g. during streaming), tearing down and
  // re-running the effect — which fires an immediate fetch each time and
  // hammers the backend.
  const onJobsChangedRef = useRef(onJobsChanged);
  onJobsChangedRef.current = onJobsChanged;

  // Poll background jobs + detached runs while open — adaptively, on a single
  // timer. A flat interval hammered the backend even when nothing was in
  // flight; instead we poll quickly only while something is running and back
  // off hard once everything has settled.
  useEffect(() => {
    if (!isOpen) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const load = async () => {
      try {
        const [jobsRes, runsRes] = await Promise.all([
          api.listBackgroundChats(),
          api.listChatRuns().catch(() => ({ runs: [] as ActiveChatRun[] })),
        ]);
        if (cancelled) return;
        setJobs(jobsRes.jobs);
        setRuns(runsRes.runs);
        onJobsChangedRef.current?.(jobsRes.jobs);
        const hasActive =
          jobsRes.jobs.some(j => j.status === 'queued' || j.status === 'running') ||
          runsRes.runs.some(r => r.status === 'running');
        // 3s while work is in flight; 30s idle heartbeat to catch new arrivals.
        timer = setTimeout(load, hasActive ? 3000 : 30000);
      } catch {
        // ignore — inbox is best-effort; retry on the idle cadence.
        if (!cancelled) timer = setTimeout(load, 30000);
      }
    };

    load();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [isOpen]);

  const handleResume = async (run: ActiveChatRun) => {
    try {
      await resumeRun(run);
      onClose();
    } catch (err) {
      notifyError(err);
    }
  };

  const handleStop = async (run: ActiveChatRun) => {
    setStopping(run.run_id);
    try {
      const res = await api.cancelChatRun(run.run_id);
      // A live run settles cooperatively (next SSE boundary); an orphaned one
      // is settled server-side immediately. Either way it leaves "running".
      setRuns(prev => prev.map(r =>
        r.run_id === run.run_id
          ? { ...r, status: res.status && res.status !== 'running' ? res.status : 'cancelled' }
          : r));
      notify({ kind: 'success', title: 'Run stopped', message: run.message.slice(0, 80) || run.run_id });
    } catch (err) {
      notifyError(err);
    } finally {
      setStopping(null);
    }
  };

  const dismiss = async (jobId: string) => {
    await api.dismissBackgroundChat(jobId);
    setJobs(prev => prev.filter(j => j.job_id !== jobId));
  };

  // On mobile the menu renders as a bottom sheet (its own portal), so it needs
  // its own Escape-to-close — the desktop path gets this from DropdownPortal.
  useEffect(() => {
    if (!isOpen || !isMobile) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [isOpen, isMobile, onClose]);

  // It is rendered at the end of the page, so the Tab key would not lead into it from its button.
  const panel = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (isOpen) panel.current?.focus({ preventScroll: true });
  }, [isOpen, isMobile]);

  // Runs arrive a moment after the menu has opened, and must not move the rows. The popover
  // stands on the composer and grows upward, so there they go on top; a phone's sheet is as
  // tall as it may be and scrolls, so there they go to the end.
  const runList = (liveRuns.length > 0 || jobs.length > 0) && (
    <div className="relay-runs">
      {liveRuns.length > 0 && (
        <div className="relay-section relay-inbox">
          <div className="relay-section-title">
            <Radio size={12} />
            <span>Live runs</span>
          </div>
          <ul className="relay-inbox-list">
            {liveRuns.map(run => (
              <li key={run.run_id} className="relay-job status-running relay-live-run">
                <div className="relay-job-main">
                  <span className="relay-live-dot" aria-hidden />
                  <span className="relay-job-message" title={run.message}>
                    {run.message.slice(0, 80) || 'Running conversation'}
                    {run.message.length > 80 ? '…' : ''}
                  </span>
                </div>
                <div className="relay-run-actions">
                  <button
                    className="relay-resume-btn"
                    onClick={() => handleResume(run)}
                    title="Reopen this run and continue streaming"
                  >
                    <Play size={12} />
                    <span>Resume</span>
                  </button>
                  <button
                    className="relay-stop-btn"
                    onClick={() => handleStop(run)}
                    disabled={stopping === run.run_id}
                    title="Stop this run"
                  >
                    <Square size={12} />
                    <span>Stop</span>
                  </button>
                </div>
              </li>
            ))}
          </ul>
        </div>
      )}

      {jobs.length > 0 && (
        <div className="relay-section relay-inbox">
          <div className="relay-section-title">
            <Inbox size={12} />
            <span>Background runs</span>
          </div>
          <ul className="relay-inbox-list">
            {jobs.slice(0, 10).map(job => (
              <li key={job.job_id} className={`relay-job status-${job.status}`}>
                <div className="relay-job-main">
                  <span className={`relay-job-status status-${job.status}`}>
                    {job.status}
                  </span>
                  <span className="relay-job-message" title={job.message}>
                    {job.message.slice(0, 80)}
                    {job.message.length > 80 ? '…' : ''}
                  </span>
                </div>
                {job.status === 'done' && job.response && (
                  <div className="relay-job-response">
                    {job.response.slice(0, 220)}
                    {job.response.length > 220 ? '…' : ''}
                  </div>
                )}
                {job.status === 'failed' && job.error && (
                  <div className="relay-job-error">{job.error}</div>
                )}
                <button
                  className="relay-job-dismiss"
                  onClick={() => dismiss(job.job_id)}
                  aria-label="Dismiss"
                >
                  <X size={12} />
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );

  const body = (
    <div
      ref={panel}
      tabIndex={-1}
      className={`relay-menu${isMobile ? ' relay-menu--sheet' : ''}`}
      role="dialog"
      aria-label="Relay: actions for this chat"
    >
      {isMobile && <div className="relay-sheet-handle" aria-hidden />}
      <div className="relay-menu-header">
        <Orbit size={14} />
        <span>Relay</span>
        <button className="relay-close" onClick={onClose} aria-label="Close">
          <X size={14} />
        </button>
      </div>

      {!isMobile && runList}

      {/* The composer's Options panel has these controls. A phone has no room for its
          row, so there, and only there, the menu has them. */}
      {isMobile && (
        <RelayGroup title="Chat controls">
          <ThinkingModeMenu value={thinkingMode} onChange={onThinkingModeChange} options={thinkingModeOptions}>
            <RelayRow
              icon={thinkingMode === RESEARCH_MODE ? <Telescope size={16} /> : <Brain size={16} />}
              label="Thinking"
              note={THINKING_MODE_LABELS[thinkingMode] ?? ownThinking?.label ?? 'Auto'}
              on={!!thinkingMode}
              opens
            />
          </ThinkingModeMenu>
          <RelayRow
            icon={useMemory ? <MemoryStick size={16} /> : <Ghost size={16} />}
            label="Memory"
            note={useMemory ? 'On' : 'Off'}
            role="switch"
            aria-checked={useMemory}
            warn={agentRemembers && !useMemory}
            locked={!canToggleMemory}
            onClick={onToggleMemory}
            title={!agentRemembers ? 'This agent has no memory' : canToggleMemory ? undefined : 'Set for this chat when it started'}
          />
          {showSoloToggle && (
            <RelayRow
              icon={soloMode ? <UserX size={16} /> : <Users size={16} />}
              label="Teammates"
              note={soloMode ? 'Off' : 'On'}
              role="switch"
              aria-checked={!soloMode}
              on={soloMode}
              onClick={onToggleSolo}
              title="Whether this agent may hand work to its teammates"
            />
          )}
          <RelayRow
            icon={<Cpu size={16} />}
            label="Model"
            note={modelLabel || 'Default'}
            on={modelOverridden}
            opens
            onClick={() => { onClose(); onOpenModelPicker(); }}
          />
          {contextChip && (
            <p className={`relay-context${contextChip.warn ? ' warn' : ''}`} title={contextChip.title}>
              <Gauge size={12} aria-hidden /> {contextChip.label}
            </p>
          )}
        </RelayGroup>
      )}

      <RelayGroup title="Attach or record">
        {visionEnabled && (
          <RelayRow
            icon={<ImageIcon size={16} />}
            label="Attach image"
            note={uploadingImage ? 'Uploading…' : undefined}
            disabled={!onAttachImage || uploadingImage}
            onClick={() => { onAttachImage?.(); onClose(); }}
            title="Or paste one into the message"
          />
        )}
        {audioEnabled && (
          <RelayRow
            icon={<Music size={16} />}
            label="Attach audio"
            note={uploadingAudio ? 'Uploading…' : undefined}
            disabled={!onAttachAudio || uploadingAudio}
            onClick={() => { onAttachAudio?.(); onClose(); }}
            title="A model that can't hear audio gets a transcript"
          />
        )}
        {audioEnabled && onRecordVoice && (
          <RelayRow
            icon={<Mic size={16} />}
            label="Record voice note"
            note={recordingVoice ? 'Recording…' : undefined}
            disabled={recordingVoice}
            onClick={() => { onRecordVoice(); onClose(); }}
          />
        )}
        <RelayRow
          icon={<Paperclip size={16} />}
          label={hasProject ? 'Add file to project' : 'Add file'}
          note={attachingFile ? 'Uploading…' : hasProject ? undefined : 'Starts a project'}
          disabled={!onAttachFile || attachingFile}
          onClick={() => { onAttachFile?.(); onClose(); }}
          title="A document that the agent can search"
        />
      </RelayGroup>

      <RelayGroup title="Conversation">
        <RelayRow
          icon={<FolderOpen size={16} />}
          label={hasProject ? 'Project' : 'Browse or attach a project'}
          note={hasProject ? projectName : undefined}
          opens
          disabled={!onOpenProject}
          onClick={() => { onOpenProject?.(); onClose(); }}
        />
        <RelayRow
          icon={<NotebookPen size={16} />}
          label="Goals, decisions and threads"
          opens
          onClick={() => { onClose(); onOpenState(); }}
        />
        <RelayRow
          icon={<Sparkles size={16} />}
          label="Rewrite draft"
          note={isEnhancing ? 'Rewriting…' : enhanceBlocked}
          disabled={!!enhanceBlocked || isEnhancing}
          onClick={onEnhance}
        />
        <RelayRow
          icon={<WandSparkles size={16} />}
          label="Generate chat title"
          note={titling ? 'Writing…' : titleBlocked}
          disabled={!onAutoTitle || !!titleBlocked || titling}
          onClick={() => { onAutoTitle?.(); onClose(); }}
        />
      </RelayGroup>

      <RelayGroup title="Background">
        <RelayRow
          icon={<Box size={16} />}
          label="Run next message in background"
          note={backgroundArmed ? 'On' : 'Off'}
          role="switch"
          aria-checked={backgroundArmed}
          on={backgroundArmed}
          onClick={onToggleBackground}
          title="The result arrives here, also when you close the chat"
        />
      </RelayGroup>

      {isMobile && runList}
    </div>
  );

  // Mobile: a thumb-reachable bottom sheet with a dimming backdrop. Desktop:
  // the anchor-positioned dropdown above the composer.
  if (isMobile) {
    if (!isOpen) return null;
    return createPortal(
      <div className="relay-sheet-backdrop" data-page-menu onClick={onClose}>
        <FocusReturn />
        <div onClick={(e) => e.stopPropagation()}>{body}</div>
      </div>,
      document.body,
    );
  }

  return (
    <DropdownPortal
      isOpen={isOpen}
      onClose={onClose}
      anchorRef={anchorRef}
      preferredSide="top"
      align="start"
      estimatedHeight={560}
    >
      {body}
    </DropdownPortal>
  );
}
