/**
 * ChatPanel — Core chat UI for rendering conversations
 * Consumes active tab from ConversationContext and handles messaging
 */

import { useState, useRef, useEffect, useCallback, useMemo } from 'react';
import {
  Send,
  Bot,
  Square,
  ChevronUp,
  ChevronDown,
  Workflow as WorkflowIcon,
  Crown,
  Box,
  Orbit,
  MemoryStick,
  Ghost,
  Cpu,
  X,
  ArrowRightLeft,
  PanelLeftOpen,
  AlertTriangle,
  Users,
  UserX,
  Telescope,
  Brain,
  Lightbulb,
  Map as MapIcon,
  ImagePlus,
} from 'lucide-react';
import { api } from '../../lib/api';
import { contextChipState, seedContextInfo, seedModelId } from '../../lib/contextChip';
import {
  RESEARCH_MODE,
  THINKING_MODE_LABELS,
  availableThinkingModes,
  thinkingModeOf,
  thinkingModeTabPatch,
} from '../../lib/thinkingModes';
import { ThinkingModeMenu } from './ThinkingModeMenu';
import { MessageImages } from './MessageImages';
import { MessageAudio } from './MessageAudio';
import { AudioRecorder, RecordingError, isRecordingSupported } from '../../lib/audioRecorder';
import { ConversationStateBadge } from './ConversationStateBadge';
import type { ChatAudioRef, ChatImageRef } from '../../lib/api/types';
import { RelayMenu } from './relay/RelayMenu';
import { MessageContent } from './MessageContent';
import { ThinkingBubble } from './ThinkingBubble';
import { MessageBubble } from './MessageBubble';
import { StepGroup } from './StepGroup';
import { ToolRunGroup } from './ToolRunGroup';
import { groupMessagesBySteps } from './groupMessagesBySteps';
import { AgentSelectorDropdown } from './AgentSelectorDropdown';
import { CheckpointsBadge } from './CheckpointsBadge';
import { useConversation } from '../../contexts/ConversationContext';
import { usePlans } from '../../contexts/PlansContext';
import { useNotify } from '../../contexts/NotificationContext';
import { useAgentProfile } from '../../contexts/AgentProfileContext';
import { AgentAvatar } from '../common/AgentAvatar';
import { getActiveMention, applyMention, extractMentionedAgentIds } from '../../lib/mentions';
import { MentionAutocomplete } from './MentionAutocomplete';
import {
  type UserMessage,
  type PlanExecutionMessage,
  type ExhibitMessage,
  type AssistantMessage,
  type ConversationMessage,
  createMessageId,
  stripThinkingTags,
} from '../../lib/messages';
import type { Exhibit } from '../../lib/exhibits';
import {
  RESUME_CONFIRM,
  RESUME_DISMISS,
  resumeExhibitId,
  isResumeExhibitId,
  planIdFromResumeExhibit,
  buildResumeNudge,
  expiryLabel,
  ttlPhrase,
} from '../../lib/planResume';
import { useAlloyWorkflow } from '../../contexts/AlloyWorkflowContext';
import { useModal } from '../../contexts/ModalContext';
import { useIsMobile, useApi } from '../../lib/hooks';
import { generateTitleFor } from '../../lib/conversationTitle';
import { SURFACES } from '../../lib/surfaces';
import { useAmbassador } from '../../contexts/AmbassadorContext';
import { useOpenAmbassador } from '../../hooks/useOpenAmbassador';
import { latestRun } from '../../lib/alloyTrace';
import { useChatStream } from './useChatStream';
import { attachWorkspaceOnce, getMeta, patchMeta, useConversationMeta } from '../../lib/conversationMeta';
import { WorkspaceBadge } from './WorkspaceBadge';
import { WelcomeProjectRow } from './WelcomeProjectRow';
import { fetchGlobalDefaultModel, fetchModelsOnce } from '../common/modelCatalog';
import { ModelPickerModal } from '../common/ModelPickerModal';
import './ChatPanel.css';

// Vision input: accepted image types (mirrors the server's IMAGE_CONTENT_TYPES) and a
// client-side size cap (the server enforces the workspace per-file limit too).
const IMAGE_TYPES = ['image/png', 'image/jpeg', 'image/webp', 'image/gif'];
const MAX_IMAGE_BYTES = 8_000_000;
// Audio input: accepted clip types (mirrors the server's AUDIO_CONTENT_TYPES). webm is
// storable but always rides the server's STT fallback (OpenRouter's native input_audio
// doesn't take it); voice notes record straight to WAV so they qualify natively.
const AUDIO_TYPES = [
  'audio/mpeg', 'audio/mp3', 'audio/wav', 'audio/x-wav', 'audio/ogg',
  'audio/webm', 'audio/mp4', 'audio/x-m4a', 'audio/aac', 'audio/flac',
];
const MAX_AUDIO_BYTES = 25_000_000;

// Thinking Mode — the unified per-conversation selection (patterns + Research).
// Options/labels/gating + the tab-patch + wire derivation live in
// lib/thinkingModes.ts; the menu itself in ThinkingModeMenu.tsx.

// New-conversation starters: tap → the prompt lands in the composer (never
// auto-sends — the user finishes the thought). Abstract, thinking-platform
// flavored; the image one shows off delegation to the seeded image maker.
const WELCOME_STARTERS: { icon: typeof Brain; label: string; prompt: string }[] = [
  { icon: Lightbulb, label: 'Untangle a decision', prompt: "Help me untangle a decision I've been wrestling with: " },
  { icon: MapIcon, label: 'Plan something ambitious', prompt: 'Help me build a plan for something ambitious: ' },
  { icon: Telescope, label: 'Research a topic', prompt: 'Research this and give me a cited brief: ' },
  { icon: ImagePlus, label: 'Create an image', prompt: 'Can you create an image of ' },
];

/** Time-aware greeting for the welcome hero. */
function welcomeGreeting(): string {
  const h = new Date().getHours();
  if (h < 5) return 'Up late';
  if (h < 12) return 'Good morning';
  if (h < 18) return 'Good afternoon';
  return 'Good evening';
}

export function ChatPanel() {
  const {
    activeTab,
    appendMessage,
    updateMessage,
    setStreaming,
    setSessionId,
    setTabContextInfo,
    setActiveTabModel,
    updateTab,
    restoreConversation,
    registerRelay,
    renameTab,
  } = useConversation();
  const { activeProfile, profiles, getAgentName, getProfileById } = useAgentProfile();
  const { getWorkflowById } = useAlloyWorkflow();
  const { openModal } = useModal();
  const isMobile = useIsMobile();
  const { briefingForMessage, ask: askAmbassador } = useAmbassador();
  const openAmbassador = useOpenAmbassador();
  const { upsertPlan, patchPlan } = usePlans();
  const { notifyError, notifySuccess } = useNotify();
  useConversationMeta();  // re-render when the conversation↔workspace tag changes
  const attachedWorkspaceId = activeTab
    ? getMeta(activeTab.sessionId ?? activeTab.id).workspaceId
    : undefined;
  // Resolve the project name for the Relay menu — only fetched when the
  // conversation actually belongs to a project (guarded by `enabled`).
  const { data: projectData } = useApi(
    () => api.getWorkspace(attachedWorkspaceId as string),
    [attachedWorkspaceId],
    { enabled: !!attachedWorkspaceId },
  );
  // Gate on the live attachment: useApi keeps its last value when disabled, so
  // without this the name would linger for a beat after detaching.
  const projectName = attachedWorkspaceId ? projectData?.workspace.name : undefined;

  // Stored media (a generated/uploaded image) falls back to the personal Home
  // workspace when the conversation has none — durably attach it, notifying once.
  const attachStoredMediaWorkspace = useCallback((workspaceId: string) => {
    const convKey = activeTab ? (activeTab.sessionId ?? activeTab.id) : null;
    if (attachWorkspaceOnce(convKey, workspaceId)) {
      notifySuccess('Saved to your Home space and attached to this conversation.', 'Saved to Home');
    }
  }, [activeTab, notifySuccess]);

  // When a workflow is selected, the supervisor profile takes over.
  // Otherwise, the tab's per-tab profile (or the global active profile) is used.
  // Most recent Alloy run in this tab — drives the "Run trace" affordance.
  const traceRun = useMemo(
    () => latestRun(activeTab?.messages ?? []),
    [activeTab?.messages],
  );
  const openRunTrace = useCallback(() => {
    if (!traceRun) return;
    openModal({
      id: 'alloy-run-trace',
      type: 'modal',
      component: 'alloyRunTrace',
      size: 'full',
      props: { runId: traceRun.id },
    });
  }, [traceRun, openModal]);

  // CC the Ambassador on a turn — like forwarding it as an email *into* the Inquiry.
  // The turn becomes a message in the ambassador's own thread (it never enters the
  // chat) and it briefs that turn there. The ambassador runs in *parallel*; this is
  // the per-turn path (the panel itself is conversation-level). Docks beside the chat
  // on a wide screen (both panels live); falls back to a sheet when too narrow.
  const handleAmbassador = useCallback(
    (message: AssistantMessage) => {
      const sessionId = activeTab?.sessionId;
      const turn = message.content.trim();
      if (sessionId && turn) {
        askAmbassador(sessionId, `Here's a turn from this conversation — brief me on it:\n\n"${turn}"`);
      }
      openAmbassador();
    },
    [activeTab?.sessionId, askAmbassador, openAmbassador],
  );

  const ambassadorStatusFor = useCallback(
    (messageId: string): 'idle' | 'streaming' | 'done' | 'error' => {
      const b = briefingForMessage(activeTab?.sessionId, messageId);
      if (!b) return 'idle';
      if (b.status === 'streaming') return 'streaming';
      if (b.status === 'done') return 'done';
      if (b.status === 'error' || b.status === 'empty_provider') return 'error';
      return 'idle';
    },
    [briefingForMessage, activeTab?.sessionId],
  );

  const activeWorkflow = activeTab?.workflowId
    ? getWorkflowById(activeTab.workflowId)
    : null;
  const supervisorProfile = activeWorkflow
    ? profiles.find(p => p.agentId === activeWorkflow.supervisorAgentId) ?? null
    : null;
  const tabProfile = supervisorProfile
    ? supervisorProfile
    : activeTab?.profileId
      ? getProfileById(activeTab.profileId)
      : activeProfile;

  // Resolve the avatar for a specific message from *its own* producing agent (the
  // turn carries `agentName` from multi-agent attribution), not the tab's agent — so
  // a 2–3 agent conversation shows each agent's own face instead of one avatar for
  // every bubble. Falls back to the tab agent when a turn has no attribution.
  const avatarForMessage = useCallback(
    (m: ConversationMessage): string | undefined => {
      const name = 'agentName' in m ? (m as { agentName?: string }).agentName : undefined;
      const byAgent = name ? profiles.find((p) => p.name === name) : undefined;
      return (byAgent ?? tabProfile)?.avatar;
    },
    [profiles, tabProfile],
  );

  const [input, setInput] = useState('');
  // @-mention autocomplete state (16.5 client). span = the @token being typed.
  const [mention, setMention] = useState<{
    open: boolean;
    query: string;
    span: { start: number; end: number } | null;
    highlight: number;
  }>({ open: false, query: '', span: null, highlight: 0 });
  const [isEnhancing, setIsEnhancing] = useState(false);
  const [titling, setTitling] = useState(false);
  // Inline rename of the chat-header title (tap the title to edit).
  const [renamingTitle, setRenamingTitle] = useState(false);
  const [titleDraft, setTitleDraft] = useState('');
  const [showAgentSelector, setShowAgentSelector] = useState(false);
  const [showModelPicker, setShowModelPicker] = useState(false);
  // `isPinned` tracks whether the user is scrolled to (or near) the bottom
  // of the message list. We auto-scroll only when pinned — so streaming
  // doesn't yank the viewport away from a user reading older messages.
  const [isPinned, setIsPinned] = useState(true);
  const contextInfo = activeTab?.contextInfo ?? null;
  const contextChip = contextChipState(contextInfo);
  const [showRelay, setShowRelay] = useState(false);
  const [hasUnreadBgJobs, setHasUnreadBgJobs] = useState(false);
  // Bumped each time the agent saves a checkpoint mid-stream; the badge
  // watches this to refetch + flash.
  const [checkpointSignal, setCheckpointSignal] = useState(0);
  // Bumped each time the agent writes conversation state mid-stream; the composer
  // state badge watches this to refetch + flash.
  const [stateSignal, setStateSignal] = useState(0);
  // When armed (via Relay), the next send routes to the background queue.
  const [bgArmed, setBgArmed] = useState(false);
  // Vision input: images attached to the next message (uploaded to Home as refs),
  // plus the count of uploads still in flight (so Send waits for them).
  const [pendingImages, setPendingImages] = useState<ChatImageRef[]>([]);
  const [uploadingImages, setUploadingImages] = useState(0);
  const imageInputRef = useRef<HTMLInputElement>(null);
  // Audio input: clips attached to the next message (same Home-ref pattern), plus
  // the in-flight upload count and the voice-note recorder (records WAV directly).
  const [pendingAudio, setPendingAudio] = useState<ChatAudioRef[]>([]);
  const [uploadingAudio, setUploadingAudio] = useState(0);
  const audioInputRef = useRef<HTMLInputElement>(null);
  const [recording, setRecording] = useState(false);
  const recorderRef = useRef<AudioRecorder | null>(null);
  // Document attachment (Relay → Attach file): uploads into the conversation's
  // workspace (Document RAG), creating + attaching one if none exists.
  const [attachingFile, setAttachingFile] = useState(false);
  const docInputRef = useRef<HTMLInputElement>(null);
  // Inline composer chips: effective model + whether the memory toggle is
  // still changeable (locks once the conversation has started).
  const effectiveModel = activeTab?.modelOverride || tabProfile?.defaultModel || '';
  const modelLabel = effectiveModel
    ? effectiveModel.split(/[:/]/).pop() || effectiveModel
    : 'Default model';
  const canToggleMemory =
    !!activeTab && activeTab.messages.length === 0 && !activeTab.sessionId;
  const useMemory = !(activeTab?.noMemorization ?? false);
  const setNoMemorization = useCallback(
    (next: boolean) => {
      if (activeTab) updateTab(activeTab.id, { noMemorization: next });
    },
    [activeTab, updateTab],
  );
  // Solo/Team chip: per-conversation ad-hoc delegation toggle. Unlike memory it
  // never locks — delegation is per-turn with no consistency invariant.
  const soloMode = activeTab?.noDelegation ?? false;
  const setNoDelegation = useCallback(
    (next: boolean) => {
      if (activeTab) updateTab(activeTab.id, { noDelegation: next });
    },
    [activeTab, updateTab],
  );
  // Thinking Mode: ONE per-conversation selection covering the thinking
  // patterns AND Research Mode (mutually exclusive server-side — research
  // turns never stack a pattern). '' = Auto. Per-turn; never locks. The mode
  // derives the unchanged wire fields (`research_mode` / `thinking_pattern`).
  const thinkingMode = thinkingModeOf(activeTab);
  const setThinkingMode = useCallback(
    (mode: string) => {
      if (activeTab) updateTab(activeTab.id, thinkingModeTabPatch(mode));
    },
    [activeTab, updateTab],
  );
  const researchMode = thinkingMode === RESEARCH_MODE;
  const thinkingPattern = !researchMode && thinkingMode ? thinkingMode : null;
  const agentName = supervisorProfile?.name ?? getAgentName();

  // Vision pre-warning: when images are attached, check whether the effective model
  // can see them (shared model-catalog cache; server-side gating is authoritative
  // regardless). An unknown model → no warning (don't second-guess).
  const hasPendingImages = pendingImages.length > 0;
  const hasPendingAudio = pendingAudio.length > 0;
  // Vision input opt-out (Settings → Images). Defaults to shown; hides the attach
  // button only when explicitly disabled. Read once per mount.
  const [visionEnabled, setVisionEnabled] = useState(true);
  // Audio input opt-out (audio.input_enabled) — same pattern.
  const [audioEnabled, setAudioEnabled] = useState(true);
  // Global ad-hoc delegation gate — decides whether the Solo/Team chip shows at
  // all (read from the same one-shot config fetch as the vision flag).
  const [adhocDelegationEnabled, setAdhocDelegationEnabled] = useState(true);
  // Global Research Mode gate — decides whether the Research mode option shows.
  const [researchEnabled, setResearchEnabled] = useState(true);
  // Per-pattern gates from Settings → Intelligence → Thinking (reasoning.*):
  // disabled patterns drop out of the Mode menu (they'd silently no-op).
  const [patternGates, setPatternGates] = useState({
    patternsEnabled: true, cot: true, stepBack: true, reflection: true, selfConsistency: true,
  });
  useEffect(() => {
    let alive = true;
    api.getConfig()
      .then(cfg => {
        if (!alive) return;
        setVisionEnabled((cfg.vision as { enabled?: boolean })?.enabled ?? true);
        setAudioEnabled((cfg.audio as { input_enabled?: boolean })?.input_enabled ?? true);
        setAdhocDelegationEnabled(
          (cfg.alloy as { allow_adhoc_delegation?: boolean })?.allow_adhoc_delegation ?? true,
        );
        setResearchEnabled((cfg.research as { enabled?: boolean })?.enabled ?? true);
        const reasoning = (cfg.reasoning ?? {}) as Record<string, unknown>;
        setPatternGates({
          patternsEnabled: (reasoning.chat_patterns_enabled as boolean | undefined) ?? true,
          cot: (reasoning.cot_enabled as boolean | undefined) ?? true,
          stepBack: (reasoning.step_back_enabled as boolean | undefined) ?? true,
          reflection: (reasoning.reflection_enabled as boolean | undefined) ?? true,
          selfConsistency: (reasoning.self_consistency_enabled as boolean | undefined) ?? true,
        });
      })
      .catch(() => {});
    return () => { alive = false; };
  }, []);
  // The Mode menu's offered options given the gates. Research is additionally
  // suppressed inside a workflow (team runs are their own mode).
  const thinkingModeOptions = useMemo(
    () => availableThinkingModes({
      ...patternGates,
      research: researchEnabled && !activeTab?.workflowId,
    }),
    [patternGates, researchEnabled, activeTab?.workflowId],
  );
  // Solo/Team visibility: only when delegation is actually possible this turn —
  // outside a workflow (a team run IS delegation), global gate on, and at least
  // one other agent on the roster. Shared by the composer chip and the Relay tile.
  const showSoloToggle =
    !activeTab?.workflowId && adhocDelegationEnabled &&
    profiles.some(p =>
      p.kind === 'agent' && p.availableForDelegation && p.agentId !== tabProfile?.agentId,
    );
  const [modelSupportsVision, setModelSupportsVision] = useState<boolean | null>(null);
  const [modelHearsAudio, setModelHearsAudio] = useState<boolean | null>(null);
  useEffect(() => {
    if ((!hasPendingImages && !hasPendingAudio) || !effectiveModel) {
      setModelSupportsVision(null);
      setModelHearsAudio(null);
      return;
    }
    let alive = true;
    fetchModelsOnce().then(models => {
      if (!alive) return;
      const m = models.find(x => x.id === effectiveModel);
      setModelSupportsVision(m ? !!m.supports_vision : null);
      setModelHearsAudio(m ? (m.input_modalities ?? []).includes('audio') : null);
    });
    return () => { alive = false; };
  }, [hasPendingImages, hasPendingAudio, effectiveModel]);
  const visionUnsupported = hasPendingImages && modelSupportsVision === false;
  // Audio "unsupported" is soft — the server transcribes instead of dropping.
  const audioViaTranscript = hasPendingAudio && modelHearsAudio === false;

  const resolveAgentName = useCallback(
    (agentId: string) => profiles.find(p => p.agentId === agentId)?.name,
    [profiles],
  );

  // Re-attach bookkeeping — declared before the hook opts below close over
  // them. `attachedRunRef` = the run this tab already attached to (guards the
  // effect); `pendingAttachTruncateRef` = a run whose replay, once it actually
  // starts delivering, may truncate the transcript back to the user turn.
  const attachedRunRef = useRef<string | null>(null);
  const pendingAttachTruncateRef = useRef<string | null>(null);
  const activeRunId = activeTab?.activeRun?.runId;

  const stream = useChatStream({
    appendMessage,
    updateMessage,
    agentName,
    resolveAgentName,
    onSessionId: setSessionId,
    onContextInfo: (info) => {
      if (activeTab) setTabContextInfo(activeTab.id, info);
    },
    tabId: activeTab?.id,
    tabTitle: activeTab?.title,
    plans: { upsertPlan, patchPlan },
    onRunChanged: (runId) => {
      // Deferred re-attach truncation: the transcript is only cut back to the
      // triggering user turn once the replay has actually begun delivering
      // (run_started is the first buffered event — this callback fires before
      // any replayed message events append). Truncating before attach left the
      // pane BLANK whenever the buffer was gone or the connection hiccuped.
      if (runId && activeTab && pendingAttachTruncateRef.current === runId) {
        pendingAttachTruncateRef.current = null;
        const msgs = activeTab.messages;
        let lastUser = -1;
        for (let i = msgs.length - 1; i >= 0; i--) {
          if (msgs[i].type === 'user') { lastUser = i; break; }
        }
        if (lastUser >= 0 && lastUser < msgs.length - 1) {
          updateTab(activeTab.id, { messages: msgs.slice(0, lastUser + 1) });
        }
      }
      if (activeTab) updateTab(activeTab.id, { activeRun: runId ? { runId } : undefined });
    },
    onRunMissing: () => {
      // The run's event buffer expired but its turns are persisted — pull the
      // finished conversation from server history. The transcript was NOT
      // truncated (see onRunChanged), so whatever was rendered stays visible
      // while (and even if) the restore fetch runs.
      pendingAttachTruncateRef.current = null;
      attachedRunRef.current = null;
      if (activeTab?.sessionId) restoreConversation(activeTab.sessionId).catch(() => {});
    },
    onCheckpointSaved: () => setCheckpointSignal(n => n + 1),
    onConversationStateSaved: () => setStateSignal(n => n + 1),
    onWorkspaceAttached: attachStoredMediaWorkspace,
    // An error toast's fix ("Open Model Roles") opens Settings on the control.
    onOpenSettings: (section, setting) => openModal({
      ...SURFACES.settings,
      props: setting ? { initialSection: section, focusSetting: setting } : { initialSection: section },
    }),
  });

  const isTyping = stream.state.phase === 'streaming';
  const streamingContent = stream.state.liveContent;
  const activeDelegationCount = stream.state.activeDelegations.size;

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const messagesContainerRef = useRef<HTMLDivElement>(null);
  const profileButtonRef = useRef<HTMLButtonElement>(null);
  const relayButtonRef = useRef<HTMLButtonElement>(null);
  // Mobile: the chip row is hidden — the agent selector anchors to a compact
  // avatar chip inside the input row instead (identity stays one tap away).
  const mobileAgentBtnRef = useRef<HTMLButtonElement>(null);

  // Scrolls we initiate (tail-follow, jump-to-bottom). The scroll listener
  // must ignore these — pin state may only change from USER scrolling, or the
  // follower re-pins itself off its own wake and traps the viewport at the
  // bottom (the "can't escape the tail" bug under rapid streaming). Cleared on
  // the next frame so a swallowed event can never mute a later user gesture.
  const isProgrammaticScrollRef = useRef(false);

  const scrollToBottom = useCallback((behavior: ScrollBehavior = 'auto') => {
    isProgrammaticScrollRef.current = true;
    messagesEndRef.current?.scrollIntoView({ behavior });
    requestAnimationFrame(() => { isProgrammaticScrollRef.current = false; });
    setIsPinned(true);
  }, []);

  // Track pin state from USER scrolls only. We treat "within 24px of the
  // bottom" as pinned — small enough to feel right, big enough to survive
  // rounding from content height changes during streaming. Programmatic
  // follows are flagged above and skipped here, so scrolling up disengages
  // the tail cleanly and scrolling back down re-engages it.
  useEffect(() => {
    const el = messagesContainerRef.current;
    if (!el) return;
    const onScroll = () => {
      if (isProgrammaticScrollRef.current) return;
      const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
      setIsPinned(distance < 24);
    };
    el.addEventListener('scroll', onScroll, { passive: true });
    return () => el.removeEventListener('scroll', onScroll);
  }, []);

  // Auto-scroll only while pinned. Streaming chunks update both messages
  // and liveContent, both of which we want to follow when the user is at
  // the bottom; when they've scrolled up we leave the viewport alone.
  // Follow is INSTANT (behavior 'auto'), never smooth: a smooth follow is an
  // animation perpetually mid-flight under rapid output, so the viewport lags
  // the growing content past the pin threshold and the tail "escapes" — and
  // its stream of animated scroll events is what fought user gestures.
  useEffect(() => {
    if (isPinned) {
      isProgrammaticScrollRef.current = true;
      messagesEndRef.current?.scrollIntoView({ behavior: 'auto' });
      requestAnimationFrame(() => { isProgrammaticScrollRef.current = false; });
    }
  }, [activeTab?.messages, streamingContent, isPinned]);

  // Detach (not cancel) the stream when switching tabs / unmounting. The run
  // keeps executing server-side and is re-attached below when the tab is shown
  // again — closing/switching a tab must never kill an in-flight conversation.
  useEffect(() => {
    return () => {
      stream.detach();
      // A revisit must RE-attach: this ref only exists to stop a double-attach
      // while the current mount is attached/streaming. Left set, a switch-away
      // + return mid-run hit the ref guard and never re-attached — the pane
      // stayed blank until the run finished and history restored.
      attachedRunRef.current = null;
      pendingAttachTruncateRef.current = null;
    };
  }, [activeTab?.id, stream.detach]);

  // Resume an in-flight detached run when this tab is shown. The transcript
  // is truncated back to the triggering user turn only when the replay
  // actually begins (see onRunChanged above) — so a failed/expired attach
  // never blanks the pane it was supposed to restore.
  useEffect(() => {
    if (!activeTab || !activeRunId) return;
    if (isTyping) return;                         // already streaming (e.g. just sent)
    if (attachedRunRef.current === activeRunId) return;
    attachedRunRef.current = activeRunId;
    pendingAttachTruncateRef.current = activeRunId;
    stream.attach(activeRunId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeTab?.id, activeRunId]);

  // Mirror streaming phase into ConversationContext for cross-component awareness
  useEffect(() => {
    setStreaming(stream.state.phase === 'streaming');
  }, [stream.state.phase, setStreaming]);

  // Seed/backfill the context-window indicator so the chip shows at ALL times
  // (including a brand-new conversation at 0%). `contextInfo` is set live by the
  // `done` event; this effect covers the gaps — a fresh tab with no turns yet,
  // conversations saved before context tokens were persisted, and tabs
  // rehydrated from localStorage (the runtime contextInfo is stripped on save).
  // The model is the latest turn's, else the composer's effective model, else
  // the Global Default Model ("Default model" names none of its own). The window
  // resolves like the server's — a Model Limits override WINS over the catalog
  // (an :latest route reports no window at all; hiding the chip on a reopened
  // chat hid exactly the "resuming this is expensive" signal) — and an unknown
  // one seeds nothing. Never clobbers a live `done`-set value.
  useEffect(() => {
    if (!activeTab || activeTab.contextInfo) return;
    const msgs = activeTab.messages;
    const tabId = activeTab.id;
    // Fetch the Global Default only when nothing closer names a model.
    const named = seedModelId(msgs, effectiveModel);

    let cancelled = false;
    Promise.all([
      fetchModelsOnce(),
      api.getContextLimits().catch(() => null),
      named ? null : fetchGlobalDefaultModel(),
    ]).then(([models, limits, globalDefault]) => {
      if (cancelled) return;
      const info = seedContextInfo({
        messages: msgs,
        modelId: seedModelId(msgs, effectiveModel, globalDefault),
        models,
        limits,
      });
      if (info) setTabContextInfo(tabId, info);
    });
    return () => {
      cancelled = true;
    };
  }, [activeTab, effectiveModel, setTabContextInfo]);

  // Profiles matching the active @query (by name or agent_id), like the selector.
  const mentionItems = useMemo(() => {
    if (!mention.open) return [];
    const q = mention.query.toLowerCase();
    return profiles.filter(
      p =>
        p.kind !== 'ambassador' &&  // ambassadors aren't routable chat agents
        (p.name.toLowerCase().includes(q) ||
          p.agentId.toLowerCase().includes(q) ||
          (p.tags ?? []).some(t => t.toLowerCase().includes(q))),
    );
  }, [mention.open, mention.query, profiles]);

  // Recompute the active @-mention from the caret; opens/filters or closes the popover.
  const refreshMention = (text: string, caret: number) => {
    const active = getActiveMention(text, caret);
    setMention(m =>
      active
        ? { open: true, query: active.query, span: { start: active.start, end: active.end }, highlight: 0 }
        : (m.open ? { open: false, query: '', span: null, highlight: 0 } : m),
    );
  };

  const closeMention = () =>
    setMention({ open: false, query: '', span: null, highlight: 0 });

  // Insert the picked agent's display name (friendly, shown verbatim in the
  // textarea). The backend (16.5) resolves a single-token @name to its agent.
  // Fall back to the agent_id slug only when the name isn't a single routable
  // token (e.g. contains a space) so routing always works.
  const pickMention = (profile: { name: string; agentId: string }) => {
    if (!mention.span) return;
    const token = /^[\w-]+$/.test(profile.name) ? profile.name : profile.agentId;
    const { text, caret } = applyMention(input, mention.span, token);
    setInput(text);
    closeMention();
    requestAnimationFrame(() => {
      const el = textareaRef.current;
      if (el) { el.focus(); el.setSelectionRange(caret, caret); }
    });
  };

  // Upload picked images for vision input. Each goes to the Home workspace and
  // becomes a ref the next message carries. Click-to-browse only — Tauri's webview
  // doesn't deliver HTML5 file drops. Oversized / wrong-type files are rejected
  // (the server enforces the same, but we warn early).
  const handlePickImages = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    for (const file of Array.from(files)) {
      if (!IMAGE_TYPES.includes(file.type)) {
        notifyError(`${file.name}: only PNG, JPEG, WebP, or GIF images are supported.`);
        continue;
      }
      if (file.size > MAX_IMAGE_BYTES) {
        notifyError(`${file.name} is too large (max ${Math.round(MAX_IMAGE_BYTES / 1_000_000)} MB).`);
        continue;
      }
      setUploadingImages(n => n + 1);
      try {
        const ref = await api.uploadChatImage(file);
        setPendingImages(prev => [...prev, { workspace_id: ref.workspace_id, doc_id: ref.doc_id, media_type: ref.media_type }]);
        attachStoredMediaWorkspace(ref.workspace_id);
      } catch (err) {
        notifyError(err, `Failed to upload ${file.name}`);
      } finally {
        setUploadingImages(n => n - 1);
      }
    }
  };

  // Upload picked audio clips for audio input (same Home-ref flow as images).
  const handlePickAudio = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    for (const file of Array.from(files)) {
      const type = (file.type || '').split(';')[0];
      if (!AUDIO_TYPES.includes(type)) {
        notifyError(`${file.name}: only MP3, WAV, OGG, M4A, AAC, FLAC, or WebM audio is supported.`);
        continue;
      }
      if (file.size > MAX_AUDIO_BYTES) {
        notifyError(`${file.name} is too large (max ${Math.round(MAX_AUDIO_BYTES / 1_000_000)} MB).`);
        continue;
      }
      setUploadingAudio(n => n + 1);
      try {
        const ref = await api.uploadChatMedia(file);
        setPendingAudio(prev => [...prev, { workspace_id: ref.workspace_id, doc_id: ref.doc_id, media_type: ref.media_type }]);
        attachStoredMediaWorkspace(ref.workspace_id);
      } catch (err) {
        notifyError(err, `Failed to upload ${file.name}`);
      } finally {
        setUploadingAudio(n => n - 1);
      }
    }
  };

  // Voice note: record straight to WAV (lib/audioRecorder — no MediaRecorder, works
  // in every webview), then upload like any picked clip. Stop uploads; cancel discards.
  const handleRecordToggle = async () => {
    if (recording) {
      const recorder = recorderRef.current;
      recorderRef.current = null;
      setRecording(false);
      const result = await recorder?.stop().catch(() => null);
      if (!result) return;
      if (result.blob.size > MAX_AUDIO_BYTES) {
        notifyError('That voice note is too long to attach.');
        return;
      }
      setUploadingAudio(n => n + 1);
      try {
        const ref = await api.uploadChatMedia(result.blob, `voice-note.${result.format}`);
        setPendingAudio(prev => [...prev, { workspace_id: ref.workspace_id, doc_id: ref.doc_id, media_type: ref.media_type }]);
        attachStoredMediaWorkspace(ref.workspace_id);
      } catch (err) {
        notifyError(err, 'Failed to upload the voice note');
      } finally {
        setUploadingAudio(n => n - 1);
      }
      return;
    }
    try {
      const recorder = new AudioRecorder();
      await recorder.start();
      recorderRef.current = recorder;
      setRecording(true);
    } catch (err) {
      notifyError(err instanceof RecordingError ? err.message : 'Could not start recording.');
    }
  };

  const handleRecordCancel = () => {
    recorderRef.current?.cancel();
    recorderRef.current = null;
    setRecording(false);
  };

  // Never leave the mic open on unmount/tab switch.
  useEffect(() => () => { recorderRef.current?.cancel(); }, []);

  // Attach a document to this conversation's project (Document RAG). If the
  // conversation isn't in a project, create one and add it, so one click "just works".
  const handlePickDocs = async (files: FileList | null) => {
    if (!files || files.length === 0 || !activeTab) return;
    const convKey = activeTab.sessionId ?? activeTab.id;
    setAttachingFile(true);
    try {
      let workspaceId = getMeta(convKey).workspaceId;
      if (!workspaceId) {
        const name = (activeTab.title?.trim() || 'Conversation files').slice(0, 40);
        const { workspace } = await api.createWorkspace(name);
        workspaceId = workspace.id;
        patchMeta(convKey, { workspaceId });
        // Durable membership when a session already exists; pre-session tabs
        // persist it on their first message (the stream records the link).
        if (activeTab.sessionId) {
          api.linkConversation(workspaceId, activeTab.sessionId).catch(() => undefined);
        }
        notifySuccess(`Created project “${name}” and added this conversation to it.`, 'Project');
      }
      let ok = 0;
      for (const file of Array.from(files)) {
        try {
          await api.uploadDocument(workspaceId, file);
          ok += 1;
        } catch (err) {
          notifyError(err, `Failed to attach ${file.name}`);
        }
      }
      if (ok) {
        notifySuccess(
          `Attached ${ok} file${ok > 1 ? 's' : ''} — the agent can search ${ok > 1 ? 'them' : 'it'} once ingested.`,
          'Files attached',
        );
      }
    } catch (err) {
      notifyError(err, 'Could not attach file');
    } finally {
      setAttachingFile(false);
    }
  };

  const handleSend = async () => {
    if ((!input.trim() && pendingImages.length === 0 && pendingAudio.length === 0) || !activeTab) return;

    const imgs = pendingImages;
    const clips = pendingAudio;
    const userMessage: UserMessage = {
      id: createMessageId(),
      type: 'user',
      content: input,
      timestamp: new Date().toISOString(),
      targetAgentIds: extractMentionedAgentIds(input, profiles),
      ...(imgs.length ? { images: imgs } : {}),
      ...(clips.length ? { audio: clips } : {}),
    };

    appendMessage(userMessage);
    const messageText = input;
    setInput('');
    setPendingImages([]);
    setPendingAudio([]);
    closeMention();

    stream.send({
      message: messageText,
      session_id: activeTab.sessionId || undefined,
      agent_profile_id: tabProfile?.id,
      model: activeTab.modelOverride || undefined,
      use_memory: useMemory,
      disable_delegation: soloMode || undefined,
      research_mode: researchMode || undefined,
      thinking_pattern: thinkingPattern || undefined,
      workflow_id: activeTab.workflowId || undefined,
      workspace_id: getMeta(activeTab.sessionId ?? activeTab.id).workspaceId || undefined,
      ...(imgs.length ? { images: imgs } : {}),
      ...(clips.length ? { audio: clips } : {}),
    });
  };

  // Submit a choice-element selection as the next user turn. Stable across
  // composer keystrokes (no `input` in deps) so the memoized transcript — and
  // mermaid renders — don't churn while the user types. Mirrors handleSend's
  // full request shape (incl. workflow_id) and guards against an in-flight run.
  const submitChoice = useCallback(
    (value: string, messageId: string) => {
      if (!activeTab || isTyping) return;

      // Resume-plan exhibit: "Dismiss" just resolves the card; "Resume plan"
      // re-checks Redis, then nudges the model with the done/remaining steps
      // (no PlanExecutor re-run — the agent continues the work itself).
      const src = activeTab.messages.find(m => m.id === messageId);
      if (src?.type === 'exhibit' && isResumeExhibitId(src.exhibit.id)) {
        updateMessage(messageId, { answeredValue: value });
        if (value === RESUME_DISMISS || !activeTab.sessionId) return;
        const planId = planIdFromResumeExhibit(src.exhibit.id);
        const sessionId = activeTab.sessionId;
        api.getPlanStatus(planId, sessionId)
          .then(res => {
            if (!res.found || !res.resumable) {
              notifyError('That plan can no longer be resumed (it expired or finished).');
              return;
            }
            const nudge = buildResumeNudge(res);
            appendMessage({
              id: createMessageId(), type: 'user', content: nudge,
              timestamp: new Date().toISOString(),
            });
            stream.send({
              message: nudge,
              session_id: sessionId,
              agent_profile_id: tabProfile?.id,
              model: activeTab.modelOverride || undefined,
              use_memory: useMemory,
              disable_delegation: soloMode || undefined,
              research_mode: researchMode || undefined,
              thinking_pattern: thinkingPattern || undefined,
              workflow_id: activeTab.workflowId || undefined,
              workspace_id: getMeta(activeTab.sessionId ?? activeTab.id).workspaceId || undefined,
            });
          })
          .catch(() => notifyError('Could not check the plan status.'));
        return;
      }

      const userMessage: UserMessage = {
        id: createMessageId(),
        type: 'user',
        content: value,
        timestamp: new Date().toISOString(),
      };
      appendMessage(userMessage);
      updateMessage(messageId, { answeredValue: value });
      stream.send({
        message: value,
        session_id: activeTab.sessionId || undefined,
        agent_profile_id: tabProfile?.id,
        model: activeTab.modelOverride || undefined,
        use_memory: useMemory,
        disable_delegation: soloMode || undefined,
        research_mode: researchMode || undefined,
        thinking_pattern: thinkingPattern || undefined,
        workflow_id: activeTab.workflowId || undefined,
        workspace_id: getMeta(activeTab.sessionId ?? activeTab.id).workspaceId || undefined,
      });
    },
    [activeTab, isTyping, tabProfile?.id, useMemory, soloMode, appendMessage, updateMessage, stream.send, notifyError],
  );

  // Outbound relay from another surface (the Ambassador panel): fold the message
  // into the running turn if one is streaming, else start a fresh user turn.
  // Mirrors handleSend/handleSteer; the relayed text is a real *user* message.
  const relayMessage = useCallback(
    (text: string) => {
      const t = text.trim();
      if (!t || !activeTab) return;
      if (isTyping) {
        stream.steer(t);
        return;
      }
      appendMessage({
        id: createMessageId(),
        type: 'user',
        content: t,
        timestamp: new Date().toISOString(),
        targetAgentIds: extractMentionedAgentIds(t, profiles),
      });
      stream.send({
        message: t,
        session_id: activeTab.sessionId || undefined,
        agent_profile_id: tabProfile?.id,
        model: activeTab.modelOverride || undefined,
        use_memory: useMemory,
        disable_delegation: soloMode || undefined,
        research_mode: researchMode || undefined,
        thinking_pattern: thinkingPattern || undefined,
        workflow_id: activeTab.workflowId || undefined,
        workspace_id: getMeta(activeTab.sessionId ?? activeTab.id).workspaceId || undefined,
      });
    },
    [activeTab, isTyping, stream.steer, stream.send, appendMessage, profiles, tabProfile?.id, useMemory, soloMode],
  );

  // Register this tab's relay handler so the Ambassador panel can reach it.
  useEffect(() => {
    if (!activeTab) return;
    return registerRelay(activeTab.id, relayMessage);
  }, [activeTab?.id, relayMessage, registerRelay]);

  const handleSendBackground = async () => {
    if (!input.trim() || !activeTab) return;
    const messageText = input;
    setInput('');
    try {
      await api.enqueueBackgroundChat({
        message: messageText,
        session_id: activeTab.sessionId || undefined,
        agent_profile_id: tabProfile?.id,
        model: activeTab.modelOverride || undefined,
        use_memory: useMemory,
        workflow_id: activeTab.workflowId || undefined,
      });
      setHasUnreadBgJobs(true);
    } catch (err) {
      console.error('Failed to enqueue background chat:', err);
      notifyError(err, 'Failed to queue background message');
    }
  };

  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Copilot-style expanded composer: a tall, newline-first drafting box —
  // Enter inserts a line, Ctrl/Cmd+Enter (or the Send button) submits. One
  // sticky global preference (not per-tab); the slim handle above the input
  // toggles it on both desktop and mobile (where the default box is tiny).
  const [composerExpanded, setComposerExpanded] = useState(() => {
    try { return localStorage.getItem('agentx:composerExpanded') === '1'; } catch { return false; }
  });
  const toggleComposerExpanded = useCallback(() => {
    setComposerExpanded(v => {
      const next = !v;
      try { localStorage.setItem('agentx:composerExpanded', next ? '1' : '0'); } catch { /* private mode */ }
      return next;
    });
    // Keep the caret where the user is working.
    requestAnimationFrame(() => textareaRef.current?.focus());
  }, []);

  const autoResize = useCallback(() => {
    const el = textareaRef.current;
    if (!el) return;
    // Expanded: CSS owns the tall fixed box — clear any inline height so the
    // textarea fills it and scrolls internally.
    if (composerExpanded) {
      el.style.height = '';
      return;
    }
    // Cap the grow height; on phones use a viewport-relative ceiling so a long
    // draft can expand but never swallow the screen (CSS max-height mirrors this).
    // Measure via 'auto' (a '0px' reset makes Chromium report a stale, sticky
    // scrollHeight here); the freshly-collapsed case never measures at all —
    // the effect below snaps it to the minimum.
    const cap = isMobile ? Math.round(window.innerHeight * 0.4) : 200;
    el.style.height = 'auto';
    el.style.height = `${Math.min(Math.max(el.scrollHeight, 24), cap)}px`;
  }, [isMobile, composerExpanded]);

  useEffect(() => {
    autoResize();
  }, [input, autoResize]);

  // A FRESHLY collapsed editor lands at the minimum height — never a
  // carried-over tall box (post-collapse scrollHeight is unreliable, so we
  // don't measure here at all). Auto-grow takes back over on the next input.
  // Declared after the autoResize effect so it runs last on the collapse
  // commit and wins.
  const wasExpandedRef = useRef(composerExpanded);
  useEffect(() => {
    const el = textareaRef.current;
    if (wasExpandedRef.current && !composerExpanded && el) {
      el.style.height = '24px';
    }
    wasExpandedRef.current = composerExpanded;
  }, [composerExpanded]);

  // Handle prompt enhancement
  const handleEnhancePrompt = async () => {
    if (!input.trim() || isEnhancing) return;

    setIsEnhancing(true);
    try {
      // Build context from recent messages
      const context = messages.slice(-5).map(msg => ({
        role: msg.type === 'user' ? 'user' : 'assistant',
        content: msg.type === 'user' || msg.type === 'assistant' ? msg.content : '',
      })).filter(msg => msg.content);

      const result = await api.enhancePrompt(input, context);
      setInput(result.enhanced_prompt);
    } catch (error) {
      console.error('Failed to enhance prompt:', error);
    } finally {
      setIsEnhancing(false);
    }
  };

  const commitTitleRename = () => {
    const next = titleDraft.trim();
    if (next && activeTab) renameTab(activeTab.id, next);
    setRenamingTitle(false);
  };

  // Auto-title the active conversation from its state + first/last message.
  const handleAutoTitle = async () => {
    if (!activeTab || titling) return;
    setTitling(true);
    try {
      const title = await generateTitleFor(activeTab.sessionId, activeTab.messages);
      if (title) renameTab(activeTab.id, title);
      else notifyError(new Error('The model returned an empty title'), 'Could not auto-title');
    } catch (err) {
      notifyError(err, 'Could not auto-title');
    } finally {
      setTitling(false);
    }
  };

  // Palette → composer bridge: "Open the Relay" reaches ChatPanel via a window
  // event (the command registry can't hold refs into this component). The rest
  // of the conversation tools live INSIDE the relay — it is the conversation's
  // command surface; the palette stays app-level.
  useEffect(() => {
    const openRelay = () => setShowRelay(true);
    window.addEventListener('agentx:relay-open', openRelay);
    return () => window.removeEventListener('agentx:relay-open', openRelay);
  }, []);

  // Steer the running turn: fold the typed message into the in-flight run
  // instead of starting a new one. The steer bubble is appended when the server
  // echoes the `steer` event back, so we just clear the composer here.
  const handleSteer = () => {
    if (!input.trim()) return;
    stream.steer(input);
    setInput('');
    closeMention();
  };

  // Unified submit: steer while a turn streams, else background-queue when
  // armed, else start a new streaming turn.
  const submit = () => {
    // Allow a media-only turn (no text) when not steering; steering stays text-only.
    if (!input.trim() && (isTyping || (pendingImages.length === 0 && pendingAudio.length === 0))) return;
    if (uploadingImages > 0 || uploadingAudio > 0 || recording) return;
    if (isTyping) {
      handleSteer();
    } else if (bgArmed) {
      handleSendBackground();
      setBgArmed(false);
    } else {
      handleSend();
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    // When the @-mention popover is open, it owns navigation keys.
    if (mention.open && mentionItems.length > 0) {
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        setMention(m => ({ ...m, highlight: Math.min(m.highlight + 1, mentionItems.length - 1) }));
        return;
      }
      if (e.key === 'ArrowUp') {
        e.preventDefault();
        setMention(m => ({ ...m, highlight: Math.max(m.highlight - 1, 0) }));
        return;
      }
      if (e.key === 'Enter' || e.key === 'Tab') {
        e.preventDefault();
        const picked = mentionItems[mention.highlight];
        if (picked) pickMention(picked);
        return;
      }
      if (e.key === 'Escape') {
        e.preventDefault();
        closeMention();
        return;
      }
    }
    // Ctrl/Cmd+Enter always sends — the expanded box's explicit submit.
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      submit();
      return;
    }
    if (e.key === 'Enter' && !e.shiftKey) {
      // Expanded drafting box: Enter is a newline, not a send.
      if (composerExpanded) return;
      e.preventDefault();
      submit();
    }
  };

  // Group messages by plan subtask so each step's output renders under a
  // collapsible "Step k/n" header. Memoized on the message array.
  const tabMessages = activeTab?.messages;
  const groupedItems = useMemo(
    () => groupMessagesBySteps(tabMessages ?? []),
    [tabMessages],
  );
  // planId → whether the plan is still running (drives default-collapse).
  const planRunningById = useMemo(() => {
    const map = new Map<string, boolean>();
    for (const m of tabMessages ?? []) {
      if (m.type === 'plan_execution') map.set(m.planId, m.status === 'running');
    }
    return map;
  }, [tabMessages]);

  // Listen for "jump to step" from the Plans drawer: scroll to the step group
  // (or plan card), expand it, and flash it.
  const activeTabId = activeTab?.id;
  useEffect(() => {
    const container = messagesContainerRef.current;
    if (!container) return;
    const handler = (e: Event) => {
      const detail = (e as CustomEvent<{ tabId: string; planId: string; subtaskId?: number }>).detail;
      if (!detail || detail.tabId !== activeTabId) return;
      const selector =
        detail.subtaskId != null
          ? `[data-step-anchor="${CSS.escape(`${detail.planId}:${detail.subtaskId}`)}"]`
          : `[data-plan-anchor="${CSS.escape(detail.planId)}"]`;
      // Defer one frame so a freshly-switched tab has rendered.
      requestAnimationFrame(() => {
        const el = container.querySelector<HTMLElement>(selector);
        if (!el) return;
        el.scrollIntoView({ behavior: 'smooth', block: 'center' });
        el.classList.add('flash-target');
        setIsPinned(false);
        setTimeout(() => el.classList.remove('flash-target'), 1500);
      });
    };
    window.addEventListener('agentx:jump-to-step', handler);
    return () => window.removeEventListener('agentx:jump-to-step', handler);
  }, [activeTabId]);

  // Auto-offer to resume an interrupted plan: when this conversation has a plan
  // card still 'running' whose Redis snapshot is still resumable, append a
  // one-time `choice` exhibit (id exh_resume_{planId}) nudging the user to
  // continue it. The exhibit itself (persisted, possibly answered) is the dedupe
  // — once offered it's never re-added.
  const resumeCheckedRef = useRef<Set<string>>(new Set());
  useEffect(() => {
    const tab = activeTab;
    if (!tab?.sessionId || isTyping) return;
    const candidatePlanIds = Array.from(new Set(
      tab.messages
        .filter((m): m is PlanExecutionMessage =>
          m.type === 'plan_execution' && (m.status === 'running' || m.status === 'interrupted'))
        .map(m => m.planId),
    ));
    for (const planId of candidatePlanIds) {
      const key = `${tab.id}:${planId}`;
      if (resumeCheckedRef.current.has(key)) continue;
      const alreadyOffered = tab.messages.some(
        m => m.type === 'exhibit' && m.exhibit.id === resumeExhibitId(planId),
      );
      resumeCheckedRef.current.add(key);
      if (alreadyOffered) continue;
      api.getPlanStatus(planId, tab.sessionId)
        .then(res => {
          if (!res.found || !res.resumable) return;
          const total = res.subtask_count ?? res.subtasks?.length ?? 0;
          const done = res.completed_count ?? 0;
          const until = expiryLabel(res.ttl_seconds);
          const phrase = ttlPhrase(res.ttl_seconds);
          const lifetime = until ? ` It stays resumable for ${phrase} (until ${until}).` : '';
          const exhibit: Exhibit = {
            schemaVersion: 1,
            id: resumeExhibitId(planId),
            title: 'Interrupted plan',
            layout: 'stack',
            elements: [{
              type: 'choice',
              title: 'Interrupted plan',
              prompt: `An earlier plan was interrupted (${done}/${total} steps done).${lifetime} Resume it?`,
              options: [RESUME_CONFIRM, RESUME_DISMISS],
            }],
          };
          const msg: ExhibitMessage = {
            id: createMessageId(), type: 'exhibit',
            timestamp: new Date().toISOString(), exhibit,
          };
          appendMessage(msg);
        })
        .catch(() => { /* best-effort nudge */ });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeTab?.id, activeTab?.sessionId, activeTab?.messages, isTyping]);

  if (!activeTab) {
    return (
      <div className="chat-panel-empty">
        <Bot size={48} />
        <p>Select or create a conversation to start chatting</p>
        {isMobile && (
          <button
            type="button"
            className="chat-panel-empty-conv"
            onClick={() => openModal(SURFACES.conversations)}
          >
            <PanelLeftOpen size={16} />
            <span>Show conversations</span>
          </button>
        )}
      </div>
    );
  }

  const messages = activeTab.messages;

  return (
    <div className="chat-panel">
      {/* Shared aurora gradient for icon strokes (relay tiles, welcome hero) —
          stops ride the theme's accent tokens, so every theme keeps its own
          two-tone identity. Mounted here so it exists whenever chat renders. */}
      <svg width="0" height="0" style={{ position: 'absolute' }} aria-hidden focusable="false">
        <defs>
          <linearGradient id="ax-aurora-grad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="var(--accent-primary, #8b5cf6)" />
            <stop offset="100%" stopColor="var(--accent-secondary, #06b6d4)" />
          </linearGradient>
        </defs>
      </svg>
      {/* Header */}
      <div className="chat-panel-header">
        <div className="chat-panel-info">
          {/* Mobile: the desktop Conversations rail is hidden <600px, so open it
              as a drawer from here (the command palette is the other entry). */}
          {isMobile && (
            <button
              type="button"
              className="chat-panel-conv-toggle"
              onClick={() => openModal(SURFACES.conversations)}
              title="Show conversations"
              aria-label="Show conversations"
            >
              <PanelLeftOpen size={18} />
            </button>
          )}
          {renamingTitle ? (
            <input
              className="chat-panel-title-input"
              value={titleDraft}
              autoFocus
              onFocus={(e) => e.currentTarget.select()}
              onChange={(e) => setTitleDraft(e.target.value)}
              onBlur={commitTitleRename}
              onKeyDown={(e) => {
                if (e.key === 'Enter') { e.preventDefault(); commitTitleRename(); }
                else if (e.key === 'Escape') { e.preventDefault(); setRenamingTitle(false); }
              }}
              aria-label="Rename conversation"
            />
          ) : (
            <button
              type="button"
              className="chat-panel-title"
              onClick={() => { setTitleDraft(activeTab.title); setRenamingTitle(true); }}
              title="Rename conversation"
            >
              {activeTab.title}
            </button>
          )}
          {/* Context usage moved to the composer context chip (one indicator). */}
          <CheckpointsBadge
            conversationId={activeTab.sessionId}
            flashSignal={checkpointSignal}
          />
          {attachedWorkspaceId && (
            <WorkspaceBadge
              workspaceId={attachedWorkspaceId}
              onOpen={() => openModal(SURFACES.workspaces)}
            />
          )}
          {traceRun && (
            <button
              type="button"
              className={`run-trace-badge ${activeDelegationCount > 0 ? 'live' : ''}`}
              onClick={openRunTrace}
              title={activeDelegationCount > 0
                ? `View team run trace — ${activeDelegationCount} running`
                : 'View team run trace'}
            >
              <ArrowRightLeft size={12} />
              <span>Trace</span>
              <span className="run-trace-count">{traceRun.totals.count}</span>
            </button>
          )}
        </div>
      </div>

      {activeTab.noMemorization && (
        <div className="no-memo-banner" role="status">
          <Ghost size={14} />
          <span>
            <strong>No Memorization is on.</strong> This conversation will not be
            stored or recalled — treat its contents as ephemeral and avoid
            relying on continuity later.
          </span>
        </div>
      )}

      {/* Messages */}
      <div className="chat-panel-messages" ref={messagesContainerRef}>
        {messages.length === 0 && (
          <div className="chat-panel-welcome">
            <div className="welcome-orb" aria-hidden>
              {activeWorkflow
                ? <Crown size={30} />
                : <AgentAvatar avatar={tabProfile?.avatar} size={34} fill />}
            </div>
            <h2 className="welcome-title">
              {welcomeGreeting()} — {activeWorkflow
                ? `team ${activeWorkflow.name} is assembled.`
                : `I'm ${tabProfile?.name || 'AgentX'}.`}
            </h2>
            <p className="welcome-sub">
              {researchMode
                ? 'Research Mode is armed — give me a question worth digging into.'
                : 'What are we thinking through today?'}
            </p>
            <div className="welcome-starters">
              {WELCOME_STARTERS.map(s => {
                const Icon = s.icon;
                return (
                  <button
                    key={s.label}
                    className="welcome-starter"
                    onClick={() => {
                      setInput(s.prompt);
                      requestAnimationFrame(() => {
                        const el = textareaRef.current;
                        if (el) {
                          el.focus();
                          el.setSelectionRange(el.value.length, el.value.length);
                        }
                      });
                    }}
                  >
                    <Icon size={13} />
                    <span>{s.label}</span>
                  </button>
                );
              })}
            </div>
            {activeTab && (
              <WelcomeProjectRow
                convKey={activeTab.sessionId ?? activeTab.id}
                sessionId={activeTab.sessionId ?? undefined}
                attachedWorkspaceId={attachedWorkspaceId}
              />
            )}
          </div>
        )}

        <div className="chat-thread">
        {groupedItems.map((item) => {
          if (item.kind === 'stepGroup') {
            return (
              <StepGroup
                key={item.key}
                step={item.step}
                messages={item.messages}
                agentName={agentName}
                avatarId={tabProfile?.avatar}
                defaultCollapsed={!planRunningById.get(item.step.planId)}
                onSubmitChoice={submitChoice}
                busy={isTyping}
              />
            );
          }
          if (item.kind === 'toolRun') {
            return (
              <div key={item.key} className="message-bubble tool_call">
                <ToolRunGroup messages={item.messages} />
              </div>
            );
          }
          const { message } = item;
          // The plan_execution card is the jump target for plan-level focus.
          if (message.type === 'plan_execution') {
            return (
              <div key={message.id} data-plan-anchor={message.planId}>
                <MessageBubble message={message} agentName={agentName} avatarId={avatarForMessage(message)} onSubmitChoice={submitChoice} busy={isTyping} />
              </div>
            );
          }
          return (
            <MessageBubble
              key={message.id}
              message={message}
              agentName={agentName}
              avatarId={avatarForMessage(message)}
              onSubmitChoice={submitChoice}
              onAmbassador={handleAmbassador}
              ambassadorStatus={message.type === 'assistant' ? ambassadorStatusFor(message.id) : undefined}
              busy={isTyping}
            />
          );
        })}

        {/* Streaming message or activity indicator. The turn is NEVER visually
            dead while streaming: prose renders live; otherwise the spinner
            bubble shows — except while a delegation card is the active thing,
            where a full empty bubble would look stalled, so a slim activity
            line keeps the pulse instead (fixes the dead zone after delegation
            results / between tool rounds). */}
        {isTyping && streamingContent && (
          <div className="message-bubble assistant">
            <div className="message-avatar assistant-avatar">
              <AgentAvatar avatar={tabProfile?.avatar} size={16} fill />
            </div>
            <div className="message-body">
              {/* The same name row the settled turn carries, so nothing moves
                  down a line when the turn lands. */}
              <div className="assistant-header">
                <span className="assistant-name">{agentName}</span>
              </div>
              <div className="streaming-message">
                {(() => {
                  // Find all thinking blocks and show the last one (active during streaming)
                  const thinkMatches = [
                    ...streamingContent.matchAll(/<think(?:ing)?>([\s\S]*?)(?:<\/think(?:ing)?>|$)/gi)
                  ];
                  const lastMatch = thinkMatches[thinkMatches.length - 1];
                  if (!lastMatch) return null;
                  // The reasoning is in flight until its block closes. After
                  // that the answer is what streams, and the row folds.
                  const reasoning = !/<\/think(?:ing)?>$/i.test(lastMatch[0]);
                  return <ThinkingBubble thinking={lastMatch[1]} isStreaming={reasoning} />;
                })()}
                <MessageContent content={stripThinkingTags(streamingContent, true)} />
              </div>
            </div>
          </div>
        )}
        {isTyping && !streamingContent && (
          activeDelegationCount === 0 ? (
            <div className="message-bubble assistant">
              <div className="message-avatar assistant-avatar">
                <AgentAvatar avatar={tabProfile?.avatar} size={16} fill />
              </div>
              <div className="message-body">
                <div className="assistant-header">
                  <span className="assistant-name">{agentName}</span>
                </div>
                <div className="stream-spinner">
                  <div className="stream-spinner-ring" />
                  <span className="stream-spinner-text">
                    {stream.state.activity?.label || 'Thinking...'}
                  </span>
                </div>
              </div>
            </div>
          ) : (
            <div className="stream-activity-line">
              <div className="stream-spinner-ring" />
              <span>{stream.state.activity?.label || 'Working with teammates…'}</span>
            </div>
          )
        )}

        <div ref={messagesEndRef} />
        </div>

        {/* Jump-to-latest affordance — visible only when the user has
            scrolled away from the bottom. Clicking re-pins and follows
            new messages again. */}
        {!isPinned && (
          <button
            className="auto-scroll-toggle"
            onClick={() => scrollToBottom()}
            title="Jump to latest"
            aria-label="Jump to latest message"
          >
            <ChevronDown size={16} />
          </button>
        )}
      </div>

      {/* Input */}
      <div className="chat-panel-input">
        {bgArmed && (
          <div className="bg-armed-chip">
            <Box size={12} />
            <span>Next message runs in the background</span>
            <button
              onClick={() => setBgArmed(false)}
              aria-label="Cancel background mode"
              title="Cancel background mode"
            >
              <X size={12} />
            </button>
          </div>
        )}
        <div className="input-controls">
          <button
            ref={profileButtonRef}
            className={`profile-indicator ${showAgentSelector ? 'active' : ''}`}
            onClick={() => setShowAgentSelector(!showAgentSelector)}
            title="Select agent profile"
          >
            <span className="profile-indicator-avatar">
              {activeWorkflow
                ? <Crown size={12} />
                : <AgentAvatar avatar={tabProfile?.avatar} size={14} fill />}
            </span>
            <span>{tabProfile?.name || 'Select Agent'}</span>
            {activeWorkflow && (
              <span
                className="profile-indicator-workflow"
                title={`Team: ${activeWorkflow.name}`}
              >
                <WorkflowIcon size={10} />
                <span>{activeWorkflow.name}</span>
              </span>
            )}
            <ChevronUp size={10} className={showAgentSelector ? 'rotated' : ''} />
          </button>
          <AgentSelectorDropdown
            isOpen={showAgentSelector}
            onClose={() => setShowAgentSelector(false)}
            anchorRef={isMobile ? mobileAgentBtnRef : profileButtonRef}
          />

          {/* Inline model chip — per-conversation model override */}
          <button
            className={`composer-chip ${activeTab?.modelOverride ? 'active' : ''}`}
            onClick={() => setShowModelPicker(true)}
            title={activeTab?.modelOverride ? 'Model (overridden for this chat)' : 'Model (from profile) — click to override'}
          >
            <Cpu size={12} />
            <span>{modelLabel}</span>
          </button>

          {/* Memory toggle chip — locks once the conversation has started */}
          <button
            className={`composer-chip ${activeTab?.noMemorization ? 'warn' : ''}`}
            onClick={() => canToggleMemory && setNoMemorization(!(activeTab?.noMemorization ?? false))}
            disabled={!canToggleMemory}
            title={
              activeTab?.noMemorization
                ? 'No Memorization is on — this chat is ephemeral'
                : canToggleMemory
                  ? 'Memorization on — click to make this chat ephemeral'
                  : 'Memorization locked once the conversation has started'
            }
          >
            {activeTab?.noMemorization ? <Ghost size={12} /> : <MemoryStick size={12} />}
            <span>{activeTab?.noMemorization ? 'No memory' : 'Memory'}</span>
          </button>

          {/* Solo/Team chip — per-conversation ad-hoc delegation toggle.
              Never locks (per-turn semantics). Visibility: showSoloToggle. */}
          {showSoloToggle && (
            <button
              className={`composer-chip ${soloMode ? '' : 'active'}`}
              onClick={() => setNoDelegation(!soloMode)}
              title={
                soloMode
                  ? 'Solo — this agent handles everything itself; click to allow delegation to teammates'
                  : 'Team — this agent may delegate subtasks to roster teammates; click to go solo'
              }
            >
              {soloMode ? <UserX size={12} /> : <Users size={12} />}
              <span>{soloMode ? 'Solo' : 'Team'}</span>
            </button>
          )}

          {/* Thinking Mode chip — ONE per-conversation selection covering the
              thinking patterns AND Research Mode (they're mutually exclusive
              server-side; presenting them as one choice makes that visible).
              Auto (default) lets the profile/auto chain decide. */}
          <ThinkingModeMenu
            value={thinkingMode}
            onChange={setThinkingMode}
            options={thinkingModeOptions}
          >
            <button
              className={`composer-chip ${thinkingMode ? 'active' : ''}`}
              title="Thinking mode — how the agent works this conversation (Auto picks per message; Research replaces thinking patterns)"
            >
              {researchMode ? <Telescope size={12} /> : <Brain size={12} />}
              <span>{THINKING_MODE_LABELS[thinkingMode] ?? 'Thinking'}</span>
            </button>
          </ThinkingModeMenu>
        </div>
        {(pendingImages.length > 0 || uploadingImages > 0 || pendingAudio.length > 0 ||
          uploadingAudio > 0 || recording) && (
          <div className="composer-images">
            <MessageImages
              images={pendingImages}
              onRemove={(i) => setPendingImages(prev => prev.filter((_, idx) => idx !== i))}
            />
            <MessageAudio
              audio={pendingAudio}
              onRemove={(i) => setPendingAudio(prev => prev.filter((_, idx) => idx !== i))}
            />
            {recording && (
              <span className="composer-recording">
                <span className="composer-recording-dot" aria-hidden />
                Recording…
                <button type="button" onClick={handleRecordToggle} title="Stop and attach">
                  Stop
                </button>
                <button type="button" onClick={handleRecordCancel} title="Discard the recording">
                  Cancel
                </button>
              </span>
            )}
            {(uploadingImages > 0 || uploadingAudio > 0) && (
              <span className="composer-images-uploading">Uploading {uploadingImages + uploadingAudio}…</span>
            )}
            {visionUnsupported && (
              <span className="composer-images-warning" title="The selected model can't see images">
                <AlertTriangle size={13} /> This model can't see images — they'll be sent as text only.
              </span>
            )}
            {audioViaTranscript && (
              <span className="composer-images-warning" title="The selected model can't hear audio">
                <AlertTriangle size={13} /> This model can't hear audio — a transcript will be sent instead.
              </span>
            )}
          </div>
        )}
        <button
          className={`composer-expand-toggle${composerExpanded ? ' expanded' : ''}`}
          onClick={toggleComposerExpanded}
          aria-expanded={composerExpanded}
          aria-label={composerExpanded ? 'Collapse the drafting box' : 'Expand the drafting box'}
          title={
            composerExpanded
              ? 'Collapse — Enter sends again'
              : 'Expand the drafting box — Enter makes a new line, Ctrl+Enter sends'
          }
        >
          {composerExpanded ? <ChevronDown size={13} /> : <ChevronUp size={13} />}
        </button>
        <div className={`input-container${composerExpanded ? ' expanded' : ''}`}>
          <input
            ref={imageInputRef}
            type="file"
            accept={IMAGE_TYPES.join(',')}
            multiple
            hidden
            onChange={(e) => {
              handlePickImages(e.target.files);
              e.target.value = '';
            }}
          />
          <input
            ref={audioInputRef}
            type="file"
            accept={AUDIO_TYPES.join(',')}
            multiple
            hidden
            onChange={(e) => {
              handlePickAudio(e.target.files);
              e.target.value = '';
            }}
          />
          <input
            ref={docInputRef}
            type="file"
            accept=".pdf,.txt,.md,.markdown,.csv,.json,.log,.yaml,.yml,.toml,.xml,.html,.css,.js,.ts,.tsx,.jsx,.py,.go,.rs,.java,.c,.cc,.cpp,.h,.hpp,.sh,.rb,.php,.sql,text/*,application/pdf"
            multiple
            hidden
            onChange={(e) => {
              handlePickDocs(e.target.files);
              e.target.value = '';
            }}
          />
          {isMobile && (
            <button
              ref={mobileAgentBtnRef}
              className={`mobile-agent-chip ${showAgentSelector ? 'active' : ''}`}
              onClick={() => setShowAgentSelector(v => !v)}
              title="Select agent profile"
              aria-label="Select agent profile"
            >
              {activeWorkflow
                ? <Crown size={16} />
                : <AgentAvatar avatar={tabProfile?.avatar} size={18} fill />}
            </button>
          )}
          <button
            ref={relayButtonRef}
            className={`relay-trigger ${showRelay ? 'active' : ''} ${
              !showRelay && bgArmed ? 'armed' : !showRelay && hasUnreadBgJobs ? 'alerting' : ''
            }`}
            onClick={() => {
              setShowRelay(v => !v);
              if (!showRelay) setHasUnreadBgJobs(false);
            }}
            title="Relay — attach, project, background & inbox"
            aria-label="Open Relay menu"
          >
            <Orbit size={18} />
            {hasUnreadBgJobs && !showRelay && <span className="relay-trigger-badge" />}
          </button>
          <RelayMenu
            isOpen={showRelay}
            onClose={() => setShowRelay(false)}
            anchorRef={relayButtonRef}
            canEnhance={!!input.trim() && !isTyping}
            onEnhance={handleEnhancePrompt}
            isEnhancing={isEnhancing}
            canArmBackground={!!input.trim() || bgArmed}
            backgroundArmed={bgArmed}
            onToggleBackground={() => setBgArmed(v => !v)}
            onJobsChanged={() => setHasUnreadBgJobs(false)}
            onAttachFile={() => docInputRef.current?.click()}
            attachingFile={attachingFile}
            onAttachImage={() => imageInputRef.current?.click()}
            uploadingImage={uploadingImages > 0}
            visionEnabled={visionEnabled}
            onAttachAudio={() => audioInputRef.current?.click()}
            onRecordVoice={isRecordingSupported() ? handleRecordToggle : undefined}
            uploadingAudio={uploadingAudio > 0}
            recordingVoice={recording}
            audioEnabled={audioEnabled}
            onOpenProject={() => openModal(SURFACES.workspaces)}
            projectName={projectName}
            hasProject={!!attachedWorkspaceId}
            onAutoTitle={handleAutoTitle}
            canAutoTitle={(activeTab?.messages.length ?? 0) > 0}
            titling={titling}
            thinkingMode={thinkingMode}
            onThinkingModeChange={setThinkingMode}
            thinkingModeOptions={thinkingModeOptions}
            useMemory={useMemory}
            canToggleMemory={canToggleMemory}
            onToggleMemory={() => setNoMemorization(!(activeTab?.noMemorization ?? false))}
            showSoloToggle={showSoloToggle}
            soloMode={soloMode}
            onToggleSolo={() => setNoDelegation(!soloMode)}
            modelLabel={modelLabel}
            modelOverridden={!!activeTab?.modelOverride}
            onOpenModelPicker={() => setShowModelPicker(true)}
            contextChip={contextChip}
            agentName={tabProfile?.name}
            conversationId={activeTab?.sessionId ?? undefined}
            onOpenState={() =>
              openModal({ ...SURFACES.conversationState, props: { conversationId: activeTab?.sessionId } })
            }
          />
          <textarea
            ref={textareaRef}
            value={input}
            onChange={(e) => {
              setInput(e.target.value);
              refreshMention(e.target.value, e.target.selectionStart ?? e.target.value.length);
            }}
            onClick={(e) => refreshMention(input, e.currentTarget.selectionStart ?? input.length)}
            onKeyDown={handleKeyDown}
            onPaste={(e) => {
              // Paste-to-attach: route pasted images straight into the composer
              // (Tauri's webview doesn't deliver HTML5 file drops, so paste +
              // click-to-browse are the two attach paths). Text paste is untouched.
              const files = e.clipboardData?.files;
              if (
                visionEnabled && files && files.length > 0 &&
                Array.from(files).some(f => IMAGE_TYPES.includes(f.type))
              ) {
                e.preventDefault();
                void handlePickImages(files);
              }
            }}
            placeholder={
              isTyping
                ? (isMobile || composerExpanded
                    ? 'Steer the running agent…'
                    : 'Steer the running agent... (Shift+Enter for new line)')
                : composerExpanded
                  ? (isMobile
                      ? 'Draft freely — the send button submits'
                      : 'Draft freely — Enter for a new line, Ctrl+Enter to send')
                  : projectName
                    ? (isMobile ? `Message in ${projectName}…` : `Message in ${projectName}… (Shift+Enter for new line)`)
                    : (isMobile ? 'Type your message…' : 'Type your message... (Shift+Enter for new line)')
            }
            rows={1}
          />
          <MentionAutocomplete
            isOpen={mention.open}
            items={mentionItems}
            highlight={mention.highlight}
            anchorRef={textareaRef}
            onHover={(i) => setMention(m => ({ ...m, highlight: i }))}
            onPick={(p) => pickMention(p)}
            onClose={closeMention}
          />
          {isTyping ? (
            <>
              <button
                className="stop-button"
                onClick={() => {
                  stream.stop();
                  setStreaming(false);
                }}
                title="Stop generating"
              >
                <Square size={16} />
              </button>
              <button
                className="send-button steer"
                onClick={submit}
                disabled={!input.trim()}
                title="Steer the running agent"
              >
                <Send size={18} />
              </button>
            </>
          ) : (
            <button
              className={`send-button ${bgArmed ? 'armed' : ''}`}
              onClick={submit}
              disabled={
                (!input.trim() && pendingImages.length === 0 && pendingAudio.length === 0) ||
                uploadingImages > 0 || uploadingAudio > 0 || recording
              }
              title={bgArmed ? 'Send to background' : 'Send'}
            >
              {bgArmed ? <Box size={18} /> : <Send size={18} />}
            </button>
          )}
        </div>
        <div className="input-stats">
          <span className={input.length > 4000 ? 'warning' : ''}>
            {input.length} chars · ~{Math.ceil(input.length / 4)} tokens
          </span>
          {/* Context usage sits beside the draft-message token estimate — a
              fitting, non-invasive home (it replaced the composer chip). Shown
              whenever the model window is known; warns near the ceiling with a
              hint that older turns are summarized automatically. */}
          {contextChip && (
            <span className={contextChip.warn ? 'warning' : ''} title={contextChip.title}>
              {' · '}{contextChip.label}
            </span>
          )}
          <ConversationStateBadge conversationId={activeTab?.sessionId} flashSignal={stateSignal} />
        </div>
      </div>

      <ModelPickerModal
        isOpen={showModelPicker}
        onClose={() => setShowModelPicker(false)}
        value={activeTab?.modelOverride || ''}
        onChange={(modelId) => setActiveTabModel(modelId || null)}
        showDefault
      />
    </div>
  );
}

