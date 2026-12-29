/**
 * ChatOptionsMenu — how this chat runs (its model, memory, teammates and thinking),
 * behind one button above the message box. What differs from the agent's own way stays
 * beside the button as a chip. A click on a chip opens the same panel, so each setting
 * is changed in one place.
 *
 * Not on a phone: there is no room for the row, and the Relay menu has the settings
 * there (`RelayMenu`, "Chat controls").
 */

import { useEffect, useId, useRef, useState, type ReactNode } from 'react';
import {
  Brain, ChevronDown, ChevronRight, ChevronUp, Cpu, Ghost, Lock, MemoryStick, SlidersHorizontal, Telescope, Users, UserX,
} from 'lucide-react';
import { FieldTrigger, Popover, PopoverContent, PopoverTrigger, Switch } from '../ui';
import { modelShortLabel } from '../../lib/modelLabel';
import { RESEARCH_MODE, THINKING_MODE_LABELS, type OwnThinking, type ThinkingModeOption } from '../../lib/thinkingModes';
import { fetchGlobalDefaultModel } from '../common/modelCatalog';
import { ThinkingModeMenu } from './ThinkingModeMenu';
import './ChatOptionsMenu.css';

/** The settings of one chat, as the composer hands them to this panel and to the Relay menu. */
export interface ChatOptions {
  modelLabel: string;
  modelOverridden: boolean;
  onOpenModelPicker: () => void;
  /** Whether the agent has a memory at all. One that has none can't be given one here. */
  agentRemembers: boolean;
  useMemory: boolean;
  /** Memory is chosen before the first message and holds from then on. */
  canToggleMemory: boolean;
  onToggleMemory: () => void;
  /** Whether there is anybody to hand work to. */
  showSoloToggle: boolean;
  soloMode: boolean;
  onToggleSolo: () => void;
  /** '' = Auto … 'research'. */
  thinkingMode: string;
  onThinkingModeChange: (mode: string) => void;
  thinkingModeOptions: ThinkingModeOption[];
  /** What '' stands for when the agent, or Settings, has a pattern. */
  ownThinking: OwnThinking | null;
}

interface ChatOptionsMenuProps extends ChatOptions {
  /** Whether the agent has a model of its own, for the line under the model's name. */
  agentHasModel: boolean;
}

export function ChatOptionsMenu({
  modelLabel, modelOverridden, onOpenModelPicker, agentHasModel,
  agentRemembers, useMemory, canToggleMemory, onToggleMemory,
  showSoloToggle, soloMode, onToggleSolo,
  thinkingMode, onThinkingModeChange, thinkingModeOptions, ownThinking,
}: ChatOptionsMenuProps) {
  const [open, setOpen] = useState(false);
  const id = useId();
  // A chat on "Default model" runs on the one from Settings: the panel gives its name.
  const fromSettings = !modelOverridden && !agentHasModel;
  const [defaultModel, setDefaultModel] = useState<string | null>();
  useEffect(() => {
    if (!open || !fromSettings) return undefined;
    let current = true;
    void fetchGlobalDefaultModel().then(model => { if (current) setDefaultModel(modelShortLabel(model)); });
    return () => { current = false; };
  }, [open, fromSettings]);
  const model = (fromSettings && defaultModel) || modelLabel;
  const thinkingIcon = thinkingMode === RESEARCH_MODE ? Telescope : Brain;
  const thinking = THINKING_MODE_LABELS[thinkingMode] ?? ownThinking?.label ?? 'Auto';
  const thinkingHint = (!thinkingMode && ownThinking?.from) || thinkingModeOptions.find(option => option.value === thinkingMode)?.hint || '';
  // The model picker takes the focus, and gives it back to what had it: this button, not a
  // panel that is closing.
  const button = useRef<HTMLButtonElement>(null);
  const pickModel = () => {
    button.current?.focus();
    setOpen(false);
    onOpenModelPicker();
  };

  const changed = [
    modelOverridden && { icon: Cpu, label: modelLabel, title: `Model for this chat: ${modelLabel}` },
    agentRemembers && !useMemory && { icon: Ghost, label: 'Memory off', title: 'This chat is gone once you close it', warn: true },
    showSoloToggle && soloMode && { icon: UserX, label: 'Solo', title: 'The agent works alone in this chat' },
    !!thinkingMode && { icon: thinkingIcon, label: thinking, title: `Thinking for this chat: ${thinking}` },
  ].filter(entry => !!entry);

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <button ref={button} type="button" className="composer-chip" title="Model, memory, teammates and thinking for this chat">
          <SlidersHorizontal size={12} />
          <span>Options</span>
          {open ? <ChevronDown size={10} /> : <ChevronUp size={10} />}
        </button>
      </PopoverTrigger>
      {changed.map(({ icon: Icon, label, title, warn }) => (
        <button
          key={label}
          type="button"
          className={`composer-chip ${warn ? 'warn' : 'active'}`}
          title={`${title} (open the options)`}
          onClick={() => setOpen(true)}
        >
          <Icon size={12} />
          <span>{label}</span>
        </button>
      ))}
      <PopoverContent side="top" align="start" collisionPadding={12} className="chat-options" aria-label="Options for this chat">
        <OptionRow
          id={`${id}-model`} icon={<Cpu size={16} />} name="Model"
          hint={fromSettings ? (defaultModel === null ? 'Settings name no default yet' : 'The default from Settings') : modelOverridden ? 'Only in this chat' : "The agent's own"}
        >
          <FieldTrigger
            className="chat-options__value" title={model}
            aria-labelledby={`${id}-model ${id}-model-value`} aria-describedby={`${id}-model-hint`}
            onClick={pickModel}
          >
            <span id={`${id}-model-value`}>{model}</span>
            <ChevronRight size={12} aria-hidden />
          </FieldTrigger>
        </OptionRow>
        <OptionRow
          id={`${id}-memory`} icon={useMemory ? <MemoryStick size={16} /> : <Ghost size={16} />} name="Memory"
          hint={!agentRemembers ? 'This agent has no memory. The chat is gone once you close it'
            : (useMemory ? 'Learns from this chat, and recalls others' : 'This chat is gone once you close it')
              + (canToggleMemory ? '' : '. Chosen when the chat started')}
        >
          {!canToggleMemory && <Lock size={12} className="shrink-0 text-fg-muted" aria-hidden />}
          <Switch
            checked={useMemory} disabled={!canToggleMemory} onCheckedChange={onToggleMemory}
            aria-labelledby={`${id}-memory`} aria-describedby={`${id}-memory-hint`}
          />
        </OptionRow>
        {showSoloToggle && (
          <OptionRow
            id={`${id}-team`} icon={soloMode ? <UserX size={16} /> : <Users size={16} />} name="Teammates"
            hint={soloMode ? 'The agent works alone' : 'The agent may hand work to them'}
          >
            <Switch
              checked={!soloMode} onCheckedChange={onToggleSolo}
              aria-labelledby={`${id}-team`} aria-describedby={`${id}-team-hint`}
            />
          </OptionRow>
        )}
        <OptionRow
          id={`${id}-thinking`} icon={thinkingMode === RESEARCH_MODE ? <Telescope size={16} /> : <Brain size={16} />} name="Thinking"
          hint={thinkingHint}
        >
          <ThinkingModeMenu value={thinkingMode} onChange={onThinkingModeChange} options={thinkingModeOptions} align="end">
            <FieldTrigger
              className="chat-options__value"
              aria-labelledby={`${id}-thinking ${id}-thinking-value`} aria-describedby={`${id}-thinking-hint`}
            >
              <span id={`${id}-thinking-value`}>{thinking}</span>
              <ChevronDown size={12} aria-hidden />
            </FieldTrigger>
          </ThinkingModeMenu>
        </OptionRow>
      </PopoverContent>
    </Popover>
  );
}

/** A setting: what it is and what it does now at the left, its control at the right. */
function OptionRow({ id, icon, name, hint, children }: {
  id: string; icon: ReactNode; name: string; hint: string; children: ReactNode;
}) {
  return (
    <div className="chat-options__row">
      <span className="chat-options__icon" aria-hidden>{icon}</span>
      <span className="chat-options__text">
        <span id={id} className="chat-options__name">{name}</span>
        <span id={`${id}-hint`} className="chat-options__hint">{hint}</span>
      </span>
      {children}
    </div>
  );
}
