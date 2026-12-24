/**
 * toolDisplay — how a tool is shown to a person.
 *
 * A tool has two names. Its function name (`scratchpad_note`) is what the
 * model calls, and what the API, the logs and Connectors & Tools use. Its
 * display name ("Working note") is what the chat shows: the tool's row, the
 * line that says it is running, the output drawer, a delegation's trace.
 * Every tool the chat can run for the platform itself has an entry here, with
 * the icon of its row. (The Ambassador's own belt is named separately, in
 * `ambassador/entryModules.tsx`.)
 *
 * A tool from a connected MCP server has no entry: it keeps the name its
 * server gave it, and the generic icon.
 *
 * `InternalToolDisplayNamesTest` (api/agentx_ai/tests.py) reads this file. It
 * fails when the server registers an internal tool that has no entry, and when
 * the server renames one without the old name being listed in LEGACY_NAMES.
 * Keep one entry per line, in the shape `function_name: { label: '…', icon: … },`.
 */

import {
  Brain,
  FileOutput,
  FilePen,
  FilePlus,
  FileSearch,
  FileText,
  FileX,
  Files,
  Flag,
  FolderOpen,
  FolderSearch,
  Globe,
  History,
  Image as ImageIcon,
  ImagePlus,
  LayoutGrid,
  MessageSquare,
  MessagesSquare,
  PenLine,
  Search,
  Sparkles,
  StickyNote,
  Target,
  Terminal,
  Trash2,
  Users,
  Volume2,
  Wrench,
  type LucideIcon,
} from 'lucide-react';

interface ToolDisplay {
  /** The name a conversation shows: sentence case, no underscores. */
  label: string;
  /** Lead icon of the row: a glanceable cue of the kind of work. */
  icon: LucideIcon;
}

const INTERNAL_TOOLS: Record<string, ToolDisplay> = {
  // The web
  web_search: { label: 'Web search', icon: Search },
  web_research: { label: 'Web research', icon: Globe },
  web_extract: { label: 'Read web page', icon: Globe },
  web_map: { label: 'Map website', icon: Globe },
  web_crawl: { label: 'Crawl website', icon: Globe },

  // Working state of the conversation
  checkpoint: { label: 'Checkpoint', icon: Flag },
  scratchpad_note: { label: 'Working note', icon: StickyNote },
  update_conversation_state: { label: 'Update conversation state', icon: Target },
  present_exhibit: { label: 'Present exhibit', icon: LayoutGrid },
  use_skill: { label: 'Use skill', icon: Sparkles },
  delegate_to: { label: 'Delegate', icon: Users },

  // Memory and earlier conversations
  remember_this: { label: 'Keep in memory', icon: Brain },
  forget: { label: 'Forget', icon: Trash2 },
  recall_user_history: { label: 'Recall history', icon: History },
  read_user_message: { label: 'Read full message', icon: MessageSquare },
  read_conversation: { label: 'Read conversation', icon: MessagesSquare },

  // Stored tool outputs
  read_stored_output: { label: 'Read stored output', icon: FileText },
  list_stored_outputs: { label: 'List stored outputs', icon: FileText },
  tool_output_query: { label: 'Search stored output', icon: FileText },
  tool_output_section: { label: 'Read output section', icon: FileText },
  tool_output_path: { label: 'Read output field', icon: FileText },

  // Project documents
  project_search: { label: 'Find project files', icon: FolderSearch },
  list_project_files: { label: 'List project files', icon: Files },
  document_query: { label: 'Search documents', icon: FileSearch },
  read_document: { label: 'Read document', icon: FileText },
  create_document: { label: 'Create document', icon: FilePlus },
  update_document: { label: 'Update document', icon: FilePen },
  append_to_document: { label: 'Append to document', icon: FilePen },
  edit_document: { label: 'Edit document', icon: FilePen },
  rename_document: { label: 'Rename document', icon: PenLine },
  delete_document: { label: 'Delete document', icon: FileX },
  view_image: { label: 'View image', icon: ImageIcon },

  // Generated media
  generate_image: { label: 'Generate image', icon: ImagePlus },
  generate_speech: { label: 'Generate speech', icon: Volume2 },

  // The project's shell working copy
  run_command: { label: 'Run command', icon: Terminal },
  read_file: { label: 'Read working file', icon: FileText },
  write_file: { label: 'Write working file', icon: FileOutput },
  list_files: { label: 'List working files', icon: FolderOpen },
};

/**
 * Names a tool used to have. A stored conversation still holds them, and the
 * server still answers to them (`_TOOL_ALIASES` in mcp/internal_tools.py).
 * One per line, in the shape `old_name: 'current_name',`.
 */
const LEGACY_NAMES: Record<string, string> = {
  workspace_search: 'project_search',
  read_thread: 'read_conversation',
};

function displayOf(toolName: string): ToolDisplay | undefined {
  return INTERNAL_TOOLS[LEGACY_NAMES[toolName] ?? toolName];
}

/** The icon of a tool's row. */
export function toolIconFor(toolName: string): LucideIcon {
  return displayOf(toolName)?.icon ?? Wrench;
}

/**
 * The name to show for a tool: its display name, or the function name itself
 * for a tool this app does not provide.
 */
export function toolLabelFor(toolName: string): string {
  return displayOf(toolName)?.label ?? toolName;
}

/**
 * The line shown while a turn works. While a tool runs, the server's own label
 * carries the function name ("Running web_search…"), and the event's `detail`
 * names the tool by itself, so the line can say what the tool's row will say.
 */
export function activityLabel(status: { phase: string; label: string; detail?: string }): string {
  if (status.phase !== 'running_tool' || !status.detail) return status.label;
  const display = displayOf(status.detail);
  return display ? `${display.label}…` : status.label;
}

/** Every tool that has a display name, as `[functionName, label]`. */
export function internalToolLabels(): [string, string][] {
  return Object.entries(INTERNAL_TOOLS).map(([name, display]) => [name, display.label]);
}

/** The names tools used to have, as `[oldName, currentName]`. */
export function legacyToolNames(): [string, string][] {
  return Object.entries(LEGACY_NAMES);
}
