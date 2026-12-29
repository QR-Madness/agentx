// ─── The rare actions of the Memory page, behind one button ────────────────
//
// Each says what it does, and one that can't run says why.

import { Download, PackageOpen, RefreshCw, Upload, Wrench, Zap } from 'lucide-react';
import {
  Button, DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuSeparator, DropdownMenuTrigger,
} from '../ui';

export interface MemoryToolsProps {
  /** Whether one memory is chosen, and not everything. */
  oneChosen: boolean;
  busy: { consolidate: boolean; export: boolean; import: boolean; extract: boolean; refresh: boolean };
  onConsolidate: () => void;
  onExport: () => void;
  onImport: () => void;
  onExtract: () => void;
  onRefresh: () => void;
}

export function MemoryTools({ oneChosen, busy, onConsolidate, onExport, onImport, onExtract, onRefresh }: MemoryToolsProps) {
  const about = (running: boolean, does: string) => (running ? 'Running.' : does);
  const tools = [
    [
      { name: 'Consolidate now', about: about(busy.consolidate, 'Learn from new messages at once. It also happens by itself.'), icon: Zap, off: busy.consolidate, run: onConsolidate },
    ],
    [
      { name: 'Export', about: about(busy.export, 'Save a copy as a file.'), icon: Download, off: busy.export, run: onExport },
      { name: 'Import', about: about(busy.import, 'Add what such a file holds, or replace memory with it.'), icon: Upload, off: busy.import, run: onImport },
      {
        name: 'Extract', icon: PackageOpen, off: busy.extract || !oneChosen, run: onExtract,
        about: about(busy.extract, oneChosen ? 'Move this memory into a file on the server, out of use.' : 'Choose one memory first: “Everything” can’t be extracted.'),
      },
    ],
    [
      { name: 'Refresh', about: '', icon: RefreshCw, off: busy.refresh, run: onRefresh },
    ],
  ];
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="ghost" aria-label="Memory tools" className="mem-tools">
          <Wrench size={16} aria-hidden /> <span className="mem-tools-label">Tools</span>
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-[min(320px,calc(100vw-24px))]">
        {tools.map((group, at) => (
          <div key={group[0].name} role="group">
            {at > 0 && <DropdownMenuSeparator />}
            {group.map(tool => (
              // Not `disabled`: the arrow keys pass such an item by, and nobody hears why it can't run.
              <DropdownMenuItem key={tool.name} aria-disabled={tool.off} data-disabled={tool.off ? '' : undefined}
                onSelect={event => { if (tool.off) event.preventDefault(); else tool.run(); }} textValue={tool.name}
                className="group items-start gap-3 data-[disabled]:opacity-100">
                <tool.icon size={16} aria-hidden className="mt-0.5 shrink-0 text-fg-secondary group-data-[disabled]:opacity-50" />
                <span className="flex min-w-0 flex-col">
                  <span className="group-data-[disabled]:opacity-60">{tool.name}</span>
                  {tool.about && <span className="text-xs text-fg-secondary">{tool.about}</span>}
                </span>
              </DropdownMenuItem>
            ))}
          </div>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
