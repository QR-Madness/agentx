import { describe, it, expect } from 'vitest';
import { Wrench } from 'lucide-react';
import { activityLabel, internalToolLabels, legacyToolNames, toolIconFor, toolLabelFor } from './toolDisplay';

describe('toolDisplay', () => {
  it('shows a platform tool by its display name', () => {
    expect(toolLabelFor('scratchpad_note')).toBe('Working note');
    expect(toolLabelFor('web_search')).toBe('Web search');
    expect(toolIconFor('scratchpad_note')).not.toBe(Wrench);
  });

  it('leaves a connected server\'s tool under the name its server gave it', () => {
    expect(toolLabelFor('linear_create_issue')).toBe('linear_create_issue');
    expect(toolIconFor('linear_create_issue')).toBe(Wrench);
  });

  it('tells the temporary working copy from the project\'s documents', () => {
    // `read_file` reads the shell's working copy; `read_document` reads a document that stays.
    expect(toolLabelFor('read_file')).toBe('Read working file');
    expect(toolLabelFor('read_document')).toBe('Read document');
  });

  it.each(internalToolLabels())('%s has a display name a person can read', (name, label) => {
    expect(label).toMatch(/^[A-Z][a-z]+( [a-z]+)*$/);
    expect(label).not.toBe(name);
  });

  it('gives no two tools the same display name', () => {
    const labels = internalToolLabels().map(([, label]) => label);
    expect(new Set(labels).size).toBe(labels.length);
  });

  describe('a name a tool used to have', () => {
    it('shows as the tool it became', () => {
      // A conversation stored before the rename still holds the old name.
      expect(toolLabelFor('workspace_search')).toBe(toolLabelFor('project_search'));
      expect(toolIconFor('workspace_search')).toBe(toolIconFor('project_search'));
    });

    it.each(legacyToolNames())('%s points at a tool that has a display name', (_old, current) => {
      expect(toolLabelFor(current)).not.toBe(current);
    });
  });

  describe('activityLabel', () => {
    it('names a running platform tool the way its row will', () => {
      expect(
        activityLabel({ phase: 'running_tool', label: 'Running scratchpad_note…', detail: 'scratchpad_note' }),
      ).toBe('Working note…');
    });

    it('keeps the server\'s line for a connected server\'s tool', () => {
      expect(
        activityLabel({ phase: 'running_tool', label: 'Running linear_create_issue…', detail: 'linear_create_issue' }),
      ).toBe('Running linear_create_issue…');
    });

    it('keeps the server\'s line for another phase, and for a server that names no tool', () => {
      expect(activityLabel({ phase: 'thinking', label: 'Thinking…', detail: 'web_search' })).toBe('Thinking…');
      expect(activityLabel({ phase: 'running_tool', label: 'Running web_search…' })).toBe('Running web_search…');
    });
  });
});
