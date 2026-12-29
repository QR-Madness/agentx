/**
 * HelpText — a help text of the settings with its marks shown as what they mean.
 *
 * `settings_help.yaml` uses three: `code`, **bold** and *emphasis*. The docs-site renders
 * them as Markdown. Nothing else is in use, and the server's tests keep it so
 * (`SettingsHelpTest`).
 */

const MARKS = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*\s][^*]*\*)/;

export function HelpText({ children }: { children: string }) {
  return children.split(MARKS).map((part, index) => {
    if (index % 2 === 0) return part;
    if (part.startsWith('`')) return <code key={index}>{part.slice(1, -1)}</code>;
    if (part.startsWith('**')) return <strong key={index}>{part.slice(2, -2)}</strong>;
    return <em key={index}>{part.slice(1, -1)}</em>;
  });
}
