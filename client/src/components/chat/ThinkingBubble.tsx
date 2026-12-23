import React, { useEffect, useRef, useState } from 'react';
import { ChevronDown, ChevronRight, Lightbulb } from 'lucide-react';
import './ThinkingBubble.css';

interface ThinkingBubbleProps {
  thinking: string;
  defaultExpanded?: boolean;
  isStreaming?: boolean;
}

/** How near the end still counts as following the live reasoning. */
const FOLLOW_SLACK_PX = 24;

/**
 * The reasoning disclosure. At rest it is one quiet line in the grammar of
 * the memory row and the tool rows (icon, label, count, chevron); while the
 * reasoning is being written it opens as a window on the newest lines, and it
 * folds again when the reasoning ends, so that the answer leads.
 */
export const ThinkingBubble: React.FC<ThinkingBubbleProps> = ({
  thinking,
  defaultExpanded = false,
  isStreaming = false,
}) => {
  const [isExpanded, setIsExpanded] = useState(defaultExpanded || isStreaming);
  // A reader who has used the toggle keeps what they chose.
  const [readerToggled, setReaderToggled] = useState(false);
  const [wasStreaming, setWasStreaming] = useState(isStreaming);
  const contentRef = useRef<HTMLDivElement>(null);
  // The live view keeps to its newest line until the reader scrolls back to
  // read something earlier; scrolling to the end again resumes following.
  const followRef = useRef(true);

  // Open while the reasoning is written, folded once it ends. Adjusted while
  // rendering, so the row never paints one frame in the state it is leaving.
  if (wasStreaming !== isStreaming) {
    setWasStreaming(isStreaming);
    if (!readerToggled) setIsExpanded(isStreaming);
  }

  useEffect(() => {
    const el = contentRef.current;
    if (isStreaming && el && followRef.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [thinking, isStreaming, isExpanded]);

  // The steps are the paragraphs; a blank one (a trailing break while the
  // text streams) is neither counted nor drawn.
  const paragraphs = thinking.split(/\n\n+/).filter(s => s.trim());
  const stepCount = paragraphs.length;

  // Nothing was reasoned: a settled row is not drawn. A live one still says
  // that the agent is reasoning, before its first words arrive.
  if (stepCount === 0 && !isStreaming) return null;

  return (
    <div className={`thinking-bubble ${isExpanded ? 'expanded' : ''} ${isStreaming ? 'streaming' : ''}`}>
      <button
        type="button"
        className="thinking-header"
        onClick={() => {
          setReaderToggled(true);
          setIsExpanded(!isExpanded);
        }}
        aria-expanded={isExpanded}
      >
        <Lightbulb size={14} className={`thinking-icon ${isStreaming ? 'pulse' : ''}`} aria-hidden="true" />
        <span className="thinking-label">{isStreaming ? 'Thinking...' : 'Thinking'}</span>
        {!isStreaming && (
          <span className="thinking-meta">
            {stepCount} {stepCount === 1 ? 'step' : 'steps'}
          </span>
        )}
        {isExpanded ? (
          <ChevronDown size={14} className="thinking-chevron" aria-hidden="true" />
        ) : (
          <ChevronRight size={14} className="thinking-chevron" aria-hidden="true" />
        )}
      </button>

      {isExpanded && stepCount > 0 && (
        <div
          className="thinking-content"
          ref={contentRef}
          onScroll={(event) => {
            const el = event.currentTarget;
            followRef.current = el.scrollHeight - el.scrollTop - el.clientHeight <= FOLLOW_SLACK_PX;
          }}
        >
          {paragraphs.map((paragraph, idx) => (
            <p key={idx} className="thinking-paragraph">
              {paragraph}
            </p>
          ))}
        </div>
      )}
    </div>
  );
};

export default ThinkingBubble;
