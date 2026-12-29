import { MessageContent } from '../MessageContent';
import { ThinkingBubble } from '../ThinkingBubble';
import { MessageActions } from '../MessageActions';
import { MetadataBar } from '../MetadataBar';
import { AgentMessage } from '../AgentMessage';
import type { BubbleProps } from './types';

export function AssistantBubble({ message, agentName, avatarId, continued, onRegenerate, onAmbassador, ambassadorStatus }: BubbleProps<'assistant'>) {
  const displayName = message.agentName || agentName || 'Assistant';
  // A part of a turn that only reasoned and called tools has no text of its
  // own: nothing to render, and nothing to copy or ask about.
  const hasText = message.content.trim().length > 0;
  const tags = (message.interrupted || message.truncated) && (
    <>
      {message.interrupted && (
        <span className="assistant-stopped-tag" title="Generation was stopped; this response is partial">
          stopped
        </span>
      )}
      {message.truncated && (
        <span className="assistant-stopped-tag" title="The response hit the model's token limit; this response may be incomplete">
          truncated
        </span>
      )}
    </>
  );

  return (
    <AgentMessage name={displayName} avatarId={avatarId} continued={continued} tags={tags}>
      {/* CoT is shown expanded *while streaming* (ChatPanel's live preview); once
          the turn lands, it collapses to a quiet affordance so the result — not the
          process — leads. It's session-only; not persisted, gone on reload. */}
      {message.thinking && (
        <ThinkingBubble thinking={message.thinking} defaultExpanded={false} />
      )}

      {hasText && <MessageContent content={message.content} />}

      <MetadataBar
        model={message.model}
        tokensInput={message.tokensInput}
        tokensOutput={message.tokensOutput}
        tokensUsed={message.tokensUsed}
        costEstimate={message.costEstimate}
        costCurrency={message.costCurrency}
        latencyMs={message.latencyMs}
        thinkingPattern={message.thinkingPattern}
        research={message.research}
      />

      {hasText && (
        <MessageActions
          content={message.content}
          isAssistant={true}
          timestamp={new Date(message.timestamp)}
          onRegenerate={onRegenerate}
          onAmbassador={onAmbassador ? () => onAmbassador(message) : undefined}
          ambassadorStatus={ambassadorStatus}
        />
      )}
    </AgentMessage>
  );
}
