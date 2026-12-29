/**
 * The frame of what an agent says: its picture and its name, over the text. An answer that uses
 * tools comes in parts, one per round. A later part goes on below the tools without the two:
 * one answer has one head.
 */

import type { ReactNode } from 'react';
import { AgentAvatar } from '../common/AgentAvatar';

interface AgentMessageProps {
  name: string;
  avatarId?: string;
  /** The same agent goes on where it left off (`continuedParts`). */
  continued?: boolean;
  /** What happened to this part, beside the name: stopped, truncated. */
  tags?: ReactNode;
  children: ReactNode;
}

export function AgentMessage({ name, avatarId, continued, tags, children }: AgentMessageProps) {
  return (
    <div className={`message-bubble assistant${continued ? ' continued' : ''}`}>
      {!continued && (
        <div className="message-avatar assistant-avatar">
          <AgentAvatar avatar={avatarId} size={16} fill />
        </div>
      )}
      <div className="message-body">
        {(!continued || tags) && (
          <div className="assistant-header">
            {!continued && <span className="assistant-name">{name}</span>}
            {tags}
          </div>
        )}
        {children}
      </div>
    </div>
  );
}
