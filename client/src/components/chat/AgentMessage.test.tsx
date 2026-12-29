import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { AgentMessage } from './AgentMessage';

describe('AgentMessage', () => {
  it('has a picture and a name', () => {
    const { container } = render(<AgentMessage name="Ada">The claim stands.</AgentMessage>);
    expect(screen.getByText('Ada')).toBeInTheDocument();
    expect(container.querySelector('.message-avatar')).not.toBeNull();
  });

  it('goes on without the two, and still says what happened to this part', () => {
    const { container, rerender } = render(<AgentMessage name="Ada" continued>The claim stands.</AgentMessage>);
    expect(screen.getByText('The claim stands.')).toBeInTheDocument();
    expect(screen.queryByText('Ada')).toBeNull();
    expect(container.querySelector('.message-avatar, .assistant-header')).toBeNull();
    rerender(<AgentMessage name="Ada" continued tags={<span>stopped</span>}>The claim</AgentMessage>);
    expect(screen.getByText('stopped')).toBeInTheDocument();
    expect(screen.queryByText('Ada')).toBeNull();
  });
});
