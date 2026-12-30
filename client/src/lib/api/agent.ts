import { request as apiRequest } from './core';
import type {
  ChatImageRef,
  ChatRequest,
  ChatResponse,
  PlanStatusResponse,
} from './types';

export const agentApi = {
  // === Agent ===

  /**
   * Upload a media file (image for vision input, audio for audio input) to the
   * user's Home workspace (no ingestion). Returns a ref the chat stream carries
   * in `images[]` / `audio[]`.
   */
  async uploadChatMedia(file: File | Blob, filename?: string): Promise<ChatImageRef & { url: string }> {
    const form = new FormData();
    if (filename) form.append('file', file, filename);
    else form.append('file', file as File);
    const res = await apiRequest<{ doc_id: string; workspace_id: string; media_type: string; url: string }>(
      '/api/agent/chat/media',
      { method: 'POST', body: form },
    );
    return { workspace_id: res.workspace_id, doc_id: res.doc_id, media_type: res.media_type, url: res.url };
  },

  /** A picture from another site, once the reader has asked for it: a data URL, or the address
   *  of yet another site that the first one sends the request on to. */
  async outsidePicture(url: string): Promise<{ picture?: string; leads_to?: string }> {
    return apiRequest('/api/outside-picture', { method: 'POST', body: JSON.stringify({ url }) });
  },

  /** Back-compat alias for image callers (predates the media generalization). */
  async uploadChatImage(file: File): Promise<ChatImageRef & { url: string }> {
    return agentApi.uploadChatMedia(file);
  },

  async chat(request: ChatRequest): Promise<ChatResponse> {
    return apiRequest('/api/agent/chat', {
      method: 'POST',
      body: JSON.stringify(request),
    });
  },

  /** Request cooperative cancellation of a running plan. */
  async cancelPlan(planId: string, sessionId: string): Promise<{ cancel_requested: boolean }> {
    return apiRequest('/api/agent/plans/cancel', {
      method: 'POST',
      body: JSON.stringify({ plan_id: planId, session_id: sessionId }),
    });
  },

  /**
   * Read the Redis-tracked state of a plan, for reconciling persisted
   * `running` plans after a reload. Returns `{ found: false }` when the
   * state has expired (1h TTL) rather than throwing.
   */
  async getPlanStatus(planId: string, sessionId: string): Promise<PlanStatusResponse> {
    return apiRequest(
      `/api/agent/plans/${encodeURIComponent(planId)}/status?session_id=${encodeURIComponent(sessionId)}`,
    );
  },

  /** Cooperatively cancel a detached chat run (the Stop button when streaming).
   * `status` reports the post-cancel state — orphaned runs (driver process
   * died) are settled to "cancelled" immediately server-side. */
  async cancelChatRun(
    runId: string,
  ): Promise<{ run_id: string; cancel_requested: boolean; status?: string | null }> {
    return apiRequest(`/api/agent/chat/runs/${encodeURIComponent(runId)}/cancel`, {
      method: 'POST',
    });
  },

  /**
   * Steer a running turn: fold a message into the in-flight run. It's drained at
   * the next safe boundary (after a tool round, or instead of ending) and folded
   * in as a fresh user turn so the agent course-corrects without stopping.
   */
  async steerChatRun(
    runId: string,
    message: string,
    mode: 'queue' = 'queue',
  ): Promise<{ run_id: string; steer_accepted: boolean }> {
    return apiRequest(`/api/agent/chat/runs/${encodeURIComponent(runId)}/steer`, {
      method: 'POST',
      body: JSON.stringify({ message, mode }),
    });
  },
};
