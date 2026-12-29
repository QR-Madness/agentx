/** What is said when talking ends, on the real recorder: the browser's part is a stand-in. */

import { act, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const transcribe = vi.hoisted(() => vi.fn());
vi.mock('../lib/api', async (original) => ({ ...(await original<object>()), api: { transcribe } }));
import { useDictation } from './useDictation';

/** What the browser waits for: each question about the microphone, to be allowed or refused. */
let questions: { allow: () => void; refuse: () => void }[];
let speak: () => void;
let open: number;

beforeEach(() => {
  questions = [];
  open = 0;
  const node = () => ({ connect: () => {}, disconnect: () => {}, gain: { value: 1 } });
  vi.stubGlobal('AudioContext', class {
    sampleRate = 48000; destination = {};
    resume = async () => {}; close = async () => {};
    createMediaStreamSource = node; createGain = node;
    createScriptProcessor = () => {
      const processor = { ...node(), onaudioprocess: (_: object) => {} };
      speak = () => processor.onaudioprocess({ inputBuffer: { getChannelData: () => new Float32Array(4096) } });
      return processor;
    };
  });
  vi.stubGlobal('navigator', { mediaDevices: { getUserMedia: () => new Promise((resolve, reject) => {
    questions.push({
      allow: () => { open += 1; resolve({ getTracks: () => [{ stop: () => { open -= 1; } }] }); },
      refuse: () => { reject(Object.assign(new Error('no'), { name: 'NotAllowedError' })); },
    });
  }) } });
  transcribe.mockReset().mockResolvedValue({ text: ' Which came first? ' });
});
afterEach(() => { vi.unstubAllGlobals(); });

const DENIED = 'Microphone access was denied.';
const step = (what: () => void) => act(async () => { what(); await new Promise((resolve) => { setTimeout(resolve, 10); }); });
function talk() {
  const heard = vi.fn();
  const { result } = renderHook(() => useDictation({ onTranscript: heard }));
  const start = () => step(() => { void result.current.start(); });
  const stop = () => step(() => { void result.current.stopAndTranscribe(); });
  return { heard, start, stop, now: () => [result.current.state, result.current.error] };
}

describe('useDictation', () => {
  it('writes down what was said', async () => {
    const { heard, start, stop, now } = talk();
    await start();
    await step(() => questions[0].allow());
    expect([...now(), open]).toEqual(['recording', null, 1]);
    speak();
    await stop();
    expect([...now(), open]).toEqual(['idle', null, 0]);
    expect(heard).toHaveBeenCalledExactlyOnceWith('Which came first?');
  });

  it('is ended once, also when the time was up before it was let go', async () => {
    const { heard, start, stop, now } = talk();
    let written = (_: object) => {};
    transcribe.mockReturnValue(new Promise((resolve) => { written = resolve; }));
    await start();
    await step(() => questions[0].allow());
    speak();
    await stop();
    await stop();
    expect(now()).toEqual(['transcribing', null]);
    await start();  // the next one waits until this one is written down
    expect(questions).toHaveLength(1);
    await step(() => written({ text: 'Which?' }));
    await stop();
    expect(now()).toEqual(['idle', null]);
    expect(heard).toHaveBeenCalledTimes(1);
  });

  it('says that the microphone was refused, also when it was let go to answer the browser', async () => {
    const { start, stop, now } = talk();
    await start();
    await step(() => questions[0].refuse());
    expect(now()).toEqual(['idle', DENIED]);
    await start();
    await stop();
    expect(now()).toEqual(['idle', 'The microphone was not open yet. Try again.']);
    await step(() => questions[1].refuse());
    expect(now()).toEqual(['idle', DENIED]);
  });

  it('says nothing about a try when the next one is under way', async () => {
    const { heard, start, stop, now } = talk();
    await start();
    await stop();
    await start();
    await step(() => questions[0].refuse());
    expect(now()).toEqual(['recording', null]);
    await step(() => questions[1].allow());
    speak();
    await stop();
    expect(now()).toEqual(['idle', null]);
    expect(heard).toHaveBeenCalledTimes(1);
  });

  it('says when nothing was heard', async () => {
    const { start, stop, now } = talk();
    await start();
    await step(() => questions[0].allow());
    await stop();
    expect(now()[1]).toContain('No audio was captured');
    expect(transcribe).not.toHaveBeenCalled();
  });
});
