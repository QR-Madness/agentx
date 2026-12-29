import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AudioRecorder } from './audioRecorder';

/** A microphone that is open once `grant` is called, as after the question of the browser. */
let grant: () => Promise<void>;
let refuse: () => Promise<void>;
let open: Set<object>;

beforeEach(() => {
  open = new Set();
  const node = () => ({ connect: () => {}, disconnect: () => {}, gain: { value: 1 }, onaudioprocess: null });
  vi.stubGlobal('AudioContext', class {
    sampleRate = 48000; destination = {};
    resume = async () => {}; close = async () => {};
    createMediaStreamSource = node; createScriptProcessor = node; createGain = node;
  });
  const settled = () => new Promise<void>((resolve) => { setTimeout(resolve, 5); });
  const getUserMedia = () => new Promise((resolve, reject) => {
    grant = () => {
      const track = { stop: () => { open.delete(track); } };
      open.add(track);
      resolve({ getTracks: () => [track] });
      return settled();
    };
    refuse = () => { reject(Object.assign(new Error('no'), { name: 'NotAllowedError' })); return settled(); };
  });
  vi.stubGlobal('navigator', { mediaDevices: { getUserMedia } });
});
afterEach(() => { vi.unstubAllGlobals(); });

describe('AudioRecorder', () => {
  it('records from the time the microphone is open until it is stopped', async () => {
    const recorder = new AudioRecorder();
    const started = recorder.start();
    await grant();
    await started;
    expect([recorder.state, open.size]).toEqual(['recording', 1]);
    await recorder.stop();
    expect([recorder.state, open.size]).toEqual(['idle', 0]);
  });

  it.each([
    ['stopped', (recorder: AudioRecorder) => { void recorder.stop(); }],
    ['cancelled', (recorder: AudioRecorder) => { recorder.cancel(); }],
  ])('opens no microphone when it was %s before that', async (_, end) => {
    const recorder = new AudioRecorder();
    const started = recorder.start();
    end(recorder);
    await grant();
    await started;
    expect([recorder.state, open.size]).toEqual(['idle', 0]);
  });

  it('starts anew after a quick tap', async () => {
    const recorder = new AudioRecorder();
    const first = recorder.start();
    const grantFirst = grant;
    void recorder.stop();
    const second = recorder.start();
    await grantFirst();
    expect(open.size).toBe(0);
    await grant();
    await Promise.all([first, second]);
    expect([recorder.state, open.size]).toEqual(['recording', 1]);
  });

  it('says that access was denied, unless nobody waits for it any more', async () => {
    const recorder = new AudioRecorder();
    const told = async (meanwhile: () => void) => {
      const started = recorder.start().then(() => 'nothing', (err: Error) => err.message);
      meanwhile();
      await refuse();
      return started;
    };
    expect(await told(() => {})).toBe('Microphone access was denied.');
    expect(await told(() => { void recorder.stop(); })).toBe('Microphone access was denied.');  // let go to answer
    expect(await told(() => { recorder.cancel(); })).toBe('nothing');
    expect(await told(() => {})).toBe('Microphone access was denied.');  // that was another time
  });

  it('closes the microphone when it cannot record from it', async () => {
    vi.stubGlobal('AudioContext', class { constructor() { throw new Error('too many'); } });
    const started = new AudioRecorder().start().catch((err: Error) => err.message);
    await grant();
    expect([await started, open.size]).toEqual(['Could not start recording.', 0]);
  });
});
