// The orchestra's sound output: a sampler driven by notes from the backend.
//
// The server stamps each note with when it should sound, on its own clock. The
// audio hardware has a different clock, so the gap between them is tracked and
// notes are scheduled on the audio clock, which is sample-accurate. That keeps
// rhythm tight even though messages arrive with jitter.

import type { Note, Sample } from "./types";

// Extra delay so a late message still lands on time.
const PLAYOUT_DELAY = 0.03;
// How quickly the clock estimate may rise, in seconds per update. Falling is
// immediate, because the smallest gap seen is the truest.
const CLOCK_RISE = 0.0002;
const REVERB_SECONDS = 2.6;

// A hall's tail: decaying noise, darker as it fades, slightly different in
// each ear so the room feels wide.
function hallImpulse(context: AudioContext): AudioBuffer {
  const length = Math.floor(REVERB_SECONDS * context.sampleRate);
  const buffer = context.createBuffer(2, length, context.sampleRate);
  for (let channel = 0; channel < 2; channel++) {
    const data = buffer.getChannelData(channel);
    let low = 0;
    for (let i = 0; i < length; i++) {
      const t = i / context.sampleRate;
      const noise = Math.random() * 2 - 1;
      // A one-pole low-pass that closes as the tail goes on.
      const dark = Math.min(0.95, 0.25 + t * 0.35);
      low = dark * low + (1 - dark) * noise;
      const early = t < 0.08 ? 0.6 * Math.exp(-t * 40) : 0;
      data[i] = (low * Math.exp(-t * 2.6) + early * noise) * (t < 0.012 ? t / 0.012 : 1);
    }
  }
  return buffer;
}

class Audio {
  enabled = false;
  private context: AudioContext | null = null;
  private sections: Record<string, GainNode> = {};
  private buffers = new Map<string, AudioBuffer>();
  private bytes = new Map<string, Promise<ArrayBuffer>>();
  private samples: Sample[] = [];
  private clockGap: number | null = null;
  private reverb: GainNode | null = null;

  // Browsers only allow sound after a click, so this must run from one.
  async enable() {
    if (!this.context) {
      const context = new AudioContext({ latencyHint: "interactive" });
      const output = context.createGain();
      // A limiter, so several loud robots at once cannot clip the speakers.
      const limiter = context.createDynamicsCompressor();
      limiter.threshold.value = -9;
      limiter.ratio.value = 12;
      limiter.attack.value = 0.003;
      limiter.release.value = 0.15;
      // A gentle cut above 7 kHz, so nothing in the mix turns harsh.
      const air = context.createBiquadFilter();
      air.type = "highshelf";
      air.frequency.value = 7000;
      air.gain.value = -4;
      output.connect(air).connect(limiter).connect(context.destination);
      // One shared hall; each note sends to it as much as its instrument wants.
      const convolver = context.createConvolver();
      convolver.buffer = hallImpulse(context);
      const send = context.createGain();
      send.gain.value = 0.9;
      send.connect(convolver).connect(output);
      this.reverb = send;
      for (const section of ["drones", "gita"]) {
        const gain = context.createGain();
        gain.connect(output);
        this.sections[section] = gain;
      }
      this.context = context;
    }
    await this.context.resume();
    this.enabled = true;
    this.load(this.samples);
  }

  disable() {
    this.enabled = false;
    void this.context?.suspend();
  }

  load(samples: Sample[]) {
    this.samples = samples;
    for (const sample of samples) {
      if (!this.bytes.has(sample.id)) {
        const url = `/sounds/${sample.id.split("/").map(encodeURIComponent).join("/")}`;
        this.bytes.set(sample.id, fetch(url).then((response) => response.arrayBuffer()));
      }
      if (this.context && !this.buffers.has(sample.id)) void this.decode(sample.id);
    }
  }

  private async decode(id: string) {
    const context = this.context;
    if (!context) return;
    const encoded = await this.bytes.get(id);
    if (!encoded) return;
    // decodeAudioData consumes its input, and the bytes may be needed again.
    this.buffers.set(id, await context.decodeAudioData(encoded.slice(0)));
  }

  sync(serverTime: number) {
    if (!this.context || !this.enabled) return;
    const gap = this.context.currentTime - serverTime;
    this.clockGap =
      this.clockGap === null ? gap : Math.min(this.clockGap + CLOCK_RISE, gap);
  }

  play(note: Note) {
    const context = this.context;
    const buffer = this.buffers.get(note.s);
    if (!this.enabled || !context || !buffer || this.clockGap === null) return;
    const when = Math.max(context.currentTime, note.at + this.clockGap + PLAYOUT_DELAY);
    this.voice(buffer, when, note.g, note.r, note.p, note.l, this.sections[note.sec], note.a ?? 0, note.w ?? 0);
  }

  async audition(sample: Sample) {
    if (!this.enabled) await this.enable();
    const context = this.context;
    if (!context) return;
    if (!this.buffers.has(sample.id)) await this.decode(sample.id);
    const buffer = this.buffers.get(sample.id);
    if (buffer) {
      this.voice(buffer, context.currentTime, sample.gain * 0.7, 1, 0, 0, this.sections[sample.section]);
    }
  }

  private voice(
    buffer: AudioBuffer,
    when: number,
    gain: number,
    rate: number,
    pan: number,
    length: number,
    destination: GainNode,
    attack = 0,
    wet = 0,
  ) {
    const context = this.context!;
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.playbackRate.value = rate;
    const level = context.createGain();
    const panner = context.createStereoPanner();
    panner.pan.value = pan;
    source.connect(level).connect(panner).connect(destination);
    if (wet > 0 && this.reverb) {
      const send = context.createGain();
      send.gain.value = wet;
      panner.connect(send).connect(this.reverb);
    }

    if (attack > 0) {
      // A swell, not a start: pads breathe in.
      level.gain.setValueAtTime(0, when);
      level.gain.linearRampToValueAtTime(gain, when + attack);
    } else {
      level.gain.setValueAtTime(gain, when);
    }
    if (length > 0) {
      // Fade rather than cut: stopping a sample dead makes an audible click.
      level.gain.setTargetAtTime(0, when + length, Math.max(0.015, length * 0.15));
      source.start(when);
      source.stop(when + length + Math.max(0.15, length));
    } else {
      source.start(when);
    }
  }
}

export const audio = new Audio();
