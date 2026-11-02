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

class Audio {
  enabled = false;
  private context: AudioContext | null = null;
  private sections: Record<string, GainNode> = {};
  private buffers = new Map<string, AudioBuffer>();
  private bytes = new Map<string, Promise<ArrayBuffer>>();
  private samples: Sample[] = [];
  private clockGap: number | null = null;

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
      output.connect(limiter).connect(context.destination);
      for (const section of ["reachy", "gita"]) {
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
    this.voice(buffer, when, note.g, note.r, note.p, note.l, this.sections[note.sec]);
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
  ) {
    const context = this.context!;
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.playbackRate.value = rate;
    const level = context.createGain();
    const panner = context.createStereoPanner();
    panner.pan.value = pan;
    source.connect(level).connect(panner).connect(destination);

    level.gain.setValueAtTime(gain, when);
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
