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
  private listeners = new Set<() => void>();
  private context: AudioContext | null = null;
  private sections: Record<string, GainNode> = {};
  private buffers = new Map<string, AudioBuffer>();
  private bytes = new Map<string, Promise<ArrayBuffer>>();
  private samples: Sample[] = [];
  private clockGap: number | null = null;
  private reverb: GainNode | null = null;
  private output: GainNode | null = null;
  private hushed = false;

  // Browsers only allow sound after a click, so this must run from one.
  async enable() {
    if (!this.context) {
      const context = new AudioContext({ latencyHint: "interactive" });
      const output = context.createGain();
      // A gentle glue: a soft, slow compressor evens the mix out without the
      // pumping a hard limiter gave...
      const glue = context.createDynamicsCompressor();
      glue.threshold.value = -20;
      glue.knee.value = 12;
      glue.ratio.value = 2.5;
      glue.attack.value = 0.03;
      glue.release.value = 0.4;
      // ...and a limiter after it, only for the rare peak, so nothing clips.
      const limiter = context.createDynamicsCompressor();
      limiter.threshold.value = -3;
      limiter.ratio.value = 20;
      limiter.attack.value = 0.002;
      limiter.release.value = 0.25;
      // Warm, not bright: the highs rolled gently off.
      const air = context.createBiquadFilter();
      air.type = "highshelf";
      air.frequency.value = 5000;
      air.gain.value = -6;
      const warmth = context.createBiquadFilter();
      warmth.type = "lowpass";
      warmth.frequency.value = 11000;
      warmth.Q.value = 0.5;
      output.connect(air).connect(warmth).connect(glue).connect(limiter).connect(context.destination);
      // One shared hall; each note sends to it as much as its instrument wants.
      const convolver = context.createConvolver();
      convolver.buffer = hallImpulse(context);
      const send = context.createGain();
      send.gain.value = 0.9;
      send.connect(convolver).connect(output);
      this.reverb = send;
      this.output = output;
      if (this.hushed) output.gain.value = 0;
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
    this.changed();
  }

  disable() {
    this.enabled = false;
    void this.context?.suspend();
    this.changed();
  }

  // While Reachy explains the game (the Spells page's tutorial) the server
  // sends no music; this quickly fades out what it had already sent (a pad
  // rings on for a bar), so nothing is heard under the voice. Lifted at once:
  // the server's music fades itself back in.
  hush(on: boolean) {
    if (on === this.hushed) return;
    this.hushed = on;
    const gain = this.output?.gain;
    if (!gain || !this.context) return;
    const now = this.context.currentTime;
    gain.cancelScheduledValues(now);
    gain.setValueAtTime(gain.value, now);
    gain.setTargetAtTime(on ? 0 : 1, now, on ? 0.12 : 0.02);
  }

  // Told whenever the sound is turned on or off, from anywhere (the top bar's
  // button, or the Spells page's Start).
  subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  private changed() {
    for (const listener of this.listeners) listener();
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
    // Heard on time: the device's own output latency taken off (the composer
    // already aims its beats a little ahead of the conductor's strokes).
    const device = (context as AudioContext & { outputLatency?: number }).outputLatency || context.baseLatency || 0;
    const when = Math.max(context.currentTime, note.at + this.clockGap + PLAYOUT_DELAY - Math.min(0.08, device));
    this.voice(buffer, when, note.g, note.r, note.p, note.l, this.sections[note.sec], note.a ?? 0, note.w ?? 0,
      note.f ?? 0, note.rl ?? 0, note.hp ?? 0);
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
    lowpass = 0,
    release = 0,
    highpass = 0,
  ) {
    const context = this.context!;
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.playbackRate.value = rate;
    const level = context.createGain();
    const panner = context.createStereoPanner();
    panner.pan.value = pan;
    // Each instrument softened above its own frequency (warmth), and thinned
    // below its own where only its breath is wanted.
    let head: AudioNode = source;
    if (lowpass > 0) {
      const soften = context.createBiquadFilter();
      soften.type = "lowpass";
      soften.frequency.value = lowpass;
      soften.Q.value = 0.6;
      head = head.connect(soften);
    }
    if (highpass > 0) {
      const thin = context.createBiquadFilter();
      thin.type = "highpass";
      thin.frequency.value = highpass;
      thin.Q.value = 0.6;
      head = head.connect(thin);
    }
    head.connect(level);
    level.connect(panner).connect(destination);
    if (wet > 0 && this.reverb) {
      const send = context.createGain();
      send.gain.value = wet;
      panner.connect(send).connect(this.reverb);
    }

    // A swell, not a start: pads breathe in, and even a pluck begins with a
    // few milliseconds of fade, so nothing clicks.
    const rise = Math.max(0.004, attack);
    level.gain.setValueAtTime(0, when);
    level.gain.linearRampToValueAtTime(gain, when + rise);
    if (length > 0) {
      // A soft tail rather than a cut: notes melt into the reverb. When the
      // composer gives one, its own (short enough that chords never smear).
      const tail = release > 0 ? release / 3 : Math.max(0.08, length * 0.35);
      level.gain.setTargetAtTime(0, when + Math.max(length, rise), tail);
      source.start(when);
      source.stop(when + length + tail * 5);
    } else {
      source.start(when);
    }
  }
}

export const audio = new Audio();
