# Robot Orchestra

A CS334 Robots and Arts project. A conductor waves a wand with two motion-capture
markers, and up to three CoDrone EDU drones and a Gita perform music made from
their own sounds, the drones flying in a mocap-guided formation. This dashboard
runs the show: it reads the wand, composes the music, and controls every robot.
(Reachy Mini still has its controls here, but is no longer part of the piece.)

## Run it

```bash
./run.sh
```

That installs anything missing, builds the page, and opens it in your browser.
It works with no hardware: a simulated conductor, Gita, Reachy and drones let you
rehearse anywhere. It needs [uv](https://docs.astral.sh/uv/) and Node.

| Command | What it does |
| --- | --- |
| `./run.sh` | Start and open the dashboard |
| `./run.sh --port 9000` | Use a specific port |
| `./run.sh --no-browser` | Start without opening a browser |
| `./run.sh --test` | Run the tests |

Press **Turn sound on** first, because browsers only allow sound after a click.
**Space** stops everything, from any page.

## How the wand becomes music

The mapping is one short function, `conduct()` in
[`orchestra/conductor/score.py`](orchestra/conductor/score.py). Change that file
to change the piece.

| Gesture | Effect |
| --- | --- |
| Beat rate | Tempo |
| Size of the beat | Loudness and busyness |
| Wand left or right | Which section leads: the drones on the left, Gita on the right |
| Wand high or low | Register, up to an octave either way |
| Flowing or short strokes | Long or short notes |
| First two beats | The orchestra enters |
| Stop beating | It holds briefly, then releases |

Twisting the wand does nothing, and cannot: rotation around the line through two
markers leaves both where they are.

## Spells: two casters and a camera

The **Spells** tab is the casters' screen (press **Full screen** for a TV or
projector). The **1 player / 2 players** switch at the top picks the game: with
1 player, Caster I plays alone (Leviosa and the hoops need only them, and with
mocap wands they use whichever wand they last waved). A webcam watches two casters; each holds a wand, a plain straight
stick. The page finds each stick in the picture, follows its tip, and when a
caster draws a shape in the air and holds still, reads the shape. Spells cast
by both casters within a few seconds of each other combine. The drones do not
move yet: each result says what the drone *will* do.

- **Leviosa** (both twirl) wakes the drone.
- **Horizontal line** (+10 mana), **vertical line** (+10), **triangle** (+20)
  and **circle** (+40) gather mana. Two different spells together are a duet
  (×1.25), the same spell a harmony (×1.5), and the same spell finished within
  0.75 s of each other is in sync (×2). Mana stops at 100.
- With 100 mana, both casters draw the **square** (hoop 1), then the
  **heart** (hoop 2), then the **star** (hoop 3).

**Reachy explains the game.** Pressing Start has Reachy Mini say a short
tutorial through its own speaker (about 25-30 s: Leviosa, the spells, mana,
the hoops), its head moving as it talks. The speech is made on this laptop by
Kokoro (an open-weight text-to-speech model, voice `af_heart`; fetch its model
once with `.venv/bin/python scripts/get_kokoro.py`, or macOS's `say` is used)
and kept in `.orchestra/speech`; Reachy's daemon plays it (the
Spells page starts the real robot's daemon when it opens, if none is running).
With no Reachy, the laptop's speakers say it. A Skip button on the glass stops
it, and Settings can turn it off. The words are `TUTORIAL` in
`orchestra/robots/speech.py`.

**Timed rounds.** The Spells page opens on a start screen: pick 1 or 2
players and press **Start** (or **Free play** to cast without the clock;
cancelling or closing a round comes back here). The 2:00 clock starts at the
first Leviosa, and the webcam takes the casters' photo at that moment (with
mocap wands the camera opens when Start is pressed, with a small preview so
everyone gets in the picture). Each hoop flown before time is up (square,
heart, star, then round again) scores a point. When time is up the score and
photo go on the **Leaderboard** page (kept by the server in
`.orchestra/leaderboard/`; hover an entry to remove a test round). The round
length and points per hoop are `ROUND` in `frontend/src/spells/spellbook.ts`.

**The drone.** With the drone on (the start screen, or Settings), one real
drone flies the game. The Spells page connects the real drones (USB
controllers) by itself, and keeps trying while none is plugged in; it never
flies the simulator.
- Leviosa takes off the first ready drone, which climbs to hover at 1.2 m.
- Each spell flies the motion the spellbook names for it. A spell cast alone
  flies its own small motion, two cast together fly their pair, and with
  1 player a spell flies the pair of two of it (the table's diagonal).
- A goal spell flies the drone out 1.2 m, away from the casters, and back:
  through a hoop placed there.
- The end of a round (after the motion under way), New game, or Cancel round
  lands it. Nothing else does: if the mocap cannot see the drone (it never saw
  it rise, or loses it), it hovers on its own and the spells wait until it is
  seen again. STOP ALL still lands everything.

If Motive loses a drone's rigid body (too few of its markers in view for it to
solve), the drone is followed by its markers that are still seen, loose, so it
is still steered; a spell it was flying while out of sight for over 3 s is
dropped, and the next one cast flies once it is seen again.

A drone that is a rigid body in Motive is followed by that rigid body: it is
the one (not a wand) that rises when the drone takes off, or the one chosen in
the Spells page's Settings > Drone. The hoops can be rigid bodies too (Settings
> Drone, one per hoop or one for all three): a goal spell then flies the drone
from its side of the hoop straight through the middle (found from the hoop's
markers, so put them round its ring) and back. With no hoop set it flies the
straight pass. When the drone is back from a hoop, Gita does a little spin (one
turn on the spot, in whatever mode it is in; not while stopped). Settings >
Drone can turn that off.

The circle spells loop the loop (a vertical circle in the air, facing the
casters) rather than flip: the CoDrone refused every flip asked of it on
2026-11-28, needing half its throttle just to hover, with its battery reading
under 40% moments after takeoff. A loop is flown by the controller like any
other path. The Spells page shows each drone's battery at all times (as last
heard: its radio often goes quiet in flight).

**Recording a round.** Start also starts the flight recorder (unless a
recording is already going), and it stops once the round is over and the drone
is down. Besides every mocap frame and the dashboard's whole state 25 times a
second, the recording keeps the Spells page's own state (its wands, each
stroke's 3D points and what it read as, outcomes, game and round) and the
drone's spell motion (where it was meant to be, pace). Read one with
`.venv/bin/python scripts/analyze_log.py` (the newest session), which adds a
Spells section and a timeline. The Dance Studio
and Kitchen are read with their known up axes (Y and Z).

The paths are in `orchestra/robots/spellflight.py`, flown by the mocap flight
controller that Height mode uses. They keep 0.6 m from the casters' wands (or
no nearer than a caster already stands) and
clear of Gita and the other drones, and are flown smaller or skipped when they
would not fit; the page says which. Flips need the usual flip height, and clear
air where they come down. Real drones need the mocap scene captured on Setup. A
low power limit makes the motions slower, with the same shape.

The **Spellbook** view shows how to draw every shape, what each pair of
spells makes, and how mana adds up. Change the spells, combinations and
numbers in `frontend/src/spells/spellbook.ts`.

With **Motion capture** (the default wand source), each wand is a Motive rigid
body. A rigid body whose markers lie roughly in a line is a wand, whatever its
Streaming ID (`orchestra/mocap/bodies.py` judges each body's shape from the
markers Motive labels with it, so **Labeled Markers** must be streamed). Bodies
whose markers spread out, like drones and robots, are never taken for wands.
With no labeled markers, a rigid body counts as a wand once it is waved.
Settings > Wands lists every rigid body and its shape, and can still set a
caster's wand by ID.

How the camera finds a wand (`frontend/src/spells/vision/`): it looks for
thin, straight bars that are darker or lighter than both their sides (an
edge, like a sleeve against a wall, is not), and ignores lines that belong to
the room. Each caster's side of the picture can hold several stick-like
things at once (a wand, but also a lanyard, a shirt stripe, a strap), and each
is followed on its own. The caster's **wand is the one that has been waved**:
moved briskly and across most of its own length, which a swinging lanyard or a
swaying body does not do. Drawing a recognisable spell counts as waving too. Until a
stick has been waved, the caster has no wand in view, and nothing is drawn or
cast for them; so casters raise the wand and give it a quick wave. A stroke
only casts if the wand was seen through most of it without jumping.

Caster 1 is the left of the (mirrored) picture, Caster 2 the right. With
**Stick + body** in Settings, MediaPipe body tracking also finds each person,
so a wand must start at their hand; it needs
`frontend/public/assets/vision/pose_landmarker_full.task` (or an internet
connection). With no camera, draw on the picture with the mouse.

Settings has **Show what the wand finder sees**: yellow dots are thin bars,
cyan lines are stick candidates, dashed lines are sticks being followed that
have not been waved.

To tune it for a room, record what the camera sees: Settings > **Record a 20 s
test clip** saves a video to Downloads. Then

```bash
cd frontend
npm run clip -- ~/Downloads/wand-clip-<time>.webm
```

replays it through the same wand finder (stick-only mode), prints every
stroke and what it read as, how often each caster's wand switched to a
different stick, and writes `<clip>-tracked.mp4` showing what was tracked. It
needs ffmpeg (`brew install ffmpeg`).

`cd frontend && npm test` checks the shape reader, the game rules and the wand
finder on a synthetic camera feed; `npm run test:vision` runs all ten feeds,
including rooms with stripes, lanyards and fingers, wands lowered out of
sight, and casters with empty hands. None of this has been tried with a real
camera yet.

## Your sounds

The music is made only from the drones' and Gita's own recordings. To cut new
recordings (videos are fine) into playable pieces:

```bash
uv run python scripts/import_clips.py "~/Downloads/CS 334"
```

The folder needs `Drone Sounds/` and `Gita Sounds/` inside; anything else, such
as Reachy's clips, is ignored. Raw, the drone clips are mostly rotor hiss and
Gita's are dull thuds, so the script rebuilds them into an instrument kit in
`sounds/drones/` and `sounds/gita/`: each clip is noise-gated from its own quiet
moments, and the rotor's and motor's measured harmonics are resynthesised into
clean, in-tune tones that keep the robot's timbre.

| Section | Instruments, all made from its clips |
| --- | --- |
| Drones | pad (A3), lead and pluck (A4), bell (A5), hats, an air bed |
| Gita | kick (with a pitch drop), clap, tick, bass (A2, with a sub), a motor bed |

The composer arranges them in chords (Am - F - C - G in the default A minor),
and how fast you conduct picks the feel, at the same tempos that change the
drones' dances: under about 85 bpm it is ambient (swelling pads, long plucks,
the beds), in the middle a groove (kick and clap, off-beat hats, arpeggios), and
above about 125 bpm it drives (four on the floor, sixteenth hats, pumping bass).
Notes go through a hall reverb in the browser. You can also drop plain
recordings onto the **Sounds** page; they are sorted into:

- **Hit**: short sounds, played as rhythm
- **Tone**: pitched sounds, retuned into melody and bass
- **Texture**: long sounds, held underneath

Until a section has recordings it uses the synthesised stand-ins in
`sounds/_placeholder/`. They are not recordings of the robots.

The composer writes in four-bar phrases: a melody that leans the way the wand
has been moving, with each part keeping one sound for the phrase. How fast you
beat is its own dial: slow is spacious (beds and long rotor tones), fast drives
(busier hits, Gita's pulse on every beat). The drones lead from the left, Gita
anchors from the right, and moving the wand across shifts the balance.

## Getting the real hardware connected

The **Setup** page checks most of this for you.

### Motion capture

1. Join the `SRC` Wi-Fi. Your static IP is tied to one MAC address, so in the
   network's details set **Private Wi-Fi Address** to **Off**, and make sure that
   is the address staff registered.
2. In Motive's streaming settings turn on **Labeled Markers** and **Unlabeled
   Markers**. Two markers cannot form a rigid body, since Motive needs three, so
   the wand arrives as raw markers. VRPN carries only rigid bodies, so it cannot
   be used.
3. On **Setup**, choose the room and connect. If no frames arrive, try Unicast
   here and in Motive, since multicast is often filtered on Wi-Fi.
4. Stand where you will conduct and press **Calibrate**.

Rooms with Motive Tracker licenses are unconfirmed for marker streaming. Dance
Studio and Field & Construction have Unlimited licenses.

### Reachy

Plug it in over USB and press **Use USB robot**. The dashboard runs its own daemon
on port 8100, since 8000 is a common default for other servers. It also finds the
Reachy Mini Control desktop app's daemon on port 8000.

### Gita

Control needs [safety training and crew membership](https://github.com/robots-and-arts/gita-mini-onboarding),
and the laptop must be on `EE-IoT`. No Docker or ROS is needed on the laptop: the
dashboard speaks ROS 2's network protocol directly.

The robot's interface is wired in and confirmed against the course's live Gita.
Under the robot's namespace `/gita_<id>` (id 1 is Packard, 3 is Rosie; a `/gita_2` has also been seen on the network):

| Topic | What it does |
| --- | --- |
| `/gita_1/twist_cmd` | Drive velocity |
| `/gita_1/standing_cmd` | Stand / sit |
| `/gita_1/pairing_cmd` | Pair / unpair |

On the **Perform** page, switch Gita's link to **Real robot**, then choose a mode.
The dashboard confirms it is reaching the robot by showing the matched listener
count. The boolean polarity of stand and pair is inferred from the topic names,
so watch the robot the first time and swap it in `orchestra/robots/gita.py` if a
button does the opposite. If you ever use a different robot or setup, **Scan for
ROS topics** on **Setup** rediscovers the interface, and
[`scripts/gita_probe.sh`](scripts/gita_probe.sh), run on the robodorm computer,
captures it in full.

### Drones

The SRC's CoDrone EDU drones are flown through their controllers, so no Wi-Fi is
involved: each controller plugs into the laptop with its red USB cable (use the
USB-A to USB-C adapter on the drone cart if needed). See the
[CoDrone onboarding notes](https://github.com/robots-and-arts/codrone-onboarding)
for batteries and pairing.

1. Put a charged battery in each drone, turn it on, and plug in its controller.
   Up to three are used; with more plugged in, the first three ports are taken.
2. On the **Perform** page, switch Drones to **Real drones**. Each drone and its
   controller light up red, blue or orange to match its row on the dashboard.
   **Beep** tells you which drone is which.
3. Set them out in a row, at least 1 m apart, **facing away from the
   conductor**, so the conductor's right is every drone's right.
4. **Take off**, then choose **Teleop** or **Wand**.

The **All robots** panel at the top switches Gita and the drones together:
Simulators or Real robots, and Off, Teleop or Wand.

In Wand, starting to conduct flies every landed drone (real ones a couple of
seconds apart, so each is matched to its markers), and 8 s without conducting
lands them. Untick **Take off when I start conducting** to fly them by hand.

What the wand then does is set by **Height / Dances** on the Drones panel:

- **Height** (the default): the drones hold their spots, and your wand's
  up-and-down range sets their height. Over the last few seconds, the bottom of
  your motion maps to **Lowest** and the top to **Highest** (sliders on the
  Drones panel, anywhere from 0.2 m to 1.8 m), so even a small wave sweeps them
  through the whole band; a held wand sits them mid-band. Height is steered
  straight from the mocap in either style, with no heading test and no beat
  needed; a drone the mocap cannot see follows the wand's rise and fall instead.
  A wave faster than the drones can climb is followed smoothly but with a
  smaller swing, so raise the power limit for livelier height.
- **Dances**: the tempo picks a dance (carousel, weave or helix), flown at the
  wand tip's height. The air above any parked drone is kept clear, and the
  wand's ends are checked as you wave (the end in your hand moves least).

| Wand style | What the drones do |
| --- | --- |
| Dance | The same three dances flown open-loop, without the mocap |
| Follow | The formation follows the wand: up/down climbs, side to side slides, out/in flies forward and back |

| Perform (default) | Mocap-guided formation: slow tempo circles (carousel), medium crosses over in a figure-eight (weave), fast spirals (helix) |

**Perform** flies each drone to a place in a formation using the mocap, and
keeps them apart. Before the first flight:

1. With the drones on the floor, Gita in place and the wand in view (waving
   it is best), press **Find robots** on the Drones panel. It sorts the marker
   cloud into drones, Gita, the wand and clutter, and from then on tracks each.
   The Stage shows them as their scans; unmatched drones are grey.
2. Choose **Perform**, then **Take off all**. Real drones lift off one at a
   time, and each is matched to the cluster of markers that rose.
3. Each drone takes a short heading test, one at a time: a nudge forward,
   sideways and up, which measures its heading and checks every stick's
   direction (a reversed one is corrected and noted on its row).

It keeps drones at least 0.55 m apart, 0.8 m from Gita unless well above it,
and 1 m from the wand; lands a drone that loses tracking for 2.5 s, leaves the
fenced area, comes within 0.3 m of another, or keeps missing its place (the sign
of a wrong heading); and refuses to take off from inside those spacings. All of
this is tested in simulation only, so far: watch the first real flight closely.

A flourish twirls each flying drone in turn (in Perform, they pop up instead). Teleop has two sticks (climb/turn
and move) or the keys <kbd>I</kbd><kbd>J</kbd><kbd>K</kbd><kbd>L</kbd> to move,
<kbd>U</kbd><kbd>O</kbd> to turn and <kbd>R</kbd><kbd>F</kbd> to climb, which
leave Gita's keys free. Teleop can fly all drones or just one.

The stick directions follow the `codrone_edu` library (+roll right, +pitch
forward, +yaw left, +throttle up) and have only been checked in the simulator,
so watch the first real flight and swap a sign in `orchestra/robots/drones.py`
if a drone goes the wrong way.

### Switching Wi-Fi from the dashboard

The **Network** panel on **Setup** lists every network interface, scans for
Wi-Fi, and joins a network without leaving the dashboard. Hidden networks like
`EE-IoT` do not appear in a scan, so type the name in. Joining briefly drops the
laptop's connection, including the one the robots are reached over, so the
failsafes stop any moving robot until it settles.

### One network, not two

One Wi-Fi radio joins one network at a time, so the laptop cannot be on `SRC`
and `EE-IoT` at once. The good news from the room: `EE-IoT` reaches the mocap
computers directly, so one connection does both Gita and mocap. Join `EE-IoT`,
point **Setup** at the room's Motive address, and you are set — ROS discovery
and the mocap stream both work over it. NatNet must be set to **Unicast** for
the stream to cross from the mocap subnet to EE-IoT; multicast does not route
between them.

To truly be on both networks at once, add a second interface — a USB Wi-Fi
adapter (join `SRC` on it, keep `EE-IoT` on the built-in Wi-Fi) or a USB
Ethernet adapter wired to `SRC` (staff must register its MAC address). A second
interface shows up in the Network panel, each joinable on its own.

## Recordings

Every session is recorded to `.orchestra/logs/` (the header shows **Rec**):
every mocap frame with all its markers, the dashboard's whole state 25 times a
second (wand, music, scene, and for each drone its state, height, sticks and
the exact powers sent), every command, notice and note. The newest 20 sessions
are kept. To see what happened in one:

```bash
uv run python scripts/analyze_log.py            # the newest session
uv run python scripts/analyze_log.py <file> --csv out.csv
```

## Safety

- All drive commands pass through one gate, `orchestra/robots/safety.py`, which
  limits speed and acceleration and stops the robot if commands cease for 0.3 s.
- Teleop is a deadman hold: let go and it stops.
- Wand control stops if the wand or the mocap stream is lost.
- Closing the last browser tab turns all control off.
- Drones hover when their sticks are released, a command goes stale, or the
  wand is lost. **STOP ALL lands them** rather than cutting their motors, since
  a drone with its motors off falls. **Kill motors** on the Drones panel cuts
  them at once, for emergencies. Closing the last tab lands them, takeoff is
  refused below 20% battery, and the power limit goes up to 100% (full stick), with a warning above 60%.
- **STOP ALL is software.** It relies on this laptop, the network and the robot's
  software all working, so stay within reach of the robot's physical controls.

## Layout

```
run.sh                  Start here
orchestra/
  conductor/score.py    wand -> music: the file to edit
  conductor/gesture.py  Beat detection and gesture analysis
  conductor/sequencer.py  The composer: patterns, harmony, timing
  conductor/sounds.py   Sound bank and pitch analysis
  mocap/natnet.py       OptiTrack NatNet client
  mocap/wand.py         Finds the wand in the marker cloud
  mocap/sim.py          Simulated conductor
  robots/safety.py      The drive gate
  robots/gita.py        Gita teleop, wand control, links
  robots/dds.py         ROS 2 without ROS. Read its header before changing it.
  robots/reachy.py      Reachy control and daemon
  robots/drones.py      CoDrone fleet: sticks, wand moves, USB links
  robots/formation.py   Mocap formation: patterns, heading test, keep-apart
  mocap/scene.py        Finds the drones, Gita and wand in the marker cloud
  engine.py             The main loop
  app.py                Web server and commands
frontend/src/           The dashboard page
frontend/src/spells/    Spells: shapes, game rules, camera wand tracking
scripts/
  gita_probe.sh         Run on the robodorm computer
  import_clips.py       Cut recordings into hits, tones and textures
  test_foxy_interop.sh  Proves the ROS 2 link against a real Foxy node
tests/                  ./run.sh --test
```

`scripts/test_foxy_interop.sh` needs Docker. Rerun it before changing
`robots/dds.py` or the `cyclonedds` version: a stock `cyclonedds` writer crashes
Foxy nodes, and that module exists to prevent it.
