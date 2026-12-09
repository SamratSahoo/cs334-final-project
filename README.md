# Timeless

A CS334 Robots and Arts project. Timeless is a spellcasting game for one or two
players. Each caster holds a wand and draws spells in the air. A CoDrone EDU
drone flies what they cast, and with enough mana it flies through hoops for
points. Reachy Mini explains the game at the start, and Gita does a little spin
after every hoop. Rounds last two minutes, and each score goes on a leaderboard
with a photo of the casters.

## Run it

```bash
./run.sh
```

That installs anything missing, builds the page, and opens it in your browser.
Open the **Spells** tab to play (press **Full screen** for a TV or projector).
It needs [uv](https://docs.astral.sh/uv/) and Node.

| Command | What it does |
| --- | --- |
| `./run.sh` | Start and open the game |
| `./run.sh --port 9000` | Use a specific port |
| `./run.sh --no-browser` | Start without opening a browser |
| `./run.sh --test` | Run the server's tests |

The Spells page uses the real robots only, never a simulator. It connects the
drone, Gita and Reachy by itself, and keeps trying while any of them is
missing. **Space** stops everything, from any page.

## How to play

The Spells page opens on a start screen. Pick **1 player** or **2 players**
and press **Start**, or **Free play** to cast without the clock. Cancelling or
closing a round comes back to this screen.

Draw a shape in the air, then hold still to cast it. Spells that both casters
cast within a few seconds of each other combine. With 1 player, Caster I plays
alone and does everything that needs both casters in a 2-player game.

| Spell | How to draw it | Mana | What the drone does |
| --- | --- | --- | --- |
| **Leviosa** | Both casters loop the wand round two or more times | | Takes off and hovers at 1.2 m |
| Horizontal line | One level swipe, either way | +10 | Moves left and right |
| Vertical line | One upright stroke, up or down | +10 | Moves up and down |
| Triangle | Three straight sides, back to the start | +20 | Flies a triangle |
| Circle | Once around, then hold still | +40 | Loops the loop |
| **Square**, **heart**, **star** | Cast in that order, each needing 100 mana | | Flies through hoop 1, 2, then 3 |

- **Leviosa** wakes the drone and starts the 2:00 clock. The webcam takes the
  casters' photo at the same moment.
- Two different spells cast together make a **duet** (×1.25 mana). The same
  spell cast together is a **harmony** (×1.5). If both casters finish the same
  spell within 0.75 s of each other, they are **in sync** (×2). Mana stops at
  100.
- Every pair of spells has its own drone move, such as Figure Eight, Barrel
  Roll or Double Loop. With 1 player, a spell flies the move for two of it.
- With full mana, the square, heart and star each fly the drone through a hoop.
  Each hoop flown before time is up scores a point, and after the star the
  order starts again from the square.

When time is up, the score and photo go on the **Leaderboard** page. The
**Spellbook** view shows how to draw every shape, what each pair of spells
makes, and how mana adds up. To change the spells, combinations, mana, round
length or points per hoop, edit `frontend/src/spells/spellbook.ts`.

### Reachy explains the game

When you press Start, Reachy Mini says a short tutorial through its own speaker
(about 25 to 30 s, covering Leviosa, the spells, mana and the hoops). Its head
moves as it talks. The speech is made on this laptop by Kokoro, an open-weight
text-to-speech model using the voice `af_heart`. Download its model once with
`.venv/bin/python scripts/get_kokoro.py`; without it, macOS's `say` is used.
The speech is kept in `.orchestra/speech`, and Reachy's daemon plays it. The
Spells page starts the real robot's daemon when it opens, if none is running.
With no Reachy, the laptop's speakers say it. The **Skip** button stops it, and
Settings can turn it off. The words are `TUTORIAL` in
`orchestra/robots/speech.py`.

Start also turns the sound on. The music stays quiet while Reachy speaks, then
fades in. Settings can turn this off.

### The leaderboard

The **Leaderboard** page shows every finished round with its score and photo.
The server keeps them in `.orchestra/leaderboard/`. Hover over an entry to
remove one test round, or press **Clear leaderboard** to delete every round
and photo. It asks you to confirm, and it cannot be undone.

## The drone

With the drone on (set on the start screen or in Settings), one real drone
plays the game.

- Leviosa takes off the first ready drone, which climbs to hover at 1.2 m.
- Each spell flies the motion the spellbook names for it. A spell cast alone
  flies its own small motion, and two spells cast together fly their pair.
- A goal spell (square, heart or star) flies the drone 1.2 m out, away from the
  casters, through a hoop placed there, and back. By default it also flips
  onward once it is past the hoop, if its battery is at 50% or more. Settings >
  Drone can turn the flip off or make it flip through the hoop itself.
- When the drone is back from a hoop, Gita does a little spin (one turn on the
  spot, not while stopped). Settings > Drone can turn that off.
- The drone lands at the end of a round (once the motion under way is done),
  on New game, or on Cancel round. Nothing else lands it. If the mocap cannot
  see the drone, because it never saw it rise or because it lost it, the drone
  hovers on its own and the spells wait until it is seen again. **STOP ALL**
  still lands everything.

A drone that is a rigid body in Motive is followed by that rigid body. That is
the body that rises when the drone takes off, or the one whose Streaming ID is
typed in Settings > Drone. If Motive loses the rigid body (too few of its
markers in view), the drone is followed by the markers still in view, so it
can still be steered. A spell it was flying while out of sight for over 3 s is
dropped, and the next spell cast flies once it is seen again.

The hoops can be rigid bodies too (Settings > Drone, one per hoop or one for
all three). A goal spell then flies the drone from its side of the hoop
straight through the middle and back. The middle is found from the hoop's
markers, so put them round its ring. With no hoop set, it flies a straight
pass.

The circle loops the loop rather than flipping. On 2026-11-28 the CoDrone
refused every flip asked of it, needing half its throttle just
to hover, with its battery reading under 40% moments after takeoff. The flight
controller flies a loop like any other path. The Spells page always shows each
drone's battery as last heard, because its radio often goes quiet in flight.

The paths are in `orchestra/robots/spellflight.py`, flown by the mocap flight
controller in `orchestra/robots/drones.py`. They keep 0.6 m from the casters'
wands (or no nearer than a caster already stands) and clear of Gita, and are
flown smaller or skipped when they would not fit; the page says which. Flips
need at least 1.1 m of height and clear air where they come down. A low power
limit makes the motions slower, with the same shape.

To try the drone without wands, open **Developer** > **Test flights**: click a
spell and the real drone flies it.

## The wands

Each wand is a plain straight stick, followed either by motion capture or by a
webcam (Settings > Wands).

### Motion capture (the default)

Each wand is a Motive rigid body. A rigid body whose markers lie roughly in a
line is a wand, whatever its Streaming ID. `orchestra/mocap/bodies.py` judges
each body's shape from the markers Motive labels with it, so **Labeled
Markers** must be streamed. Bodies whose markers spread out, like drones and
robots, are never taken for wands. With no labeled markers, a rigid body counts
as a wand once it is waved. Settings > Wands lists every rigid body and its
shape, and can still set a caster's wand by its Streaming ID. With mocap wands
the camera opens when Start is pressed, with a small preview so everyone gets
in the photo.

### Camera

The webcam watches the casters. Caster I is on the left of the (mirrored)
picture and Caster II on the right. How the camera finds a wand is in
`frontend/src/spells/vision/`. It looks for thin, straight bars that are darker
or lighter than both their sides (an edge, like a sleeve against a wall, does
not count), and ignores lines that belong to the room. Each caster's side of
the picture can hold several stick-like things at once, such as a wand, a
lanyard, a shirt stripe or a strap, and each is followed on its own.

The caster's **wand is the one that has been waved**: moved briskly and across
most of its own length, which a swinging lanyard or a swaying body does not do.
Drawing a recognisable spell counts as waving too. Until a stick has been
waved, the caster has no wand in view, and nothing is drawn or cast for them,
so casters should raise the wand and give it a quick wave. A stroke only casts
if the wand was seen through most of it without jumping.

With **Stick + body** in Settings, MediaPipe body tracking also finds each
person, so a wand must start at their hand. It needs
`frontend/public/assets/vision/pose_landmarker_full.task` (or an internet
connection). With no camera, draw on the picture with the mouse.

Settings has **Show what the wand finder sees**: yellow dots are thin bars,
cyan lines are stick candidates, and dashed lines are sticks being followed
that have not been waved.

To tune it for a room, record what the camera sees with Settings > **Record a
20 s test clip**, which saves a video to Downloads. Then run:

```bash
cd frontend
npm run clip -- ~/Downloads/wand-clip-<time>.webm
```

This replays the clip through the same wand finder (stick-only mode). It
prints every stroke and what it read as, and how often each caster's wand
switched to a different stick. It also writes `<clip>-tracked.mp4` showing what
was tracked. It needs ffmpeg (`brew install ffmpeg`).

## Recording a round

Start also starts the flight recorder (unless a recording is already going),
and it stops once the round is over and the drone is down. A recording keeps
every mocap frame, the dashboard's whole state 25 times a second, and the
Spells page's own state: its wands, each stroke's 3D points and what it read
as, outcomes, the game and the round. It also keeps the drone's spell motion
(where it was meant to be, and its pace). Recordings go to `.orchestra/logs/`,
and the newest 20 are kept. To read one:

```bash
uv run python scripts/analyze_log.py            # the newest session
uv run python scripts/analyze_log.py <file> --csv out.csv
```

It adds a Spells section and a timeline. The Dance Studio and Kitchen are read
with their known up axes (Y and Z).

## Getting the real hardware connected

The **Setup** page checks most of this for you.

### Motion capture

1. Join the `EE-IoT` Wi-Fi, which reaches both the mocap computers and Gita
   (see [One network](#one-network) below). To use `SRC` instead, set **Private
   Wi-Fi Address** to **Off** in the network's details, because your static IP
   is tied to the MAC address staff registered.
2. In Motive, make each wand, drone and hoop a rigid body, and turn on
   **Labeled Markers** in the streaming settings.
3. On **Setup**, choose the room and connect. If no frames arrive, set NatNet
   to **Unicast** here and in Motive, since multicast is often filtered on
   Wi-Fi and does not route from the mocap subnet to `EE-IoT`.
4. Real drones need the mocap scene captured on **Setup**.

Rooms with Motive Tracker licenses are unconfirmed for marker streaming. Dance
Studio and Field & Construction have Unlimited licenses.

### Reachy

Plug it in over USB. The Spells page starts its daemon on port 8100 (8000 is a
common default for other servers). It also finds the Reachy Mini Control
desktop app's daemon on port 8000.

### Gita

Control needs [safety training and crew membership](https://github.com/robots-and-arts/gita-mini-onboarding),
and the laptop must be on `EE-IoT`. No Docker or ROS is needed on the laptop:
the server speaks ROS 2's network protocol directly. The Spells page connects
the real Gita by itself. Gita is driven under its namespace `/gita_<id>` (id 1
is Packard, 3 is Rosie), through `/gita_<id>/twist_cmd`. If you use a different
robot or setup, **Scan for ROS topics** on **Setup** rediscovers the interface,
and [`scripts/gita_probe.sh`](scripts/gita_probe.sh), run on the robodorm
computer, captures it in full.

### Drones

The SRC's CoDrone EDU drones are flown through their controllers, so no Wi-Fi is
involved. Each controller plugs into the laptop with its red USB cable (use the
USB-A to USB-C adapter on the drone cart if needed). See the
[CoDrone onboarding notes](https://github.com/robots-and-arts/codrone-onboarding)
for batteries and pairing.

Put a charged battery in the drone, turn it on, and plug in its controller. The
Spells page connects it by itself and keeps trying while none is plugged in.
Takeoff is refused below 20% battery.

### Switching Wi-Fi from the dashboard

The **Network** panel on **Setup** lists every network interface, scans for
Wi-Fi, and joins a network without leaving the dashboard. Hidden networks like
`EE-IoT` do not appear in a scan, so type the name in. Joining briefly drops the
laptop's connection, including the one the robots are reached over, so the
failsafes stop any moving robot until it settles.

### One network

One Wi-Fi radio joins one network at a time, so the laptop cannot be on `SRC`
and `EE-IoT` at once. `EE-IoT` reaches the mocap computers directly, so one
connection does both Gita and mocap: join `EE-IoT`, point **Setup** at the
room's Motive address, and set NatNet to **Unicast**.

To be on both networks at once, add a second interface: a USB Wi-Fi adapter
(join `SRC` on it and keep `EE-IoT` on the built-in Wi-Fi) or a USB Ethernet
adapter wired to `SRC` (staff must register its MAC address). A second
interface shows up in the Network panel, and each can join a network on its
own.

## Safety

- All drive commands pass through one gate, `orchestra/robots/safety.py`, which
  limits speed and acceleration and stops the robot if commands cease for 0.3 s.
- Drones hover when a command goes stale or the mocap loses them. **STOP ALL
  lands them** rather than cutting their motors, since a drone with its motors
  off falls. **Kill motors** on the Perform page's Drones panel cuts them at
  once, for emergencies.
- Closing the last browser tab turns all control off and lands the drones.
- **STOP ALL is software.** It relies on this laptop, the network and the robot's
  software all working, so stay within reach of the robots' physical controls.

## Tests

```bash
./run.sh --test                       # the server
cd frontend && npm test               # the shape reader, the game rules, the wand finder
cd frontend && npm run test:vision    # the wand finder on all ten camera feeds
```

`npm test` runs the wand finder on one synthetic camera feed. `npm run
test:vision` runs all ten, including rooms with stripes, lanyards and fingers,
wands lowered out of sight, and casters with empty hands.

## Layout

```
run.sh                        Start here
frontend/src/
  components/Spells.tsx       The Spells page: start screen, casting, settings
  components/Leaderboard.tsx  The leaderboard
  spells/spellbook.ts         Spells, combinations, mana, round: the file to edit
  spells/recognize.ts         Reads a stroke as a shape
  spells/game.ts              The game's rules
  spells/engine.ts            Wands, rounds, the drone's orders
  spells/mocap.ts             Wands from motion capture
  spells/vision/              Wands from the camera
orchestra/
  robots/spellflight.py       The drone's spell paths
  robots/drones.py            CoDrone fleet, USB links, mocap flight control
  robots/speech.py            Reachy's tutorial
  robots/reachy.py            Reachy control and daemon
  robots/gita.py              Gita control and links
  robots/dds.py               ROS 2 without ROS. Read its header before changing it.
  robots/safety.py            The drive gate
  mocap/natnet.py             OptiTrack NatNet client
  mocap/bodies.py             Which rigid bodies are wands
  leaderboard.py              Rounds and photos
  engine.py                   The main loop
  app.py                      Web server and commands
scripts/
  analyze_log.py              Read a recording
  get_kokoro.py               Download the text-to-speech model
  gita_probe.sh               Run on the robodorm computer
  test_foxy_interop.sh        Proves the ROS 2 link against a real Foxy node
tests/                        ./run.sh --test
```

`scripts/test_foxy_interop.sh` needs Docker. Rerun it before changing
`robots/dds.py` or the `cyclonedds` version: a stock `cyclonedds` writer crashes
Foxy nodes, and that module exists to prevent it.
