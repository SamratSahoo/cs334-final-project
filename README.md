# Robot Orchestra

A CS334 Robots and Arts project. A conductor waves a wand with two motion-capture
markers, and two robots, a Reachy Mini and a Gita, perform music made from their
own sounds. This dashboard runs the show: it reads the wand, composes the music,
and controls both robots.

## Run it

```bash
./run.sh
```

That installs anything missing, builds the page, and opens it in your browser.
It works with no hardware: a simulated conductor, Gita and Reachy let you rehearse
anywhere. It needs [uv](https://docs.astral.sh/uv/) and Node.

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
| Wand left or right | Which section leads: Reachy on the left, Gita on the right |
| Wand high or low | Register, up to an octave either way |
| Flowing or short strokes | Long or short notes |
| First two beats | The orchestra enters |
| Stop beating | It holds briefly, then releases |

Twisting the wand does nothing, and cannot: rotation around the line through two
markers leaves both where they are.

## Your sounds

Drop recordings onto the **Sounds** page, or into `sounds/reachy/` and
`sounds/gita/`. Each is sorted automatically, and you can change the choice:

- **Hit**: short sounds, played as rhythm
- **Tone**: pitched sounds, retuned into melody and bass
- **Texture**: long sounds, held underneath

Until a section has recordings it uses the synthesised stand-ins in
`sounds/_placeholder/`. They are not recordings of the robots.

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
Under the robot's namespace `/gita_<id>` (id 1 is Packard, 3 is Rosie):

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

## Safety

- All drive commands pass through one gate, `orchestra/robots/safety.py`, which
  limits speed and acceleration and stops the robot if commands cease for 0.3 s.
- Teleop is a deadman hold: let go and it stops.
- Wand control stops if the wand or the mocap stream is lost.
- Closing the last browser tab turns all control off.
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
  engine.py             The main loop
  app.py                Web server and commands
frontend/src/           The dashboard page
scripts/
  gita_probe.sh         Run on the robodorm computer
  test_foxy_interop.sh  Proves the ROS 2 link against a real Foxy node
tests/                  ./run.sh --test
```

`scripts/test_foxy_interop.sh` needs Docker. Rerun it before changing
`robots/dds.py` or the `cyclonedds` version: a stock `cyclonedds` writer crashes
Foxy nodes, and that module exists to prevent it.
