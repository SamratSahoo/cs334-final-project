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

**This link is not finished.** The transport is proven against a ROS 2 Foxy node,
but the robot's own topics are not known yet, because the course's `gita_test`
node exists only on the robodorm computer. To finish it, get
[`scripts/gita_probe.sh`](scripts/gita_probe.sh) onto that computer. This repository
is private, so sign in to GitHub in its browser and use **Download raw file**, or
bring it on a USB stick. Then, with the robot on, run this from the folder holding
`docker-compose.yaml`:

```bash
docker compose up -d
bash ~/Downloads/gita_probe.sh
```

It writes `gita_probe_report.txt` to that folder, and only reads: it sends no
drive commands and collects no passwords. Email the report to yourself to bring
it back. Skim it first, since it includes the course's `gita_test` source, and
keep it out of this repository if the course wants that source private.

Or, from a laptop on `EE-IoT`, press **Scan for ROS topics** on **Setup**. If the
robot takes a standard `Twist`, press **Drive with this** next to its topic.
Stand, sit, pair and unpair stay disabled until their commands are known.

### One laptop, two networks

Mocap streams on `SRC` and Gita is on `EE-IoT`, and one Wi-Fi card joins only one
network. Options, best first:

1. Use Wi-Fi for one and a USB Ethernet adapter for the other. The mocap notes
   allow a wired `SRC` connection, once staff register that adapter's MAC address.
2. If `EE-IoT` can reach the Motive PC, stay on `EE-IoT` and use Unicast. The
   probe script tests this route.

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
