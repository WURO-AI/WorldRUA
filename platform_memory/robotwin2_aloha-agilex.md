# Platform memory: RoboTwin 2.0, aloha-agilex (two arms)

What is true of this platform whatever the task. Read it once; do not re-derive it.

## Layout
- World frame: x = the robot's right, y = away from the robot, z = up. The table top is at z ≈ 0.74; the robot stands behind y ≈ -0.3 and faces +y.
- Two arms, `left` and `right`. Shoulders at about (-0.30, -0.42, 0.84) and (+0.30, -0.42, 0.84); reach about 0.6 m. Each arm works its own half of the table comfortably; both reach the strip |x| < 0.1 in the middle, which is where things are passed or placed "at the centre".
- With the hand pointing straight down, the TCP cannot go much above z ≈ 0.95 over the middle of the table (about 0.2 m above the table top). Carrying something tall over a rim or a handle needs a tilted hand (`axis_tol`) or a lower route, not more height.

## What the arms can really do (measured by the platform check-up, loaded automatically)
- The robot's files allow every arm joint +-10 rad; the machine does not. The fourth joint of each arm stops at about -1.79 rad (the forearm meets the upper arm) and the second at about -0.2 rad. The harness plans within the measured ranges, so a pose it calls reachable is one the arm can hold.
- This is where the ceiling for a hand pointing straight down comes from. A `lift()` or `back_off()` near it goes as far as the arm allows and says so (`PARTIAL`); that is normal, not a failure.

## Gripper
- Parallel jaws: they open to about 77 mm (the robot starts a little wider, but every open() reaches 77 mm), fingers 70 mm long, pads 24 mm wide and 16 mm thick; the fingertips are 36 mm ahead of the TCP.
- It is position-controlled, so it squeezes like a spring: the force grows with how far apart the fingers stop. Stopping at 25 mm or wider is a firm hold; under 12 mm (a rim, a wall, a thin bar) is a few newtons and slips or swings when the hand moves fast or reorients. Thin bar handles of fixed things (drawers, doors) are fine to pull with such a pinch. The harness reads these limits from the platform profile (`hold`).
- A pinched free object pivots about the closing axis, by tens of degrees when the hand reorients. Look after a grasp and again before a precise fit; the look re-registers it.

## Cameras
- `head` (fixed): above and behind the robot, looking down at the whole table from about 1 m; error of a few millimetres. Things near the left and right table edges are seen at a grazing angle.
- `front` (fixed, an extra of this platform): low, on the robot's side, looking along +y. It shows the faces of things that point at the robot and their heights well; its view ends at about z ≈ 0.95, so a hand held high is out of it.
- `left_wrist`, `right_wrist`: on the arms; below a millimetre at 15-25 cm. Use `inspect()`.
- A frame costs well under a second on the robot; each `./rsr` call adds about 3 s of connection overhead, so fewer, larger calls are faster.

## The judge
- The task's own check is evaluated all the time and latches: `done` reports success if the condition held at any moment, and separately whether it still holds one second later (`stable_after_1s`).
- It reads the end state literally: a hand that has finished its part must be open; something that was to be lifted or handed over must be clear of the table and plainly on the side of the hand that now has it.
