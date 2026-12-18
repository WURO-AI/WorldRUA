# Card: confined floor (narrow slot, compartment, partly hidden floor)

A suggested way to do it; adapt it to what you observe.

Close-range control usually works best here.

## Target from what you see

- `geo.floor_target(fixture, floor_xyz, enclosure=None, entry=None)` fits a floor patch around an exposed floor point, also where a global cavity fit fails. It helps to call it early, before the object hides the floor (a committed program can record the patch), and again in the placement program.
- With payloads already inside, aim for the empty part of the floor.
- Alternatives: the observed cavity, or `geo.opening_target(fixture, floor, edge_u, edge_v, enclosure=None)` for a measured narrow slot (the midpoints of two adjacent sides).
- Where a panel overhead limits travel, pass the enclosure so its height is measured.
- For a side opening, see also `side_opening.md`.

## A sequence that usually works

1. Pick and lift on an observed grip, align the payload, and bring it to an access waypoint before committing to the descent. `arm.move(xyz)` keeps the orientation, `arm.move(T)` takes a full pose. A whole pick-to-seat solution is not needed.
2. `arm.guide(T, fixture)` for the close approach and the descent.
3. **Skill:** `skills.seat(payload, target, arm=None)` once within reach of the floor: it centres the lower part, descends to a low support pose, opens after checking the withdrawal path, and observes the result. Guiding to the low position yourself and calling `arm.release_at(payload, target)` is an equal alternative.
4. An open rim may carry a protruding load; a measured ceiling limits its full height. Read the executed result and check the released pose.
