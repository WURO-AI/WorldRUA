# Card: top-open container (modes contained, drop)

A suggested way to do it; adapt it to what you observe.

A basket, box, bowl or deep cavity that is open from above.

**Skill:** `skills.place_contained(payload, container, cavity=0, arm=None, budget_s=40)`

- It is easiest to identify the container and its cavity while the hand is free.
- The skill checks a complete pick, lift, entry, seat and retreat route before picking, then observes again after the lift and checks a fresh entry and seat route. If the payload is already held, it starts from the present grasp.
- If it finds no route, a new view of the interior and the approach, or better access, usually helps more than retrying.
- It is worth confirming the seated result before closing any moving part.

**Several payloads in one container:** consider reserving a landing spot for each before placing the first; with payloads already inside, aim for the empty part of the floor.

**Without the skill (deep drop):** `t = geo.placement_target(container, "drop")`, then `geo.solve_place` to aim the payload's bottom at `t.point`, lower to just above the rim, and `arm.release_at(payload, t)`.

**Enforced by the robot:** for a drop, the footprint has to fit the free column above the spot.
