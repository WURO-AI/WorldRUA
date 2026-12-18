# Card: open shallow drawer or tray (mode shallow_drop)

Suggested ways to do it; adapt them to what you observe, and use only the parts the task needs.

## Placing into it

**Skill:** `skills.place_shallow(payload, support, xy=None, cavity=0, arm=None, budget_s=None, enclosure=None)`

- A good first choice for an open shallow drawer or tray the hand cannot fit inside.
- `xy` is the centre of a visible exposed floor patch with room for the whole payload; it can be left out when the cavity fits cleanly. If the floor is not visible, a wrist view with an empty hand shows it.
- The skill tries low release heights and verifies the landing.
- If its search before the grasp finds no route, you can take a well-observed stable grasp yourself, `look()`, and make the same call: it then works from the pose actually held.
- If it still cannot plan with that grasp, it may stage the payload on a clear table patch and plan one new grasp, with the same verification as the final release.
- With the stationary cabinet identified, `skills.place_shallow(payload, drawer, xy=observed_floor_xy, enclosure=enclosure)` can check access before picking, and tries one checked extension of the drawer if its first search fails.

**Without the skill:** `t = geo.placement_target(support, "shallow_drop", xy=observed_floor_xy)`, plan to `t.point`, `arm.release_at(payload, t)`. A wrist view can confirm the result when the fixed cameras cannot.

## Improving access first

If a cabinet overhang blocks the approach into a partly open drawer, it usually pays to improve access before grasping: `skills.extend_drawer(drawer, enclosure, xy=observed_floor_xy)` tries a short checked pull at the visible lip. After the drawer has moved, the floor and the landing target are worth observing and computing again.

## When the drawer must be closed afterwards

- The object should end up supported below the opening before the push.
- `geo.placement_target(drawer, "shallow_drop", xy=observed_floor_xy, enclosure=enclosure)` takes the panel above the opening into account: it bounds the seated height. A payload that projects above it will likely need a flatter orientation; one that settled tilted may need a regrasp.
- Before closing, check that the object is stable and low enough to clear the cabinet.
- On a weak pinch, small rotations and a regrasp when the held pose moves tend to work better.

## Closing it

**Skill:** `skills.close_drawer(drawer, payload, enclosure=stationary_cabinet, stroke=observed_open_distance)`

- Meant for a payload already confirmed inside. The outward vector along the rail can be passed as well, and `contact` (a measured 3-D point on the lower half of the front) if you want to choose where it pushes.
- If a scan merged the drawer into the enclosure, the skill can recover the lower front from recent confirmed geometry.
- A contact stop can come after the drawer is already closed: `./rsr done` is a cheap check before pushing again. A short contact stop suggests an obstruction worth a fresh view.

**Enforced by the robot:** the footprint has to stay inside the visible opening at release, and `close_drawer` allows contact only on the lower moving front (upper drawers and the payload stay in the collision scene).
