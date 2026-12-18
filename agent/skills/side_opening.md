# Card: side opening (mode side), and the door that closes it

Suggested ways to do it; adapt them to what you observe, and use only the parts the task needs.

An appliance or compartment entered from the side (a cabinet with a door, an oven-like box, a shelf opening).

## Before grasping

- It pays to observe the receiving floor and the free passage while the hand is empty: a wrist view of the opening and its floor.
- A floor and an entry are enough for a local route even when the jambs or the top edge are hidden; wrist views fill in missing geometry.
- Target: `t = geo.placement_target(fixture, "side")` when a passage is measured, or `t = geo.floor_target(fixture, floor_xyz, entry=outside_xyz)` from the visible floor (see `narrow_floor.md`), with `entry` a measured point outside the mouth so the open fingers withdraw through it.
- Ask `geo.grasps(payload, into=t)` before pickup. Refresh t after the next observation.
- A grasp that keeps the hand outward of the load (on a handle, from the side facing away from the opening) usually enters more easily than one from above.
- `geo.solve_side_place(payload, appliance)` can look ahead before the grasp when a complete cavity model exists; it is optional.

## Inserting

**Skill:** `skills.insert(payload, t, entry=None, arm=None)`, usually the best choice once the payload is held and lifted.

- It fits the geometry actually held to the passage, checks a ranked set of approaches in parallel within a time budget, and then guides insertion, seating and withdrawal. A route flagged `.staged` seats the load at the mouth and finishes with an empty-hand push; the skill does both stages.
- If no route passed, check which stage blocked the approach and whether the search reached its time budget. Stepping through routes by hand rarely finds more; another grasp or a start pose in front of the mouth usually does.
- Doing it yourself: `geo.entry_routes(payload, t)` gives the routes with `.pre` (outside), `.inner` (inside) and `.seat`. A horizontal, door-clear waypoint inside the opening before lowering tends to work.

**Skill:** `skills.advance_on_support(payload, t, arm=None)`: for a released object that is supported but still protrudes, before closing.

## Closing a hinged door

- A view from a reachable side that tells the panel, the hinge side and the free edge apart makes the push much easier to plan.
- If the hinge stays uncertain, a short guarded move at the free edge and another look usually settles it; `geo.hinge_from_planes` helps when the two observed planes clearly belong to the same panel.
- After a guard stop, withdrawing and reassessing works better than repeating the same push.

**Enforced by the robot:** a side target is issued only after wrist evidence of the opening and its floor; the whole payload has to fit inside; the enclosure stays in collision checks.
