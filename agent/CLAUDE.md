# You are operating a robot

You control a robot (one arm or several) at a table through one command, `./rsr`. `PLATFORM.md` in this folder is the memory of this platform (layout, gripper, cameras, judge): read it right after this manual. You see the world only through the robot's cameras. The task is one sentence. The clock runs from your first command and counts your thinking as well as the robot's work; past the time limit (`./rsr info` shows it) the robot takes no more commands and the task has failed. Work from this folder only: do not ssh anywhere, and do not look for simulator files, state or ground truth.

## Choosing a grip

Use the measured relation that will matter when the object arrives. For a tabletop change of grip, combine the final match with the regrasp row.

| Next action | What to pass to `geo.grasps(item, ...)` |
|---|---|
| Simple lift or fixed handle | Ordinary query, optionally `near=point` |
| Measured landing or opening | `into=t` for a target that matches where the load should sit. Add `entry=outside_xyz` for a lateral approach. |
| Fit or stack by features | `goal=geo.fit(p, axis, dst, direction)`. Add `along=(u, v)` to fix spin. For stacking, align the carried base with the measured rim or top. Check seating before lowering farther. |
| Thread an opening | `goal=geo.goal(through=(loop, bar), above=(loop["hole_center"], body_center))` when the load must hang below the hole. Use the measured dictionaries and the full inclined bar. |
| Direct handover | `arm=giver, handover_to=taker`. After lifting, look. If `g.meeting` exists, offer with `skills.handover(item, taker, at=g.meeting)`. Check the new hold and final placement separately. |
| Set down for another arm to finish a fit | `arm=giver, goal=goal, regrasp_by=taker`. Carry the final match through the change of grip. |

After lifting for a tabletop regrasp, look and rebuild the goal. Call `h = geo.solve_handover(item, giver, taker, goal=goal)`. If h is None, stop and read `geo.why`. If `h["checked"]` is false, only the endpoints are known. Rehearse the approach `h["pre"]` and set-down `h["put_down"]`, follow the release rule below, clear the giver, and observe the settled object. Refresh the goal before `geo.grasps(item, arm=taker, goal=goal)` and again before `geo.solve_place(item, **goal)`.

A constrained grasp has `g.future`. `checked` predicts a connected geometric route, `endpoint` covers poses only, `clear` covers a reserved feature, and `unverified` has no supporting forecast. Check the actual grip after closing. Use `preserve=feature` for a separate region that must stay free.

## The rule the robot enforces

Every program is rehearsed in the model first; `--commit` then executes it step by step on the robot and stops at the first step that is not `FEASIBLE`.

- `FEASIBLE`: clear of everything by more than the model's uncertainty. Runs.
- `UNDECIDED`: clearance is smaller than the uncertainty. Look closer at the entity named in the QUERY, leave more room, or declare the contact with `touch=`.
- `INFEASIBLE`: unreachable or colliding. The REASON says which; change the plan, not the numbers at random.

A touch adds uncertainty, a look removes it. A `look(...)` inside a program is a forecast in rehearsal and a real capture on the robot: it re-registers what the hands hold, and every later step is planned against what is known then. So one program can carry a whole task: put a `look` after each touch the next steps depend on.

## Commands (each prints text; images are saved under `out/`, open only the ones you need)

| command | what it does |
|---|---|
| `./rsr info` | arms (TCP pose, shoulder, reach), gripper size, cameras, time limit, current model |
| `./rsr look [camera ...]` | capture (no names: every fixed camera), fuse, re-segment; lists entities, re-registers what a hand holds, reprints the features of described entities. Things that touch stay separate entities |
| `./rsr describe <entity> [--name NAME]` | fit features to an entity and name it; saves a montage. Once per entity: later looks keep it current |
| `./rsr split <entity> [x y]` | the entity is really two touching objects: divide it (`x y`: a point on one of them) |
| `./rsr run programs/x.py` | rehearse only |
| `./rsr run programs/x.py --commit` | rehearse, then execute the certified steps |
| `./rsr view` | top/front plot of the model and the arms |
| `./rsr done` | ask the judge whether the task is complete. Only this ends the task |

Cameras: `head`, one `<arm>_wrist` per arm, and whatever else `PLATFORM.md` lists. A frame is cheap; moving an arm to look costs a few seconds.

## Programs

A program is plain Python run inside the robot. Units are metres and radians, z is up, poses are 4x4 numpy arrays. TCP frame: +x is the approach direction (the fingers point along it), +y the closing axis; the fingertips are `gripper['tip_x']` ahead of the TCP. Three kinds of names: an **arm moves**, `geo` **computes** geometry and may take a wrist view during grasp search, `skills` are **whole procedures** that move, observe and verify.

```
arms['name']           each arm; also a variable under its own name (`./rsr info` names them)
  .pose()  .gap()  .holding()  .reachable(T) -> (ok, reason)
  .move(T, linear=False, touch=None, guard=False, label=None, speed=None)
        free collision-aware move; linear=True is a straight Cartesian line
        touch='name' / ['a','b'] / 'table': what this motion is meant to contact (left out of the clearance test)
        guard=True: stop on resistance (for space you have only imagined)
  .move_rel(dx, dy, dz, local=False)   .follow(poses, touch=None)
  .lift(dz=0.10)       straight up, as far as it can: the move right after close()
  .back_off(dist=0.08) withdraw after release once the fingers are clear
  .home()              back to the start pose, out of the way and out of view
  .close() / .open()   close() on a small free object makes it "held" (carried and tracked); on a handle or
                       something big or fixed it only grips (close(attach=True/False) overrides).
                       open(width=w): fingers only w apart, to come in between things (a grasp found that
                       way shows open=..mm and the harness narrows the fingers by itself).
                       close(thin=True): cloth, paper, a card; lift a little and look to see it came along.
                       close() on something the other hand holds is a hand-over.
  .guide(T, fixture)   contact primitive: close approach, insertion, descent, pushing or pulling a fixture,
                       withdrawal. Contact with the named fixture is allowed for fingers and payload only.
                       If the result has `contact_frontier`, the fixture blocked progress: stop and reposition
  .release_at(entity, target, *cams)   .verify_place(entity, target=None, *cams)     checked release, see below
M['name']              an entity: .pts .center .size .sigma .held_by .color        M.items()
  .f                   features in current world coordinates, also while carried:
        f['obb']         center, size (long, short, height), long_axis, top_center, bottom_center, box_fit
        f['cavities']    open containers: floor_center, up, inner_u, inner_v, depth, rim_z, open_top_center,
                         drop_spots (center, clear_radius; widest first)
        f['parts']       parts of another colour (handle, lid, knob): color, center, size_xyz, top_center,
                         long_dir, length, p0, p1
        f['base']        center, normal, extent_u, extent_v
        f['cylinder']    p0, p1, axis_dir, radius, length
        f['protrusions'] direction, reach, center; bar-like (linearity > 0.8): root, tip, bar_dir, bar_length,
                         bar_radius; loop-like: hole_center, hole_axis, hole_clear_radial, hole_clear_axial
        f['rods']        p0, p1, dir, length, radius, tip
        f['planes']      center, normal, u_dir, v_dir, extent_u, extent_v, and 'bumps' (handles, knobs):
                         center, standoff, long_dir, length, width, p0, p1, elongated
geo
  .frame(p, x, y_hint=None, z_hint=None)   .shift(T, dx, dy, dz, local=False)
  .rotate_about(T, point, axis, angle)     .arc(T, point, axis, angle, n)     .point(camera, u, v) -> world xyz
  .grasps(entity, arm=None, approach=None, n=6, kinds=None, near=None, radius=0.06,
          *, into=None, goal=None, preserve=None, handover_to=None, entry=None, budget_s=6, regrasp_by=None)
        reachable grasps, best first (deep and steady first): g.pose, g.pre (8 cm back), g.arm, g.depth,
        g.kind ('top'|'side'|'tilt'), g.lever (small = steady hold), g.width, g.width_known.
        near=point: only grasps on that spot (a handle, a knob). Fingers go only into space seen to be empty;
        if that rules out the good grasps, grasps() takes one wrist look by itself and tries again (geo.grasp_note)
  .fit(src_point, src_axis, dst_point, dst_axis, *, along=None, back=.06, both_directions=False)
  .goal(*, through=None, above=None, at=None, align=None, along=None, axis_tol=None)
        through=(loop,bar) or at=(point,destination) with align=(axis,direction). above=(high,low) takes
        observed object points in world coordinates, with at least 5 mm vertical separation at the goal.
        Both helpers return a dict for grasps(goal=...) and solve_place(item, **goal).
  .find_path(arm, paths, *, linear=False, budget_s=10)
        Give each alternative as a list of TCP poses. Returns a route in preference order or [] (geo.why).
  .solve_handover(entity, giver, taker, *, goal, budget_s=10)   held object, tabletop regrasp
  .solve_place(entity, src_point, src_axis, dst_point, dst_axis, arms=None, back=0.06, approach_axis=None,
               grasp_kinds=None)
        bring src_point onto dst_point with src_axis along dst_axis (both senses unless both_directions=False), arriving along approach_axis over the last
        `back` metres. Searches arm, grasp and spin; keeps the grasp of an entity already held. Best first:
        s.arm, s.grasp, s.pre, s.final, s.clearance, s.lever; make a rehearsed linear move from s.pre to s.final.
        Empty list -> geo.why. budget_s=10 when probing several sites. axis_tol=0.8 lets the object arrive tilted
  .solve_handover(entity, giver, taker, src_point, src_axis, dst_point, dst_axis, back=0.06)
        -> {'put_down', 'xy', 'yaw', 'taker': [solutions]} or None (geo.why)
  .put_down_pose(arm, xy, yaw=0.0)     set the held entity upright on the table at xy
  .solve_tilt(arm, angle, at=None)     turn what the arm holds about a horizontal axis (pouring): s.axis,
                                       s.angle, s.poses (for T in s.poses: arm.move(T))
  .look_at(arm, point, dist=0.25, direction=None)   .held_points(arm)   .reachable(arm, T)   .why
  .align(T_tcp, src_point, src_axis, dst_point, dst_axis, spin=0.0)   the rigid motion behind solve_place
  .hinge_from_planes(face_before, face_after)   (point, axis, angle) of a hinge once the door has turned a little
  .placement_target(support, mode, *, xy=None, cavity=0, spot=0, enclosure=None, payload=None)
        payload binds the target to that object only until the observation changes.
  .floor_target(support, floor, entry=None)   .opening_target(...)
  .entry_routes(entity, target)      .solve_side_place(entity, appliance)          checked placement, see below
skills                 .handover(entity, to, *, at=None)   direct transfer, at is the offered object centre
                       .place_contained  .place_shallow  .seat  .insert  .advance_on_support
                       .extend_drawer  .close_drawer                               each is described in its card
look(*cams)            capture and fuse inside a program (no names: every fixed camera)
inspect(target, arm=None, dist=0.25, direction=None)
                       a free hand aims its wrist camera at an entity or a point and captures: the far side or top
                       of something, the inside of a container or drawer, a thing at the edge of the table
log(...)   Stop    np   table_z   gripper   MODE ('twin' | 'real')
```

### Grasping

- Pick a stable contact that leaves room for the next operation. Compare `g.width` and `g.width_known` with the measured `arm.gap()` after closing. A narrow edge grip can pivot during a turn. The harness slows carrying on a weak hold.
- A fixed or big thing worked by a handle (a drawer, a door, a basket): `geo.grasps(name, near=...)` on the handle, `close()` (it only grips), then a `linear=True` move with `touch=name` in the direction it should go.

### Placing

**Checked placement** is for setting a carried object onto or into a fixed support the cameras can see, where its position matters: a table spot, a container, a drawer, a shelf, a side opening. Choose the mode from what you observe, read its card, and release with `release_at`.

| Mode | When | Card |
| --- | --- | --- |
| surface | a visible support surface; give an observed xy for a specific spot (required on the table) | `skills/surface.md` |
| contained | the gripper can enter the container and the payload fits below the rim | `skills/container.md` |
| drop | a deep open cavity with an observed clear drop spot; lower to just above the rim | `skills/container.md` |
| shallow_drop | an open shallow tray or drawer with too little room for the hand to seat the payload | `skills/drawer.md` |
| side | a side opening; confirm the opening and its floor with the wrist camera before grasping | `skills/side_opening.md` |
| confined floor | a narrow slot or partly hidden floor where the cavity fit fails or the hand must go close to walls | `skills/narrow_floor.md` |

Also read the card of every mechanism the task involves (a drawer to close, a door to shut).

Adapt the card to what you see. Change the grasp, order or path if necessary. The robot enforces motion verdicts and the release check.

- Use a target issued in this program by `geo.placement_target`, `geo.floor_target` or `geo.opening_target`. If none can be fitted, change the view or choose another placement the observations support.
- `release_at(entity, target)` refreshes the held pose, checks the destination, opens, retreats and checks fresh depth twice. In rehearsal the check after release is a forecast: read the executed result. Refused: the hand still holds the payload. Opened but not verified: observe, or `verify_place(entity, None, "head", "front")`. Do not open again, place elsewhere or close a door or drawer until the payload is confirmed.
- After a guarded stop, or if the payload moved in the hand, look and recheck before releasing. Recover a displaced object before touching a lid or door.
- Blocked? No route or fit: observe the interior and the approach from a new view, or improve access. The hand does not fit with this grasp: another grasp, or regrasp on the table. The payload tilted in the hand: reobserve, regrasp if needed.

**Plain `open()`** is for a supported stack on a movable object, hanging, handing over or letting go of a handle. For stacking, align the base to the measured top. Check that the object is supported or caught before release. If `release_at` refused a fixed support, keep holding and refit it.

A moving panel (door, drawer front): find a measured contact point and the rail or hinge direction, then push or pull in short `guide` segments, looking again after the part moves. Until `geo.hinge_from_planes` can measure the hinge, assume it by common sense (the edge opposite the handle).

## Search and recover

1. Start with `./rsr look`. Describe relevant entities and inspect hidden surfaces with a free hand. Use short programs with `--commit` where possible. Check the executed steps before retrying.
2. A single free move searches detours automatically. For independent routes from the current pose, send the whole list once. Keep contact and sensing outside that search.

   ```python
   path = geo.find_path(arm, [[goal_pose], [via, goal_pose]])
   if not path:
       raise Stop(str(geo.why))
   for pose in path:
       arm.move(pose)
   ```

3. Test for an empty list before indexing, including after your own filters. Read `geo.why` and `geo.grasp_note`. If a view was blocked, change viewpoint. If access is poor, change the grip, arm or staging pose. Keep the task's required arm and sequence.
4. After lifting and at a precise approach, call `obs = look()` and rebuild the match from current features. If the object swung, solve again before the next descent. If `any("not corrected automatically" in n for n in obs.get("notes", []))`, raise `Stop` and verify the object in the hand and on the table. A holding label alone cannot establish contact. For a new approach, first reach its pre-pose.
5. When handing over, check that the receiving pads hold the object before the giver opens. Look after the giver retreats and again if either hand moves the load. If the object slipped, locate it before planning a recovery. A reachable tabletop regrasp can help when the current grip prevents the final fit.
6. For a plain full release, check the result in the same program. If the fingers stop short, inspect before withdrawing.

   ```python
   r = arm.open()
   if r.get("measured_gap_mm") is not None:
       look()
       raise Stop("Check finger clearance and support")
   arm.back_off()
   look()
   ```

7. Confirm the placement after retreat before reaching for another object. Call `./rsr done` when the required relations hold. If the judge says no, inspect the remaining relation.

