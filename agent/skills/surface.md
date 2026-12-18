# Card: surface (mode surface), including table set-downs

A suggested way to do it; adapt it to what you observe.

A visible support surface: a plate, a board, a stove top or the table. An observed xy picks a specific spot.

For a fixed support, first check that the measured surface is the intended landing area. Use `geo.grasps(item, into=t)` before pickup. With a held object, rebuild the target after looking.

```python
look()
t = geo.placement_target(support, "surface", xy=observed_xy)
bottom = M[item].f["obb"]["bottom_center"]
sols = geo.solve_place(item, bottom, [0, 0, -1], t.point, [0, 0, -1])
if not sols:
    raise Stop(str(geo.why))
s = sols[0]
arm = arms[s.arm]
arm.move(s.pre)
r = arm.move(s.final, linear=True, guard=True, touch=support)
if r.get("partial") or r.get("stopped_on_contact"):
    look()
    raise Stop("Check the supported pose before release")
arm.release_at(item, t)
```

`release_at` also suits a deliberate table set-down (staging an object to regrasp it).

**Enforced by the robot:** on the table, `geo.placement_target` needs an observed xy.
