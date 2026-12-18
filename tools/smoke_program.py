# The program of tools/smoke.sh: what a first program of an agent touches, on any platform.
# Names, one short straight move of each arm, a look from inside the program, back home.
log("arms", sorted(arms))
log("entities", [(n, [round(float(v), 3) for v in e.center]) for n, e in M.items()])
for name in sorted(arms):
    a = arms[name]
    log(name, "tcp", [round(float(v), 3) for v in a.pose()[:3, 3]], "gap", round(float(a.gap()), 4), "holding", a.holding())
    goal = geo.shift(a.pose(), dz=.03)
    path = geo.find_path(a, [[goal], [geo.shift(a.pose(), dz=.015), goal]], linear=True)
    log(name, "selected waypoints", len(path), geo.why)
    for target in path:
        a.move(target, linear=True)
look()
for name in sorted(arms):
    arms[name].home()
log("table_z", round(float(table_z), 4), "MODE", MODE)
