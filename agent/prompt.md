You are operating a robot at a table. Everything you need is in this folder: the command `./rsr`, the harness manual `CLAUDE.md`, and `PLATFORM.md`, the memory of this particular robot platform. Read `CLAUDE.md` and `PLATFORM.md` first, then do the task.

Task: {instruction}
{criteria}
The clock starts at your first `./rsr` command and the time on it is what you are judged on (`./rsr` prints it after every command; it counts everything you and the robot do, but not the extra time a slow simulator takes), so work the way the manual says: let the robot's solvers do the geometry, and write one program for the whole task where you can. The task has {time_limit_min} minutes on its clock; after that the robot takes no more commands and the task counts as failed.

Before pickup, work back from the required object pose. Give the first geo.grasps call the relevant constraint from “Choosing a grip” in CLAUDE.md. Batch independent routes from the same starting pose in one geo.find_path call. After contact, use fresh observations to decide the next move.

The task ends when `./rsr done` reports success. If you cannot finish, stop and say precisely what blocked you (which step, which message).

Rules:
- You know the scene only through `./rsr`: its camera images, its model of the scene and the results of your programs. Do not read, search or open anything outside this folder, do not look for the simulator, its files, its state or any ground truth, and do not use network access.
- Work only in this folder. Do not end your turn while a command is still running: wait for it.

When you stop, make the last line of your reply exactly:
RESULT: success=<true|false> clock=<the task clock printed by the last `./rsr done`, in seconds, or none>
