"""Scene memory: what the tasks of one scene (one robot at one workspace) keep between them.

Off unless a task runs with --scene DIR (runner/run_episode.py, runner/run_bench.py, rsr/daemon.py). Then each task
in the scene starts from what the last one there ended with:

- the world model: the entities a fixed camera can see, with their names, points and what the robot knows of them
  (DIR/world.npz, store.py);
- the agent's notebook: DIR/notebook.md, which the agent reads before it acts and updates once the task is over, off
  the task clock (runner.py).

A remembered entity is not trusted until a look has checked it. It carries SIGMA_RECALL on top of its sigma, so that a
rehearsed step that depends on it comes out UNDECIDED. A look that sees it compares the depth it measures with the
remembered surface (recall.py) and then confirms it, re-poses it, measures it again or finds it gone. A memory that
does not fit the scene is set aside, and an entity never seen again fades (harness.py).

  store.py    the memory on disk: save() and load() of a world model
  recall.py   what one view says about one remembered entity: the evidence rules and the pose search
  harness.py  SceneMemory: one task's memory in the harness, from its start to scene_save
  runner.py   SceneRun: the runner's part: one episode at a time per scene, the notebook, the agent's notebook turn

Where the rest of the code calls it. Without --scene none of this is imported, and every reply is as without it.
  rsr/daemon.py            Harness.__init__ opens it (SceneMemory.open) as Harness.scene_memory; describe and name
                           let a stale remembered entity give up a name (free_name); scene_save writes it; ping says
                           what the task started from
  rsr/perception/look.py   for each capture: check() before the fusion, settle() after it; report() for the notes
  runner/run_episode.py    --scene: SceneRun (lock, notebook in, --scene to the harness, the prompt's paragraph,
                           scene_save, the notebook turn); runner/run_bench.py passes --scene on
The world model carries two fields for it (rsr/state/world.py):
  - Entity.sigma_recall counts in the entity's sigma. A grasp clears it, a rehearsed look forecasts its removal
    (rsr/runtime/ctx.py), and rehearsal snapshots keep it (rsr/state/snapshot.py).
  - Entity.recalled is the `memory:` mark the agent sees (agent/rsr).

Layer (tools/structure_map.py): it may import base, state and perception, and only the front imports it.
runner.py needs the standard library only, so the runner imports it without the harness's dependencies.
Checked offline by tools/scene_memory_check.py.
"""
