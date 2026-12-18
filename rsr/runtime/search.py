"""Independent route checks in CPU twins. Only the owner of the episode uses CUDA."""
from __future__ import annotations

from itertools import chain, islice
import multiprocessing as mp
from multiprocessing.connection import wait
import os
import pickle
import tempfile
import time

import numpy as np

from rsr.base import clock
from rsr.motion.twin import Twin

timer = clock.PlanningClock()


class _GPU:
    def __init__(self, pipe):
        self.pipe = pipe

    def request(self, kind, args, kwargs):
        self.pipe.send((kind, args, kwargs))
        answer = self.pipe.recv()
        if answer is None:
            raise RuntimeError("candidate superseded")
        return answer

    def solve(self, *args, **kwargs):
        return self.request("ik", args, kwargs)

    def set_world(self, points):
        self.cloud = points

    def plan(self, *args, **kwargs):
        kwargs["until"] = time.monotonic() + kwargs.pop("timeout")
        return self.request("plan", (self.cloud, *args), kwargs)


def _worker(pipe):
    args, calibration = pipe.recv()
    twin = Twin(*args, worker=(_GPU(pipe), *calibration))
    pipe.send("ready")
    while True:
        try:
            path, choice = pipe.recv()
        except EOFError:
            return
        try:
            with open(path, "rb") as f:
                ctx, state, excluded, check, args, deadline = pickle.load(f)
            clock.sync_worker(excluded)
            ctx.H.twin = twin
            twin.reset_search(state, ctx.q)
            result = check(ctx, choice, deadline, *args)
            pipe.send(("done", result, None))
        except Exception as exc:
            pipe.send(("error", repr(exc), None))


def _snapshot(ctx):
    # Explicit inputs only: no simulator, recorder, facades or writable episode memory.
    branch = object.__new__(type(ctx))
    branch.H = object.__new__(type(ctx.H))
    for key in ("mode", "q", "protected_surfaces", "contact_remainders", "guided_contact",
                "fine_region", "fine_model_version", "observed_sigmas", "env_clouds", "env_key"):
        setattr(branch, key, getattr(ctx, key))
    for key in ("spec", "gripper", "model", "policy", "fixed_cams", "touch_events"):
        if hasattr(ctx.H, key):
            setattr(branch.H, key, getattr(ctx.H, key))
    if ctx.fine_region is not None:
        branch.H.last_caps = ctx.H.last_caps
        branch.H.wrist_free_views = ctx.H.wrist_free_views
    return branch


class PathPool:
    def __init__(self, twin):
        self.children = {}
        self.busy = set()
        cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        count = min(cores, int(os.getenv("RSR_SEARCH_WORKERS", "4")))
        if count <= 1:
            return
        # Never fork a live simulator or CUDA context.
        spawn = mp.get_context("spawn")
        try:
            for _ in range(count):
                parent, child = spawn.Pipe()
                process = spawn.Process(target=_worker, args=(child,), daemon=True)
                process.start()
                child.close()
                self.children[parent] = process
            config = twin.worker_config()
            for pipe in self.children:
                pipe.send(config)
            for pipe in self.children:
                if not pipe.poll(30) or pipe.recv() != "ready":
                    raise RuntimeError("CPU planning worker did not start")
            print(f"[paths] {count} workers ready", flush=True)
        except Exception as exc:
            self.close(exc)

    def close(self, error=None):
        if error is not None:
            print(f"[paths] reverting to serial search: {error!r}", flush=True)
        for pipe, proc in self.children.items():
            pipe.close()
            proc.terminate()
            proc.join(timeout=1)
            if proc.is_alive():
                proc.kill()
                proc.join()
        self.children.clear()
        self.busy.clear()

    def _messages(self, pending, deadline):
        left = None if deadline is None else max(0., deadline - timer.monotonic())
        ready = wait(self.busy, timeout=left)
        messages = [(p, *p.recv()) for p in ready]
        # Give peers a short window to join an IK batch. Process finished checks
        # before spending GPU time on lower-priority branches.
        if any(kind == "ik" for _, kind, _, _ in messages):
            until = min(timer.monotonic() + .03, deadline if deadline is not None else float("inf"))
            others = pending.keys() - set(ready)
            while others and timer.monotonic() < until:
                extra = wait(others, timeout=max(0., until - timer.monotonic()))
                messages.extend((p, *p.recv()) for p in extra)
                others.difference_update(extra)
        return sorted(messages, key=lambda m: (m[1] != "done", pending.get(m[0], len(self.children))))

    def batch(self, twin, path, choices, deadline, first):
        # A slower, lower-priority path may still be finishing from an earlier
        # batch. Drain its reply without accepting it or blocking the winner.
        pending, done = {}, {}
        cursor, limit = 0, len(choices)
        while len(done) < limit:
            if deadline is not None and timer.monotonic() >= deadline:
                break
            for pipe in self.children:
                if cursor < limit and pipe not in self.busy:
                    pipe.send((path, choices[cursor]))
                    self.busy.add(pipe)
                    pending[pipe] = cursor
                    cursor += 1
            ik = {}
            for pipe, kind, args, kw in self._messages(pending, deadline):
                i = pending.get(pipe, limit)
                if kind in ("ik", "plan"):
                    if i >= limit or (deadline is not None and timer.monotonic() >= deadline):
                        pipe.send(None)
                    elif kind == "ik":
                        ik.setdefault(args[0], []).append((pipe, args[1], kw["q_seed"]))
                    else:
                        kw["timeout"] = kw.pop("until") - time.monotonic()
                        pipe.send(twin.cuplan.plan_in_world(*args, **kw) if kw["timeout"] > 0
                                  else (None, "search ended"))
                    continue
                self.busy.remove(pipe)
                pending.pop(pipe, None)
                if i >= limit:
                    continue
                if kind != "done":
                    raise RuntimeError(args)
                done[i] = args
                if first and args[0] is not None:
                    limit = i + 1
                    done = {k: v for k, v in done.items() if k < limit}
            for arm, group in ik.items():
                if deadline is not None and timer.monotonic() >= deadline:
                    for pipe, _, _ in group:
                        pipe.send(None)
                    continue
                goals = np.concatenate([poses for _, poses, _ in group])
                seeds = np.concatenate([np.repeat(seed[None], len(poses), axis=0) for _, poses, seed in group])
                ok, joints = twin.cuik.solve(arm, goals, q_seed=seeds)
                start = 0
                for pipe, poses, _ in group:
                    end = start + len(poses)
                    pipe.send((ok[start:end], joints[start:end]))
                    start = end
        return [done.get(i, (None, "path search budget reached")) for i in range(limit)], cursor


def search(ctx, choices, check, args, deadline, first):
    """Prefer earlier choices. A check returns (value, diagnostic), with None on failure."""
    pool = getattr(ctx.H, "path_pool", None)
    width = len(pool.children) if pool else 0
    choices = iter(choices)
    if deadline is not None and timer.monotonic() >= deadline:
        return
    batch = list(islice(choices, max(1, width)))
    if len(batch) > 1:
        twin = ctx.H.twin
        # Write large scene arrays once per search. Keep candidate generation
        # outside the fallback handler so a generator failure cannot replay a batch.
        try:
            snapshot = tempfile.NamedTemporaryFile(prefix="rsr-paths-")
        except OSError as exc:
            pool.close(exc)
        else:
            with snapshot:
                while batch and (deadline is None or timer.monotonic() < deadline):
                    try:
                        if not snapshot.tell():
                            pickle.dump((_snapshot(ctx), twin.search_state(), clock.planning_excluded_s(), check, args, deadline),
                                        snapshot, protocol=5)
                            snapshot.flush()
                        results, sent = pool.batch(twin, snapshot.name, batch, deadline, first)
                    except Exception as exc:
                        pool.close(exc)
                        break
                    if sent > 1:
                        counts = ctx.search_stats["batches"]
                        key = check.__name__.lstrip("_")
                        counts[key] = counts.get(key, 0) + 1
                    yield from zip(batch, results)
                    if first and results[-1][0] is not None:
                        return
                    batch = list(islice(choices, width))
                else:
                    return
    for item in chain(batch, choices):
        if deadline is not None and timer.monotonic() >= deadline:
            break
        result = check(ctx, item, deadline, *args)
        yield item, result
        if first and result[0] is not None:
            break
