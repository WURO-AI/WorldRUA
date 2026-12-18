"""RoboTwin 2.0: each task's own success check (its check_success), written out as part of the task description.

The benchmark judges the end state with thresholds the instruction sentence does not state (which side, how close,
which way up, which hand must be open). With the operator's consent this text is given to the agent with the
instruction: the conditions of the check, made concrete for this episode from the task instance (its target points,
the side or arm it chose, and how far an object must still be turned). Nothing else about the simulator is given.
Positions are world metres (z up); "now" means at the start of the episode.
"""
from __future__ import annotations

import numpy as np


def _p(v):
    return "(" + ", ".join(f"{float(x):.3f}" for x in list(v)[:3]) + ")"


def _fp(actor, i=0):
    return np.asarray(actor.get_functional_point(i), dtype=float)


def _pose(actor):
    P = actor.get_pose()
    return np.asarray(P.p, dtype=float), np.asarray(P.q, dtype=float)


def _qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _turn(q_now, targets):
    """the smallest rotation that brings orientation q_now to one of the target orientations, in words"""
    best = None
    for qt in targets:
        R = _qmat(qt) @ _qmat(q_now).T
        ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
        if best is None or ang < best[0]:
            best = (ang, R)
    ang, R = best
    if ang < 3:
        return "it is already turned that way (within 3 deg)"
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    ax = ax / max(1e-9, np.linalg.norm(ax))
    if abs(ax[2]) > 0.95:
        return (f"from now it must be turned by {ang:.0f} deg about the vertical axis "
                f"({'counter-clockwise' if ax[2] > 0 else 'clockwise'} seen from above)")
    return f"from now it must be turned by {ang:.0f} deg about the world axis {_p(ax)} (right-hand rule)"


def _ref(actor, i=0, what="its reference point"):
    """where a functional point of an object is relative to the object's centre, now"""
    f = _fp(actor, i)
    c = (lambda b: (b[0] + b[1]) / 2)(_bounds(actor))
    d = f[:3] - c
    return f"{what} (now at {_p(f)}; offset from the object's centre {_p(d)})"


def _bounds(actor):
    try:
        import sapien
        lo, hi = None, None
        for comp in actor.actor.get_components():
            if hasattr(comp, "get_global_aabb_fast"):
                b = np.asarray(comp.get_global_aabb_fast())
                lo = b[0] if lo is None else np.minimum(lo, b[0])
                hi = b[1] if hi is None else np.maximum(hi, b[1])
        if lo is not None:
            return lo, hi
    except Exception:
        pass
    p, _ = _pose(actor)
    return p, p


def _arm(t):
    a = getattr(t, "arm_tag", None)
    return str(a) if a is not None else None


OPEN = "both grippers open at the end"
Q_UP = [0.707, 0.707, 0.0, 0.0]          # the upright orientation several tasks ask for


def describe(name: str, t) -> str | None:
    f = TASKS.get(name)
    if f is None:
        return None
    try:
        body = f(t)
    except Exception as e:                  # a description that cannot be built is left out, never guessed
        return None
    return ("How the benchmark judges this task at the end (its own check, thresholds included; positions in world "
            "metres, z up; 'now' means at the start):\n" + body.strip())


def _dump_bin_bigbin(t):
    d, _ = _pose(t.dustbin)
    return (f"- the small trash bin is held up with its centre above z = 1.00 m;\n"
            f"- every ball is inside the big bin that stands on the floor beside the table (its base is at {_p(d)}): "
            f"each ball's height between 0.13 and 0.25 m. Tip the held bin over the big bin's opening until the balls "
            f"fall out; the small bin may stay in the hand.")


def _handover_block(t):
    return (f"- {_ref(t.box, 0, 'the block reference point')} within 3 cm in x and in y, and within 1 cm in height, "
            f"of the pad's point {_p(_fp(t.target_box, 1))}: the block stands on the pad, centred;\n"
            f"- the right gripper open at the end (the block was passed from the left hand to the right hand).")


def _move_can_pot(t):
    pot, _ = _pose(t.pot)
    side = "left (smaller x)" if _arm(t) == "left" else "right (larger x)"
    return (f"- the can stands on the table on the {side} side of the pot (pot centre now {_p(pot)}): less than 20 cm "
            f"from the pot's centre along x, and within 3.5 cm of it along y;\n"
            f"- the can upright as it started (tilted less than 15 deg) and not higher than where it started (resting on "
            f"the table, not on or in the pot);\n- {OPEN}.")


def _move_pillbottle_pad(t):
    pad, _ = _pose(t.pad)
    return (f"- the pill bottle's centre within 3 cm in x and in y of the pad's centre (now {_p(pad)}), standing on the "
            f"pad (its base on the pad, height within 5 mm of z = {0.741 + t.table_z_bias:.3f});\n- {OPEN}.")


def _shoe_target(t, shoe, xy, epsxy):
    _, q = _pose(shoe)
    return (f"centre within {epsxy[0] * 100:.0f} cm in x and {epsxy[1] * 100:.0f} cm in y of ({xy[0]:.2f}, {xy[1]:.2f}), "
            f"lying in the orientation the check asks for: {_turn(q, [[0.5, 0.5, -0.5, -0.5]])}")


def _place_dual_shoes(t):
    zb = _pose(t.shoe_box)[0][2] + 0.01
    return (f"- left shoe: {_shoe_target(t, t.left_shoe, (0.0, -0.17), (0.05, 0.05))};\n"
            f"- right shoe: {_shoe_target(t, t.right_shoe, (0.0, -0.09), (0.05, 0.05))};\n"
            f"- both shoes resting in the shoe box (centre height within 3 cm of z = {zb:.3f});\n- {OPEN}.")


def _place_shoe(t):
    return f"- the shoe: {_shoe_target(t, t.shoe, (0.0, -0.08), (0.05, 0.02))};\n- {OPEN}."


def _place_phone_stand(t):
    return (f"- {_ref(t.phone, 0, 'the phone reference point')} within 4.5 cm in x, 4 cm in y and 4 cm in z of the "
            f"stand's slot point {_p(_fp(t.stand, 0))}: the phone rests in the stand;\n- {OPEN}.")


def _put_bottles_dustbin(t):
    return ("- every bottle inside the dustbin that stands beside the table at about (-0.45, 0.00) on the floor: "
            "each bottle's centre within x in [-0.671, -0.229], y in [-0.325, 0.325] and height between 0.20 and 0.70 m.")


def _put_object_cabinet(t):
    p, _ = _pose(t.object)
    arm = _arm(t) or "the"
    return (f"- the object's centre within 5 cm in x and in y of the cabinet's point {_p(_fp(t.cabinet, 0))} (inside "
            f"the drawer), and between 0.7 cm and 12 cm higher than where the object started (z = {t.origin_z:.3f});\n"
            f"- the {arm} gripper (the one that placed the object) open at the end.")


def _rotate_qrcode(t):
    _, q = _pose(t.qrcode)
    return (f"- the QR-code panel in the orientation the check asks for (within about 6 deg): {_turn(q, [Q_UP])};\n"
            f"- resting on the table (centre below z = {0.75 + t.table_z_bias:.3f});\n- {OPEN}.")


def _scan_object(t):
    s = _fp(t.scanner, 0)
    axis = _qmat(s[3:7]) @ np.array([0.0, 0.0, -1.0])
    return (f"- {_ref(t.scanner, 0, 'the scanner window point')}: the scanner looks out of it along {_p(axis)} (now);\n"
            f"- the object's centre on that line of sight, 0 to 7 cm in front of the window and within 2.5 cm of the "
            f"line (each axis);\n- both grippers CLOSED at the end: one hand holds the object, the other the scanner.")


def _adjust_bottle(t):
    side = "x < -0.15 (left)" if t.qpose_tag == 0 else "x > 0.15 (right)"
    return (f"- {_ref(t.bottle, 0, 'the bottle reference point')} at {side} and higher than z = 0.90: the bottle is "
            f"picked up and held there (it may stay in the hand).")


def _pick_bottles(t):
    a, b = t.left_target_pose[:2], t.right_target_pose[:2]
    return (f"- {_ref(t.bottle1, 0, 'bottle 1 reference point')} within 10 cm in x and in y of ({a[0]:.2f}, {a[1]:.2f}) "
            f"and higher than z = 0.89;\n- {_ref(t.bottle2, 0, 'bottle 2 reference point')} within 10 cm in x and in y "
            f"of ({b[0]:.2f}, {b[1]:.2f}) and higher than z = 0.89. Both bottles are held up there (they may stay in the "
            f"hands); bottle 1 is the one now at the smaller x.")


def _in_basket(t, obj):
    return (f"- the {obj} in the basket, touching the basket and not the table, within 15 cm of the basket's centre "
            f"(sum of |dx|+|dy|+|dz|);\n- the basket lifted at least 2 cm above where it started and kept upright, and "
            f"the {obj} at least 2 cm above where it started (the basket is carried with the {obj} in it).")


def _place_can_basket(t):
    return _in_basket(t, "can")


def _place_object_basket(t):
    return _in_basket(t, "object")


def _place_cans_plasticbox(t):
    a, b = _fp(t.plasticbox, 0), _fp(t.plasticbox, 1)
    return (f"- each of the two cans with its centre within 4 cm (horizontally) of one of the box's two compartment "
            f"points {_p(a)} and {_p(b)} (one can per compartment);\n- {OPEN}.")


def _place_fan(t):
    _, q = _pose(t.fan)
    return (f"- the fan's centre within 4 cm (x, y and z) of {_p(t.target_pose[:3])}, in the orientation the check asks "
            f"for (within about 6 deg): {_turn(q, [Q_UP])};\n- {OPEN}.")


def _place_mouse_pad(t):
    _, q = _pose(t.mouse)
    tp, _ = _pose(t.target)
    c = 0.70710678
    return (f"- the mouse's centre within 1.5 cm in x and 1.2 cm in y of the mat's centre {_p(tp)};\n"
            f"- the mouse turned as the check asks: "
            f"{_turn(q, [[c, c, 0, 0], [c, -c, 0, 0], [0, 0, c, c], [0, 0, c, -c]])};\n- {OPEN}.")


def _stack_bowls(t, n):
    hs = [0.74, 0.77, 0.81][:n]
    return (f"- the {n} bowls stacked inside one another: centres within 4 cm of each other horizontally, and from the "
            f"lowest up no higher than z = " + ", ".join(f"{h + t.table_z_bias + 0.02:.3f}" for h in hs) +
            f" (each sits nested in the one below, the lowest on the table);\n- {OPEN}.")


def _stack_bowls_two(t):
    return _stack_bowls(t, 2)


def _stack_bowls_three(t):
    return _stack_bowls(t, 3)


def _turn_switch(t):
    lo, hi = t.switch.get_qlimits()[0]
    now = float(t.switch.get_qpos()[0])
    return (f"- the switch turned all the way to the other end of its travel: joint position at least {hi - 0.05:.2f} "
            f"(range {lo:.2f} to {hi:.2f}; now {now:.2f}).")


def _hanging_mug(t):
    rp, _ = _pose(t.rack)
    mid = (rp + _fp(t.rack, 0)[:3]) / 2
    return (f"- {_ref(t.mug, 0, 'the mug reference point')} within 2 cm in x and in y of {_p(mid)} (the rack's hanging "
            f"rod), and higher than z = 0.86: the mug hangs on the rack;\n- the right gripper open at the end.")


def _lift_pot(t):
    a, b = np.asarray(t.pot.get_contact_point(0))[:3], np.asarray(t.pot.get_contact_point(1))[:3]
    return (f"- the pot lifted (centre above z = 0.82) and upright;\n- the left hand's grasp point within 3 cm of the "
            f"pot's handle point {_p(a)} and the right hand's within 3 cm of {_p(b)} (now): both hands hold the pot by "
            f"its two handles at the end.")


def _move_stapler_pad(t):
    _, q = _pose(t.stapler)
    tp, _ = _pose(t.pad)
    cands = [[s0 * 0.5, s1 * 0.5, s2 * 0.5, s3 * 0.5] for s0 in (1,) for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1)]
    return (f"- the stapler's centre within 2 cm in x and y and 1 cm in z of the pad's centre {_p(tp)};\n"
            f"- the stapler turned as the check asks: {_turn(q, cands)};\n- {OPEN}.")


def _open_laptop(t):
    lo, hi = t.laptop.get_qlimits()[0]
    now = float(t.laptop.get_qpos()[0])
    c = np.asarray(t.laptop.get_contact_point(1))[:3]
    return (f"- the lid opened to at least 40% of its range: joint at least {lo + 0.4 * (hi - lo):.2f} (range {lo:.2f} to "
            f"{hi:.2f}; now {now:.2f});\n- the {_arm(t)} hand still at the lid at the end: its grasp point within 10 cm of "
            f"the lid point {_p(c)} (now).")


def _open_microwave(t):
    lo, hi = t.microwave.get_qlimits()[0]
    now = float(t.microwave.get_qpos()[0])
    return f"- the door opened to at least 60% of its range: joint at least {0.6 * hi:.2f} (range {lo:.2f} to {hi:.2f}; now {now:.2f})."


def _place_bread_skillet(t):
    s = _fp(t.skillet, 0)
    return (f"- the bread's centre within 3.5 cm in x and in y of {_ref(t.skillet, 0, 'the skillet point')};\n"
            f"- both that skillet point and the bread's centre higher than z = {0.76 + t.table_z_bias:.3f} (now the "
            f"skillet point is at z = {s[2]:.3f}).")


def _place_burger_fries(t):
    a, b = _fp(t.tray, 0), _fp(t.tray, 1)
    return (f"- {_ref(t.hamburg, 0, 'the hamburger reference point')} within 8 cm horizontally of the tray point {_p(a)};\n"
            f"- {_ref(t.frenchfries, 0, 'the fries reference point')} within 8 cm horizontally of the tray point {_p(b)};\n"
            f"- {OPEN}.")


def _place_object_scale(t):
    s = _fp(t.scale, 0)
    return (f"- the object's centre within 3.5 cm horizontally of the scale point {_p(s)} and not lower than "
            f"z = {s[2] - 0.01:.3f} (it lies on the scale);\n- the {_arm(t)} gripper open at the end.")


def _stamp_seal(t):
    tp, _ = _pose(t.target)
    return f"- the seal's centre within 1 cm in x and in y of the target mark's centre {_p(tp)};\n- {OPEN}."


TASKS = {
    "dump_bin_bigbin": _dump_bin_bigbin, "handover_block": _handover_block, "move_can_pot": _move_can_pot,
    "move_pillbottle_pad": _move_pillbottle_pad, "place_dual_shoes": _place_dual_shoes, "place_shoe": _place_shoe,
    "place_phone_stand": _place_phone_stand, "put_bottles_dustbin": _put_bottles_dustbin,
    "put_object_cabinet": _put_object_cabinet, "rotate_qrcode": _rotate_qrcode, "scan_object": _scan_object,
    "adjust_bottle": _adjust_bottle, "pick_dual_bottles": _pick_bottles, "pick_diverse_bottles": _pick_bottles,
    "place_can_basket": _place_can_basket, "place_object_basket": _place_object_basket,
    "place_cans_plasticbox": _place_cans_plasticbox, "place_fan": _place_fan, "place_mouse_pad": _place_mouse_pad,
    "stack_bowls_two": _stack_bowls_two, "stack_bowls_three": _stack_bowls_three, "turn_switch": _turn_switch,
    "hanging_mug": _hanging_mug, "lift_pot": _lift_pot, "move_stapler_pad": _move_stapler_pad,
    "open_laptop": _open_laptop, "open_microwave": _open_microwave, "place_bread_skillet": _place_bread_skillet,
    "place_burger_fries": _place_burger_fries, "place_object_scale": _place_object_scale, "stamp_seal": _stamp_seal,
}
