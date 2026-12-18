"""Module boundaries and interface rules used by tools/check_structure.py.

See docs/ARCHITECTURE.md for the layer definitions.
"""

FRONT = "front"      # what stays directly in rsr/: daemon, sdk, cli, record, images, checkup, selfcheck

# The module of a file: the first matching prefix of its path under rsr/. Anything else is FRONT.
LAYOUT = [
    ("base/", "base"), ("platforms/", "platforms"), ("state/", "state"), ("perception/", "perception"),
    ("motion/", "motion"), ("execution/", "execution"), ("runtime/", "runtime"), ("primitives/", "primitives"),
    ("skills/", "skills"),
    ("scene_memory/", "scene_memory"),     # off unless --scene (rsr/scene_memory/__init__.py)
]

# Rule 1: what each module may import.
ALLOWED = {
    "base": [],
    "platforms": ["base"],
    "state": ["base"],
    "perception": ["base", "state"],
    "motion": ["base", "state"],
    "execution": ["base", "state", "motion"],
    "runtime": ["base", "state", "perception", "motion", "execution"],
    "primitives": ["base", "state", "perception", "motion", "execution", "runtime"],
    "skills": ["base", "state", "perception", "motion", "execution", "runtime", "primitives"],
    "scene_memory": ["base", "state", "perception"],
    "front": ["base", "platforms", "state", "perception", "motion", "execution", "runtime", "primitives", "skills",
              "scene_memory"],
}

# Rule 3 applies to these: the skeleton knows no particular operation or object.
SKELETON = ["base", "state", "perception", "motion", "execution", "runtime", "primitives",
            "scene_memory"]      # scene memory, above the skeleton, knows no particular operation either

# Skills (files directly under skills/) that may import each other. skills/placement/ is shared by all of them.
SKILL_LINKS = [
    ("skills/stepwise.py", "skills/container.py"),
    ("skills/container.py", "skills/stepwise.py"),
    ("skills/seating.py", "skills/side_opening.py"),
]

# Optional ownership overrides for functions and class members.
TOP_HOMES = {}      # file -> module -> its top-level names
HOMES = {}          # class -> module -> its methods and attributes

# ---------------------------------------------------------------------------------------------- reading the code
# What a name conventionally holds, when nothing in the function says otherwise.
RECEIVERS = {"ctx": "Ctx", "H": "Harness", "harness": "Harness", "twin": "Twin", "tw": "Twin", "hand": "Arm",
             "model": "WorldModel", "geo": "Geo"}
# The class of X.attr when X is of the first class (X may be self).
ATTR_CLASS = {
    ("Ctx", "H"): "Harness", ("Ctx", "geo"): "Geo", ("Ctx", "skills"): "Skills",
    ("Arm", "ctx"): "Ctx", ("ArmPrimitives", "ctx"): "Ctx", ("Geo", "ctx"): "Ctx", ("Skills", "ctx"): "Ctx",
    ("Harness", "twin"): "Twin", ("Harness", "model"): "WorldModel", ("Harness", "rec"): "Recorder",
    ("Harness", "images"): "Images",
    ("Images", "h"): "Harness",
}
# The class of X.attr[...] when X is of the first class.
ITEM_CLASS = {("Ctx", "arms"): "Arm"}
# Classes whose members are all visible to this scan: an attribute of theirs that is defined nowhere is reported.
CHECKED = ["Ctx", "Harness", "Geo", "Arm", "ArmPrimitives", "Skills", "WorldModel", "Twin", "Images"]
# Members the scan cannot see being defined.
DYNAMIC = {
    "Geo": ["unit", "make_T", "inv", "frame", "shift", "rot", "rotate_about", "arc", "transform", "angle_between",
            "rot_angle"],                                  # copied from geom in Geo.__init__ (setattr in a loop)
    "Harness": ["images", "policy", "variant", "auto_inspect", "trace_push_boundaries"],
}

# ------------------------------------------------------------------------------------------------------- rule 3
# Words that name a particular operation or object. Checked in identifiers and string constants, not in comments.
VOCAB = ["placement", "placements", "drawer", "drawers", "door", "doors", "microwave", "appliance", "appliances",
         "tray", "trays", "seating", "enclosure", "enclosures", "shallow", "contained"]
# (module, word) pairs accepted on purpose; each needs its reason next to it.
VOCAB_ALLOW = []
# Strings the skeleton holds although they contain such a word (the first 60 characters of each), with the reason.
_SPEC_KEY = "a key of the platform's spec() (rsr/platforms/base.py); the platform interface is not part of this split"
_MESSAGE = "a message the agent reads; kept word for word so that replies do not change"
VOCAB_ALLOW_TEXT = {
    "placement": _SPEC_KEY,
    "appliance_keywords": _SPEC_KEY,
    "held payload: use arm.release_at(entity, geo.placement_targe": _MESSAGE,
    " This surface stays in collision checks during placement. Ch": _MESSAGE,
    "appliance is not visible in the static model": _MESSAGE,
    "need appliance point cloud": _MESSAGE,
    "need an upright appliance proxy": _MESSAGE,
    "the two faces are parallel: the door has not turned enough t": _MESSAGE,
    "placement of ": _MESSAGE,
    "placement search budget reached; try a different observed si": _MESSAGE,
    " placements; the ": _MESSAGE,
}

# ------------------------------------------------------------------------------------------------------- rule 4
# Names other code imports from these files (external variants, the runner and launch scripts).
COMPAT_NAMES = {
    "rsr/daemon.py": ["Harness", "_jpeg", "main"],
    "rsr/sdk.py": ["DEFAULT_POLICY", "run_program"],
    "rsr/images.py": ["attach", "Images"],
    "rsr/record.py": ["Recorder"],
    "rsr/cli.py": ["call", "main"],
    "rsr/selfcheck.py": [],
    "rsr/platforms/libero.py": ["Libero", "W_ROT"],
    "runner/run_episode.py": ["main", "Robot"],
}
# Harness members used by external variants.
COMPAT_MEMBERS = {
    "Harness": ["handle", "clock", "elapsed", "wall", "_overhead", "info", "look", "sync_held",
                "real", "spec", "task_name", "seed", "run_dir", "fixed_cams", "cams", "t_start", "latched_clock",
                "success", "time_limit", "debug", "timeline", "overhead0", "timed_out", "criteria", "rec",
                "images", "boot_s", "study", "policy"],
}
# What an agent program can call. A name that disappears from here breaks programs and the manuals in agent/.
AGENT_API = {
    "Arm": ["pose", "gap", "holding", "reachable", "move", "lift", "move_rel", "back_off", "home", "follow", "open",
            "release_at", "guide", "verify_place", "close"],
    "Geo": ["grasps", "side_cavity", "point", "entry_routes", "floor_target", "opening_target", "placement_target",
            "solve_side_place", "solve_place", "solve_tilt", "put_down_pose", "solve_handover", "look_at",
            "reachable", "find_path", "fit", "goal", "align", "hinge_from_planes", "held_points", "why", "spent", "grasp_note",
            "unit", "make_T", "inv", "frame", "shift", "rot", "rotate_about", "arc", "transform", "angle_between",
            "rot_angle"],
    "Skills": ["handover", "place_contained", "place_shallow", "close_drawer", "extend_drawer", "seat", "insert",
               "advance_on_support"],
}
# The function that builds the namespace of an agent program, and the names it must hold.
NAMESPACE_AT = ("rsr/sdk.py", None, "namespace")
NAMESPACE_KEYS = ["np", "point", "arms", "M", "geo", "skills", "look", "inspect", "print", "log", "Stop", "MODE",
                  "table_z", "gripper"]
