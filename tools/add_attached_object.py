#!/usr/bin/env python
"""Add an `attached_object` link to the cuRobo robot descriptions of the two arms.

    python add_attached_object.py <src_dir> <dst_dir> [n_spheres]

Reads curobo_{left,right}.yml (RoboTwin's files with the asset path filled in) from src_dir and writes the same
files to dst_dir with what cuRobo needs to carry a held object through collision checks (as its own franka.yml does):
  * extra_links: a fixed link `attached_object` on the arm's end link (identity transform), so spheres given in the
    end link's frame move with the hand;
  * extra_collision_spheres: n_spheres placeholders on it (radius -10 = switched off until something is attached);
  * collision_link_names / self_collision_buffer: the new link;
  * self_collision_ignore: the held object against the hand it sits in (wrist link 5, end link 6, fingers, wrist camera).
Kinematics, joint order and every other sphere stay as they were, so the batched IK built from the same file is unchanged.
"""
import os
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 24
os.makedirs(dst, exist_ok=True)
for side, p, cam in (("left", "fl", "left_camera"), ("right", "fr", "right_camera")):
    t = open(os.path.join(src, f"curobo_{side}.yml")).read()
    assert "attached_object" not in t, "already patched"

    def sub(pattern, repl, count=1):
        global t
        t, k = re.subn(pattern, repl, t, count=count, flags=re.S)
        assert k == count, (side, pattern, k)

    # first list with the camera is collision_link_names (mesh_link_names comes later and stays as it is)
    sub(rf'("{cam}"\n)(\s*\])', rf'"{cam}",\n        "attached_object"\n\2')
    sub(r"extra_collision_spheres: \{\}", f'extra_collision_spheres: {{"attached_object": {n}}}')
    sub(rf'"{p}_link5": \["{p}_link6", "{p}_link7", "{cam}", "{p}_link8"\]',
        f'"{p}_link5": ["{p}_link6", "{p}_link7", "{cam}", "{p}_link8", "attached_object"]')
    sub(rf'"{p}_link6": \["{p}_link7", "{cam}", "{p}_link8"\]',
        f'"{p}_link6": ["{p}_link7", "{cam}", "{p}_link8", "attached_object"]')
    sub(rf'"{p}_link7": \["{p}_link8", "{cam}"\]',
        f'"{p}_link7": ["{p}_link8", "{cam}", "attached_object"],\n'
        f'        "{p}_link8": ["attached_object"],\n        "{cam}": ["attached_object"]')
    sub(rf'("{cam}": 0.00)(\n)', r'\1,\n        "attached_object": 0.00\2')
    sub(r"extra_links: null",
        f'extra_links: {{"attached_object": {{"parent_link_name": "{p}_link6", "link_name": "attached_object",\n'
        f'      "fixed_transform": [0, 0, 0, 1, 0, 0, 0], "joint_type": "FIXED", "joint_name": "attach_joint"}}}}')
    open(os.path.join(dst, f"curobo_{side}.yml"), "w").write(t)
    print("wrote", os.path.join(dst, f"curobo_{side}.yml"))
