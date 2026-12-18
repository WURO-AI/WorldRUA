"""Placement skills: whole procedures built from the contact primitives (rsr.contact), observed targets and the
release gate (rsr.skills.placement). Programs reach them through `skills` (rsr.sdk.Skills).

    container      seat an object in an observed top-open cavity, with a route checked before pickup and after lift
    drawer         extend or close an observed sliding drawer
    stepwise       short checked motions with a new depth observation between them
    side_opening   routes of a carried object into a side opening, insertion, supported push
    seating        guarded seating of a held payload at an observed opening
"""
