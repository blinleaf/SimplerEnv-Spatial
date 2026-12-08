"""Spatial words in the robot base frame, following the SpaVLA annotation convention.

The annotation prompts and scene graphs used for training define directions in the
robot base frame: +x is "front" (farther along the robot's facing direction, i.e.
away from the robot) and -x is "behind" (nearer the robot); +y is left. "A is in
front of B" therefore means A is the farther of the two, the opposite of the
camera-depth reading used by the v0/v1 incremental tasks.

A hypothetical "After the camera turns left/right by 90 degrees" is an in-place yaw
of the robot-side observer, mapped with the same discrete table as the annotator
(``_camera_relation_after_turn``); components within the 3 cm deadband are dropped.
"""
DEADBAND_M = 0.03
TURN_MAP = {
    'right': {'front': 'left', 'left': 'behind', 'behind': 'right', 'right': 'front'},
    'left': {'front': 'right', 'left': 'front', 'behind': 'left', 'right': 'behind'},
}
PHRASES = {
    'front': 'in front of', 'behind': 'behind', 'left': 'to the left of', 'right': 'to the right of',
    'front-left': 'in front-left of', 'front-right': 'in front-right of',
    'behind-left': 'behind-left of', 'behind-right': 'behind-right of',
}


def base_delta(env, actor, reference):
    """(forward, left) offset in metres of ``actor`` from ``reference`` in the robot base frame."""
    inverse = env.agent.robot.pose.inv()
    a = (inverse * actor.pose.transform(actor.cmass_local_pose)).p
    r = (inverse * reference.pose.transform(reference.cmass_local_pose)).p
    return float(a[0] - r[0]), float(a[1] - r[1])


def components(forward, left, deadband=DEADBAND_M):
    parts = []
    if abs(forward) > deadband:
        parts.append('front' if forward > 0 else 'behind')
    if abs(left) > deadband:
        parts.append('left' if left > 0 else 'right')
    return parts


def turned(parts, turn):
    return [TURN_MAP[turn][part] for part in parts]


def code(parts):
    depth = next((p for p in parts if p in ('front', 'behind')), None)
    lateral = next((p for p in parts if p in ('left', 'right')), None)
    return f'{depth}-{lateral}' if depth and lateral else (depth or lateral)


def phrase(parts):
    return PHRASES[code(parts)]


def satisfies(candidate_parts, relation_parts):
    """A candidate satisfies a relation when it has every component of that relation."""
    return set(relation_parts) <= set(candidate_parts)
