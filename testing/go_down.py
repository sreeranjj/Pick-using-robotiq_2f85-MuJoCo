# view_move_down_20cm.py
from dm_control import mjcf, viewer
from dm_env import specs, TimeStep
import numpy as np

# ----- config: change only if your names differ -----
XML         = "./robotiq/pick_scene.xml"   # your scene file
BASE_BODY   = "base"
MOCAP_NAME  = "gripper_target"      # mocap welded to base (optional)
FREE_JOINT  = "base_free"           # free joint on base (optional)
MOVE_DIST   = 0.9                 # 20 cm downward
MOVE_TIME   = 5.0                 # seconds to complete the move

# ----------------------------------------------------
physics = mjcf.Physics.from_mjcf_model(mjcf.from_path(XML))
nd, nm = physics.named.data, physics.named.model

def has_mocap():
    try:
        _ = nd.mocap_pos[MOCAP_NAME]
        return True
    except KeyError:
        return False

def has_free():
    try:
        _ = nm.jnt_qposadr[FREE_JOINT]
        return True
    except KeyError:
        return False

def set_base_pose(pos_xyz, quat_wxyz):
    """Apply pose via mocap or free joint."""
    if has_mocap():
        nd.mocap_pos[MOCAP_NAME]  = pos_xyz
        nd.mocap_quat[MOCAP_NAME] = quat_wxyz
    elif has_free():
        i = int(nm.jnt_qposadr[FREE_JOINT])
        physics.data.qpos[i:i+4]   = quat_wxyz  # [qw qx qy qz]
        physics.data.qpos[i+4:i+7] = pos_xyz
    else:
        raise RuntimeError(
            f"No mobility found. Add a mocap body '{MOCAP_NAME}' welded to '{BASE_BODY}', "
            f"or a free joint '{FREE_JOINT}' under '{BASE_BODY}'."
        )

# simple easing for smooth motion
def smoothstep(a):
    a = np.clip(a, 0.0, 1.0)
    return 3*a*a - 2*a*a*a

# -------- a minimal dm_env Environment for the viewer --------
class MoveDownEnv:
    def __init__(self, physics):
        self.physics = physics
        self._action_spec = specs.BoundedArray(shape=(1,), dtype=np.float32, minimum=-1.0, maximum=1.0)
        self._t0 = None
        self._pos0 = None
        self._quat0 = None

    def action_spec(self):
        return self._action_spec

    def reset(self):
        self.physics.reset()
        # cache starting pose from the current base body
        self._pos0 = nd.xpos[BASE_BODY].copy()
        self._quat0 = nd.xquat[BASE_BODY].copy()
        # make sure mocap starts at the same pose (if present)
        try:
            set_base_pose(self._pos0, self._quat0)
        except RuntimeError as e:
            print(e)  # still let viewer open, but it won't move
        self._t0 = self.physics.data.time
        return TimeStep(step_type=0, reward=0.0, discount=1.0, observation={})

    def step(self, action):
        # progress from 0 -> 1 over MOVE_TIME seconds (based on sim time)
        t = self.physics.data.time - (self._t0 or 0.0)
        a = smoothstep(min(1.0, t / MOVE_TIME))
        target = self._pos0.copy()
        target[2] = self._pos0[2] - MOVE_DIST * a  # move down in z

        # apply pose, then step physics once
        try:
            set_base_pose(target, self._quat0)
        except RuntimeError as e:
            # no mobility available; do nothing
            pass

        self.physics.step()
        return TimeStep(step_type=1, reward=0.0, discount=1.0, observation={})

# dummy policy (viewer requires one); we ignore actions
def policy(ts):
    return np.zeros((1,), dtype=np.float32)

if __name__ == "__main__":
    env = MoveDownEnv(physics)
    viewer.launch(env, policy=policy)
