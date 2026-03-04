# move_horizontal_50cm.py
from dm_control import mjcf, viewer
from dm_env import specs, TimeStep
import numpy as np

# --- edit if your names/paths differ ---
XML        = "./robotiq/pick_scene.xml"  # your main XML
BASE_BODY  = "base"
FREE_JOINT = "base_free"
AXIS       = 0       # 0: +X, 1: +Y
DIST       = 0.50       # meters to move horizontally
MOVE_TIME  = 3.0        # seconds for the move
STEP_CLAMP = 0.02       # max per-step move (stability)
# ---------------------------------------

physics = mjcf.Physics.from_mjcf_model(mjcf.from_path(XML))
nd, nm = physics.named.data, physics.named.model

def has_free():
    try:
        _ = nm.jnt_qposadr[FREE_JOINT]
        return True
    except KeyError:
        return False

def set_base_pose(pos_xyz, quat_wxyz):
    """Write free-joint qpos and zero qvel for stability."""
    if not has_free():
        raise RuntimeError(f"Missing free joint '{FREE_JOINT}'.")
    i  = int(nm.jnt_qposadr[FREE_JOINT])
    vi = int(nm.jnt_dofadr[FREE_JOINT])
    physics.data.qpos[i:i+4]   = quat_wxyz       # [qw qx qy qz]
    physics.data.qpos[i+4:i+7] = pos_xyz         # [x y z]
    physics.data.qvel[vi:vi+6] = 0.0             # zero 3 ang + 3 lin

def smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return 3*u*u - 2*u*u*u

class HorizOnlyEnv:
    def __init__(self, physics):
        self.physics = physics
        self._action_spec = specs.BoundedArray(shape=(1,), dtype=np.float32, minimum=-1., maximum=1.)
        self._t0 = None
        self._pos0 = None
        self._quat0 = None

    def action_spec(self): return self._action_spec

    def reset(self):
        self.physics.reset()
        self._pos0  = nd.xpos[BASE_BODY].copy()
        self._quat0 = nd.xquat[BASE_BODY].copy()
        set_base_pose(self._pos0, self._quat0)
        self._t0 = self.physics.data.time
        return TimeStep(step_type=0, reward=0., discount=1., observation={})

    def step(self, action):
        # 0->1 progress in MOVE_TIME
        t = self.physics.data.time - (self._t0 or 0.0)
        a = smoothstep(min(1.0, t / MOVE_TIME))

        # target = start pose + horizontal offset
        target = self._pos0.copy()
        desired = self._pos0[AXIS] + DIST * a
        # clamp per-step change for stability
        current = nd.xpos[BASE_BODY][AXIS]
        step = np.clip(desired - current, -STEP_CLAMP, STEP_CLAMP)
        target[AXIS] = current + step

        set_base_pose(target, self._quat0)
        self.physics.step()
        return TimeStep(step_type=1, reward=0., discount=1., observation={})

def policy(_):  # viewer needs a policy; not used
    return np.zeros((0,), dtype=np.float32)

if __name__ == "__main__":
    env = HorizOnlyEnv(physics)
    viewer.launch(env, policy=policy)
