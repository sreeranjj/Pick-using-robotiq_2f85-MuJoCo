from dm_control import mjcf, viewer
from dm_env import specs, TimeStep
import numpy as np

XML = "./robotiq/pick_scene.xml"
BASE_BODY  = "base"
MOCAP_NAME = "gripper_target"
X_OFFSET   = 0.05
Z_LIFT     = 0.8

def quat_mul(q2, q1):
    # Hamilton product, quats are [w, x, y, z]
    w2,x2,y2,z2 = q2
    w1,x1,y1,z1 = q1
    return np.array([
        w2*w1 - x2*x1 - y2*y1 - z2*z1,
        w2*x1 + x2*w1 + y2*z1 - z2*y1,
        w2*y1 - x2*z1 + y2*w1 + z2*x1,
        w2*z1 + x2*y1 - y2*x1 + z2*w1
    ], dtype=np.float64)

def quat_normalize(q):
    return q / np.linalg.norm(q)

def axis_angle_to_quat(axis, angle_rad):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    half = angle_rad * 0.5
    s = np.sin(half)
    return np.array([np.cos(half), axis[0]*s, axis[1]*s, axis[2]*s], dtype=np.float64)

physics = mjcf.Physics.from_mjcf_model(mjcf.from_path(XML))
nd, nm = physics.named.data, physics.named.model

class TeleportEnv:
    def __init__(self, physics):
        self.physics = physics
        self._action_spec = specs.BoundedArray(shape=(1,), dtype=np.float32, minimum=0.0, maximum=255.0)
        self._pos0 = None
        self._quat0 = None
        self._flipped_quat = None

    def action_spec(self):
        return self._action_spec

    def reset(self):
        self.physics.reset()
        # Cache current base pose
        self._pos0  = nd.xpos[BASE_BODY].copy()
        self._quat0 = nd.xquat[BASE_BODY].copy()   # [w,x,y,z]

        # Put mocap at the same pose to avoid snap
        nd.mocap_pos[MOCAP_NAME]  = self._pos0

        # === Flip 180° about X ===
        q_flip_x180 = axis_angle_to_quat([1,0,0], np.pi)  # [0,1,0,0]

        # Apply RELATIVE to current orientation.
        # Try either order depending on desired frame:
        #   local-frame (about gripper's X): q_new = q0 * q_flip
        q_new_local = quat_normalize(quat_mul(self._quat0, q_flip_x180))
        #   world-frame (about world X):     q_new = q_flip * q0
        # q_new_world = quat_normalize(quat_mul(q_flip_x180, self._quat0))

        nd.mocap_quat[MOCAP_NAME] = q_new_local
        self._flipped_quat = q_new_local

        # Make weld/equality constraints take effect immediately
        self.physics.forward()

        return TimeStep(0, 0.0, 1.0, {})

    def step(self, action):
        # Keep position update (doesn't touch orientation)
        target = self._pos0.copy()
        target[0] += X_OFFSET
        target[2] += Z_LIFT
        nd.mocap_pos[MOCAP_NAME] = target

        # Preserve the flipped orientation (don’t overwrite!)
        nd.mocap_quat[MOCAP_NAME] = self._flipped_quat

        self.physics.forward()
        self.physics.set_control(action)
        self.physics.step()
        return TimeStep(1, 0.0, 1.0, {})

def policy(_):
    return 120

env = TeleportEnv(physics)
viewer.launch(env, policy=policy)
