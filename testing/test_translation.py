from dm_control import mjcf, viewer
from dm_env import specs, TimeStep
import numpy as np

XML = "./robotiq/pick_scene.xml"
PEG_SITE   = "peg_origin"
BASE_BODY  = "base"
MOCAP_NAME = "gripper_target"
X_OFFSET   = 0.050    # +5 cm along X
Z_LIFT     = 0.010    # +1 cm up to avoid table/cuboid sit

physics = mjcf.Physics.from_mjcf_model(mjcf.from_path(XML))
nd, nm = physics.named.data, physics.named.model

class TeleportEnv:
    def __init__(self, physics):
        self.physics = physics
        self._action_spec = specs.BoundedArray(shape=(1,), dtype=np.float32, minimum=0.0, maximum=255.0)
        self._pos0 = None
        self._quat0 = None

    def action_spec(self):
        return self._action_spec

    def reset(self):
        self.physics.reset()
        # start mocap at current base pose (avoid snap)
        self._pos0  = nd.xpos[BASE_BODY].copy()
        self._quat0 = nd.xquat[BASE_BODY].copy()
        nd.mocap_pos[MOCAP_NAME]  = self._pos0
        nd.mocap_quat[MOCAP_NAME] = self._quat0
        return TimeStep(0, 0.0, 1.0, {})

    def step(self, action):
        # hold translated pose every step
        target = self._pos0.copy()
        target[0] += X_OFFSET
        target[2] += Z_LIFT
        nd.mocap_pos[MOCAP_NAME]  = target
        nd.mocap_quat[MOCAP_NAME] = [0, 0, 0, 1]#self._quat0
        
        self.physics.named.data.mocap_pos['target_object1'] = [2, 2, 1]
        self.physics.forward()

        peg  = nd.site_xpos[PEG_SITE]
        grip = nd.xpos[BASE_BODY]
        dist = float(np.linalg.norm(peg - grip))
        print(f"{dist:.4f}")
        
        self.physics.set_control(action)

        self.physics.step()
        return TimeStep(1, 0.0, 1.0, {})

def policy(_):
    return 120

env = TeleportEnv(physics)
viewer.launch(env, policy=policy)
