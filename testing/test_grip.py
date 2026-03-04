from dm_control import mjcf, viewer
from dm_env import specs, TimeStep
import numpy as np

# ---- Names used in the scene (change if different) ----
MOCAP_NAME = 'gripper_target'   # mocap body welded to gripper base
PEG_SITE   = 'peg_origin'       # site on the peg
GRIP_ACT   = 'grip_servo'       # position actuator on the tendon

class SimpleEnv:
    def __init__(self, physics):
        self.physics = physics
        self.nd = physics.named.data
        self.nm = physics.named.model

        # action spec uses the real actuator ctrlrange
        lo, hi = self.nm.actuator_ctrlrange[GRIP_ACT]
        self._action_spec = specs.BoundedArray(
            shape=(physics.model.nu,), dtype=np.float32,
            minimum=lo, maximum=hi
        )

        # cache some targets (tune as needed)
        self.hover_z  = 0.32   # safe height
        self.grasp_z  = 0.26   # grasp height
        self.t_hover  = 1.5    # seconds to hover over peg
        self.t_desc   = 1.5    # seconds to descend

        # sanity flags (don’t crash if names missing)
        self.has_mocap = MOCAP_NAME in self.nd.mocap_pos.axes.row.names
        self.has_peg   = PEG_SITE   in self.nd.site_xpos.axes.row.names

    def reset(self):
        self.physics.reset()
        # start with hand over the table center if mocap available
        if self.has_mocap:
            self.nd.mocap_pos[MOCAP_NAME]  = [0.25, 0.00, self.hover_z]
            self.nd.mocap_quat[MOCAP_NAME] = [1, 0, 0, 0]
        return TimeStep(step_type=0, reward=0.0, discount=1.0, observation={})

    def _smoothstep(self, a):
        a = np.clip(a, 0.0, 1.0)
        return 3*a*a - 2*a*a*a

    def _drive_base_toward_peg(self):
        """Move gripper base (mocap) above peg, then descend."""
        if not (self.has_mocap and self.has_peg):
            return  # nothing to do; still allows finger closing

        t = self.physics.data.time
        peg = self.nd.site_xpos[PEG_SITE]     # [x, y, z]
        xy = peg[:2]

        if t < self.t_hover:
            z = self.hover_z
        else:
            # ease from hover_z to grasp_z across t_desc
            alpha = self._smoothstep((t - self.t_hover) / self.t_desc)
            z = self.hover_z - (self.hover_z - self.grasp_z) * alpha

        self.nd.mocap_pos[MOCAP_NAME]  = [xy[0], xy[1], z]
        self.nd.mocap_quat[MOCAP_NAME] = [1, 0, 0, 0]  # world-up

    def step(self, action):
        # NEW: move the base a little each step
        self._drive_base_toward_peg()

        # existing: set finger control and step physics
        self.physics.set_control(action)
        self.physics.step()
        return TimeStep(step_type=1, reward=0.0, discount=1.0, observation={})

    def action_spec(self):
        return self._action_spec

# ----- Load model / build env -----
model = mjcf.from_path("./robotiq/pick_scene.xml")
physics = mjcf.Physics.from_mjcf_model(model)
env = SimpleEnv(physics)

# ----- Finger policy: gentle ramp close within actuator range -----
lo, hi = physics.named.model.actuator_ctrlrange[GRIP_ACT]
RAMP_SEC = 3.0  # increase for slower close

def policy(timestep):
    t = physics.data.time

    # 1) Move the gripper base toward the peg: hover -> descend
    nd = physics.named.data
    peg_xy = nd.site_xpos['peg_origin'][:2]   # requires a site on the peg
    print("pegxy", peg_xy)
    H0, H1 = 0.50, 0.26                       # start height -> grasp height
    DUR = 2.0                                 # seconds to descend
    a = min(1.0, t / DUR)
    z = H0 + (H1 - H0) * (3*a*a - 2*a*a*a)    # smoothstep

    nd.mocap_pos['gripper_target']  = [peg_xy[0], peg_xy[1], z]
    nd.mocap_quat['gripper_target'] = [1, 0, 0, 0]

    # 2) Close fingers smoothly within actual ctrlrange
    lo, hi = physics.named.model.actuator_ctrlrange['grip_servo']
    RAMP = 3.0
    ac = min(1.0, t / RAMP)
    ac = 3*ac*ac - 2*ac*ac*ac
    u = lo + (hi - lo) * ac
    return np.array([u], dtype=np.float32)


viewer.launch(env, policy=policy)
