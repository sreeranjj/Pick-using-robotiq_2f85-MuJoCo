from dm_control import mjcf, viewer
from dm_env import specs, TimeStep
import numpy as np
 
class SimpleEnv:
    def __init__(self, physics):
        self.physics = physics
        self._action_spec = specs.BoundedArray(
            shape=(physics.model.nu,), dtype=np.float32, 
            minimum=0.0, maximum=255.0)
 
    def reset(self):
        self.physics.reset()
        return TimeStep(
            step_type=0,  # FIRST
            reward=0.0,
            discount=1.0,
            observation={}
        )
 
    def step(self, action):
        self.physics.set_control(action)
        self.physics.step()
        return TimeStep(
            step_type=1,
            reward=0.0,
            discount=1.0,
            observation={}
        )
 
    def action_spec(self):
        return self._action_spec
 
model = mjcf.from_path("./robotiq/pick_scene.xml")
physics = mjcf.Physics.from_mjcf_model(model)
env = SimpleEnv(physics)
 
# def policy(timestep):
#     print(timestep)
#     return np.array([0.5], dtype=np.float32)

def policy(timestep):
    t = physics.data.time
    u8 = 255; #1000 * min(1.0, t /5.0)  # ramp to 250 over 1s
    return np.array([u8], dtype=np.float32)
 
viewer.launch(env, policy=policy)