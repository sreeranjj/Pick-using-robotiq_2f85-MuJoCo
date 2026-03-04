from dm_control import mjcf, viewer
from dm_env import specs, TimeStep
import numpy as np

XML = "./robotiq/pick_scene.xml"
PEG_SITE   = "peg_origin"
BASE_BODY  = "base"
MOCAP_NAME = "gripper_target"

physics = mjcf.Physics.from_mjcf_model(mjcf.from_path(XML))
nd, nm = physics.named.data, physics.named.model

class TaskSequenceEnv:
    def __init__(self, physics):
        self.physics = physics
        self._action_spec = specs.BoundedArray(shape=(1,), dtype=np.float32, minimum=0.0, maximum=255.0)
        self._pos0 = None
        self._quat0 = None
        
        # Define task sequence
        self.tasks = [
            {"pos": [0.1, 0, 0.15], "grip": 0,   "duration": 2.0, "name": "approach"},
            {"pos": [0.1, 0, 0.12], "grip": 0,   "duration": 1.0, "name": "descend"},
            {"pos": [0.1, 0, 0.12], "grip": 180, "duration": 1.5, "name": "grasp"},
            {"pos": [0.1, 0, 0.2],  "grip": 180, "duration": 1.5, "name": "lift"},
            {"pos": [0.3, 0, 0.2],  "grip": 180, "duration": 3.0, "name": "transport"},
            {"pos": [0.3, 0, 0.12], "grip": 180, "duration": 1.0, "name": "place_down"},
            {"pos": [0.3, 0, 0.12], "grip": 0,   "duration": 1.0, "name": "release"},
        ]
        
        self.current_task = 0
        self.task_timer = 0.0
        self.dt = float(self.physics.model.opt.timestep)
 # simulation timestep
        
    def action_spec(self):
        return self._action_spec

    def reset(self):
        self.physics.reset()
        self.start_pos = np.array(self.tasks[0]["pos"], dtype=float)
        self._pos0 = nd.xpos[BASE_BODY].copy()
        self._quat0 = nd.xquat[BASE_BODY].copy()
        
        # Start at first task position
        nd.mocap_pos[MOCAP_NAME] = self.tasks[0]["pos"]
        nd.mocap_quat[MOCAP_NAME] = [1, 0, 0, 0]
        
        self.current_task = 0
        self.task_timer = 0.0
        
        return TimeStep(0, 0.0, 1.0, {})

    def step(self, action):
        task = self.tasks[self.current_task]
        
        # Set mocap position and gripper command
        nd.mocap_pos[MOCAP_NAME] = task["pos"]
        nd.mocap_quat[MOCAP_NAME] = [1, 0, 0, 0]
        
        # Use task's gripper command instead of action
        gripper_cmd = [task["grip"]]
        
        self.physics.forward()
        self.physics.set_control(gripper_cmd)
        self.physics.step()
        
        # Update task timing
        self.task_timer += self.dt
        
        # Check if task is complete
        if self.task_timer >= task["duration"]:
            self.current_task = (self.current_task + 1) % len(self.tasks)
            self.task_timer = 0.0
            print(f"Starting task: {self.tasks[self.current_task]['name']}")
        
        # Debug info
        grip_pos = nd.xpos[BASE_BODY]
        print(f"Task: {task['name']}, Pos: {grip_pos}, Grip: {task['grip']}")
        
        return TimeStep(1, 0.0, 1.0, {})

def policy(_):
    return [0]  # Not used since gripper is controlled by task

env = TaskSequenceEnv(physics)
viewer.launch(env, policy=policy)