from dm_control import mjcf, viewer
from dm_env import specs, TimeStep
import numpy as np
import cv2
import time

XML = "./robotiq/pick_scene.xml"
PEG_SITE   = "peg_origin"
BASE_BODY  = "base"
MOCAP_NAME = "gripper_target"
BLOCK_SITE = "block_origin"

RISE_Z_OFFSET = 0.5
DESCEND_Z     = 0.32
DESCEND_BLOCK = 0.48
PEG_Z_OFFSET  = 0.01

physics = mjcf.Physics.from_mjcf_model(mjcf.from_path(XML))
nd, nm = physics.named.data, physics.named.model

def smoothstep(x: float) -> float:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)

class TaskSequenceEnv:
    def __init__(self, physics, frame_skip: int = 1):
        self.physics = physics
        self._action_spec = specs.BoundedArray(shape=(1,), dtype=np.float32, minimum=0.0, maximum=255.0)
        self._frame_skip = frame_skip  

        self._pos0 = nd.xpos[BASE_BODY].copy()
        self._quat0 = nd.xquat[BASE_BODY].copy()
        print("I AM INSIDE INITIALITAIONS!!!!!")

        self.start = nd.mocap_pos[MOCAP_NAME].copy()      # gripper's current origin
        self.peg   = nd.site_xpos[PEG_SITE].copy()        # peg's world position
        OFFSET_Y = -0.04
        self.peg[1] += OFFSET_Y
        self.block = nd.site_xpos[BLOCK_SITE].copy()

        print("peg site:", self.peg)

        self.current_task = 0
        self.task_timer = 0.0
        self.dt = float(self.physics.model.opt.timestep) 

    def action_spec(self):
        return self._action_spec

    def reset(self):
        print("INSIDE RESET !!!")
        self.physics.reset()
        self.physics.forward()

        peg = self.peg
        start = self.start
        block = self.block

        rise    = start + np.array([0.0, 0.0, RISE_Z_OFFSET])
        to_x    = np.array([peg[0], start[1], rise[2]])
        to_xy   = np.array([peg[0], peg[1],  rise[2]])

        descend = np.array([peg[0], peg[1], DESCEND_Z])
        grasp   = descend.copy()
        lift    = np.array([peg[0], peg[1], rise[2]])

        block_x  = np.array([block[0], rise[1], rise[2]])
        block_xy = np.array([block[0], block[1], rise[2]])
        offset = 0.02
        block_adjust = np.array([block[0], block[1] - offset, rise[2]])

        descend_block =  np.array([block[0], block[1] - offset, DESCEND_BLOCK])
        descend_offset = 0.01
        offset_2 = 0.008
        drop   = np.array([block[0], block[1] - offset, DESCEND_BLOCK - descend_offset])
        drop_2 = np.array([block[0], block[1] - offset, DESCEND_BLOCK - 2*descend_offset])
        drop_3 = np.array([block[0], block[1] - offset + offset_2, DESCEND_BLOCK - 2*descend_offset])
        drop_4 = np.array([block[0], block[1] - offset + offset_2, DESCEND_BLOCK - descend_offset])

        IDENTITY = [1, 0, 0, 0]
        FLIP_X   = [0, 1, 0, 0]

        self.tasks = [
            {"name": "rise",                     "pos": rise,          "quat": FLIP_X, "grip": 0,   "duration": 1.5},
            {"name": "flip",                     "pos": rise,          "quat": FLIP_X,   "grip": 0,   "duration": 1.0},
            {"name": "move_x_to_peg",            "pos": to_x,          "quat": FLIP_X,   "grip": 0,   "duration": 1.0},
            {"name": "move_y_to_peg",            "pos": to_xy,         "quat": FLIP_X,   "grip": 0,   "duration": 1.0},
            {"name": "descend",                  "pos": descend,       "quat": FLIP_X,   "grip": 0,   "duration": 1.0},
            {"name": "grasp",                    "pos": grasp,         "quat": FLIP_X,   "grip": 175, "duration": 1.0},
            {"name": "lift",                     "pos": lift,          "quat": FLIP_X,   "grip": 175, "duration": 3.0},
            {"name": "move_to_rise_after_grasp", "pos": lift,          "quat": FLIP_X,   "grip": 175, "duration": 5.0},
            {"name": "hold_at_rise",             "pos": lift,          "quat": FLIP_X,   "grip": 174, "duration": 5.0},
            {"name": "move_to_block_x",          "pos": block_x,       "quat": FLIP_X,   "grip": 175, "duration": 2.0},
            {"name": "move_to_block_y",          "pos": block_xy,      "quat": FLIP_X,   "grip": 175, "duration": 2.0},
            {"name": "move_to_block_closer",     "pos": block_adjust,  "quat": FLIP_X,   "grip": 175, "duration": 2.0},
            {"name": "descend_to_block",         "pos": descend_block, "quat": FLIP_X,   "grip": 175, "duration": 3.0},
            {"name": "hold_at_drop",             "pos": descend_block, "quat": FLIP_X,   "grip": 174, "duration": 5.0},
            {"name": "drop",                     "pos": drop,          "quat": FLIP_X,   "grip": 175, "duration": 3.0},
            {"name": "drop_2",                   "pos": drop_2,        "quat": FLIP_X,   "grip": 175, "duration": 2.0},
            {"name": "drop_3",                   "pos": drop_3,        "quat": FLIP_X,   "grip": 175, "duration": 2.0},
            {"name": "drop_3",                   "pos": drop_3,        "quat": FLIP_X,   "grip": 170, "duration": 2.0},
            {"name": "drop_3",                   "pos": drop_4,        "quat": FLIP_X,   "grip": 170, "duration": 2.0},
        ]

        nd.mocap_pos[MOCAP_NAME]  = self.tasks[0]["pos"]
        nd.mocap_quat[MOCAP_NAME] = [1, 0, 0, 0]

        self.current_task = 0
        self.task_timer = 0.0

        self.new_task_flag = True
        self.task_start_pos = nd.mocap_pos[MOCAP_NAME].copy()
        self.task_start_quat = nd.mocap_quat[MOCAP_NAME].copy()
        return TimeStep(0, 0.0, 1.0, {})

    def step(self, action):
        task = self.tasks[self.current_task]
        duration = float(task["duration"])

        if self.new_task_flag:
            self.task_start_pos  = nd.mocap_pos[MOCAP_NAME].copy()
            self.task_start_quat = nd.mocap_quat[MOCAP_NAME].copy()
            self.new_task_flag = False

        t = self.task_timer / max(duration, 1e-6)
        t = np.clip(t, 0.0, 1.0)
        if task.get("smooth", False):
            t = smoothstep(t)

        start_pos = self.task_start_pos
        target_pos = task["pos"]
        pos = (1.0 - t) * start_pos + t * target_pos

        nd.mocap_pos[MOCAP_NAME] = pos
        nd.mocap_quat[MOCAP_NAME] = task.get("quat", [1, 0, 0, 0])

        gripper_cmd = [task["grip"]]
        self.physics.forward()
        self.physics.set_control(gripper_cmd)
        self.physics.step()

        self.task_timer += self.dt

        if self.task_timer >= task["duration"]:
            self.current_task = (self.current_task + 1) % len(self.tasks)
            self.task_timer = 0.0
            self.new_task_flag = True
            print(f"Starting task: {self.tasks[self.current_task]['name']}")
            print(f"Position: {self.tasks[self.current_task]['pos']}")

        return TimeStep(1, 0.0, 1.0, {})

def policy(_):
    return [0]

class FrameSkipController:
    def __init__(self, initial=1, min_skip=1, max_skip=64):
        self.frame_skip = max(min_skip, int(initial))
        self.min_skip = min_skip
        self.max_skip = max_skip
        self.paused = False

    def faster(self):
        self.frame_skip = min(self.max_skip, max(self.min_skip, self.frame_skip * 2))
        print(f"[speed] frame_skip = {self.frame_skip} (≈ {self.frame_skip}×)")

    def slower(self):
        self.frame_skip = max(self.min_skip, self.frame_skip // 2)
        print(f"[speed] frame_skip = {self.frame_skip} (≈ {self.frame_skip}×)")

    def reset(self):
        self.frame_skip = 1
        print("[speed] reset → frame_skip = 1 (normal)")

    def toggle_pause(self):
        self.paused = not self.paused
        print(f"[pause] {'paused' if self.paused else 'resumed'}")

def run_interactive(env,
                    physics,
                    camera_cycle=("cam", "iso", "top", "side"),
                    size=(1280, 720),
                    target_fps=60,
                    initial_skip=1):

    controller = FrameSkipController(initial=initial_skip)
    cam_idx = 0
    if not camera_cycle:
        camera_cycle = (None,)
    W, H = size

    env.reset()
    dt = float(physics.model.opt.timestep)
    frame_dt = 1.0 / max(1, target_fps)
    last = time.time()

    print(
        "\n[controls]\n"
        "  ] : faster (×2)\n"
        "  [ : slower (÷2)\n"
        "  = : reset speed (1×)\n"
        "SPACE : pause/resume\n"
        "  c : cycle camera\n"
        "  q : quit\n"
    )

    try:
        while True:
            now = time.time()
            elapsed = now - last
            if elapsed < frame_dt:
                time.sleep(frame_dt - elapsed)
            last = time.time()

            if not controller.paused:
                for _ in range(controller.frame_skip):
                    env.step([0])  # swap in your policy(action) if needed

            cam = camera_cycle[cam_idx % len(camera_cycle)]
            frame = physics.render(height=H, width=W, camera_id=cam)
            cv2.imshow("dm-control (hotkeys: [, ], =, SPACE, c, q)", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                break
            elif k == ord(']'):
                controller.faster()
            elif k == ord('['):
                controller.slower()
            elif k == ord('='):
                controller.reset()
            elif k == ord(' '):
                controller.toggle_pause()
            elif k == ord('c'):
                cam_idx += 1
                print(f"[camera] {camera_cycle[cam_idx % len(camera_cycle)]}")

    finally:
        cv2.destroyAllWindows()
        print("[done] viewer closed")


env = TaskSequenceEnv(physics)


run_interactive(
    env,
    physics,
    camera_cycle=("cam", "iso", "top", "side"),
    size=(1280, 720),
    target_fps=60,
    initial_skip=1
)

