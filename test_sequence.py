from dm_control import mjcf, viewer
from dm_env import specs, TimeStep
import numpy as np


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



import os, json, csv, time
import numpy as np
import mujoco

def _safe_id2name(model, obj_type, obj_id):
    """Version-safe wrapper for name lookup; returns None if unavailable."""
    try:
        return mujoco.mj_id2name(model, obj_type, int(obj_id))
    except Exception:
        return None

# ------- Config: adapt names if yours differ -------
LEFT_TIP_SITE   = "left_tip"     # preferred for jaw opening
RIGHT_TIP_SITE  = "right_tip"
LEFT_JOINT_FALLBACK  = "left_driver_joint"   # fallback if tips not present
RIGHT_JOINT_FALLBACK = "right_driver_joint"

# simple heuristics to categorize contacts by geom name
KEYWORDS = {
    "gripper": ("left_", "right_", "finger", "gripper", "2f85"),
    "peg":     ("peg",),
    "block":   ("block", "wall_", "cuboid"),
    "table":   ("table",),
}

def _quat_from_xmat(xmat_3x3):
    """Convert 3x3 row-major rotation to (w,x,y,z)."""
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, xmat_3x3.reshape(3, 3))
    return q

def _has_site(nd, name):
    try:
        _ = nd.site_xpos[name]
        return True
    except KeyError:
        return False

def _jaw_opening(physics, nd):
    """Return jaw opening in meters if fingertip sites exist, else fallback to joint difference."""
    if _has_site(nd, LEFT_TIP_SITE) and _has_site(nd, RIGHT_TIP_SITE):
        L = nd.site_xpos[LEFT_TIP_SITE]
        R = nd.site_xpos[RIGHT_TIP_SITE]
        return float(np.linalg.norm(L - R))
    # fallback: joint positions (model-specific; use as relative proxy)
    try:
        jl = float(physics.named.data.qpos[LEFT_JOINT_FALLBACK])
        jr = float(physics.named.data.qpos[RIGHT_JOINT_FALLBACK])
        return abs(jl - jr)  # proxy; units are joint coords, not meters
    except KeyError:
        return float("nan")

def _who(geom_name):
    """Map a geom name to a coarse category for aggregation."""
    g = geom_name or ""
    for k, toks in KEYWORDS.items():
        if any(tok in g for tok in toks):
            return k
    return "other"

class StepLogger:
    def __init__(self, physics, nd, base_body, peg_site, mocap_name, block_site,
                 out_dir="simulator/logs"):
        self.physics = physics
        self.nd = nd
        self.base_body = base_body
        self.peg_site = peg_site
        self.block_site = block_site
        self.mocap_name = mocap_name
        os.makedirs(out_dir, exist_ok=True)
        self.csv_path = os.path.join(out_dir, "steps.csv")
        self.jsonl_path = os.path.join(out_dir, "contacts.jsonl")
        self._open_files()

        # map geom ids → names once (version-safe)
        self._geom_names = {}
        for i in range(int(self.physics.model.ngeom)):
            name = _safe_id2name(self.physics.model, mujoco.mjtObj.mjOBJ_GEOM, i)
            self._geom_names[i] = name if name is not None else f"geom#{i}"


        # write CSV header
        self.csv_writer.writerow([
            "t_wall", "t_sim",
            # commanded gripper
            "cmd_px","cmd_py","cmd_pz","cmd_qw","cmd_qx","cmd_qy","cmd_qz","cmd_grip",
            # actual gripper base pose
            "ee_px","ee_py","ee_pz","ee_qw","ee_qx","ee_qy","ee_qz","jaw_open",
            # peg pose
            "peg_px","peg_py","peg_pz","peg_qw","peg_qx","peg_qy","peg_qz",
            # aggregated contact normal forces
            "fN_gripper_peg","fN_gripper_block","fN_gripper_table","fN_peg_table","fN_other"
        ])
        self.t0 = time.time()
        self.tsim = 0.0
        self.dt = float(self.physics.model.opt.timestep)

    def _open_files(self):
        self.csv_f = open(self.csv_path, "w", newline="")
        self.csv_writer = csv.writer(self.csv_f)
        self.jsonl_f = open(self.jsonl_path, "w")

    def close(self):
        try:
            self.csv_f.close()
            self.jsonl_f.close()
        except Exception:
            pass

    def log_step(self, task, task_timer):
        # times
        t_wall = time.time() - self.t0
        self.tsim += self.dt

        # commanded pose (mocap)
        cmd_p = self.nd.mocap_pos[self.mocap_name].copy()
        cmd_q = self.nd.mocap_quat[self.mocap_name].copy()
        cmd_grip = float(task.get("grip", np.nan))

        # actual gripper base pose
        ee_p = self.nd.xpos[self.base_body].copy()
        ee_q = self.nd.xquat[self.base_body].copy()
        jaw = _jaw_opening(self.physics, self.nd)

        # peg pose (site frame)
        peg_p = self.nd.site_xpos[self.peg_site].copy()
        peg_R = self.nd.site_xmat[self.peg_site].copy().reshape(3,3)
        peg_q = _quat_from_xmat(peg_R)

        # contact forces (per contact → 6D wrench); also aggregate normal by pair type
        agg = {"gripper_peg":0.0, "gripper_block":0.0, "gripper_table":0.0, "peg_table":0.0, "other":0.0}
        ncon = int(self.physics.data.ncon)
        for i in range(ncon):
            c = self.physics.data.contact[i]
            # 6D wrench in contact frame
            wrench = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(self.physics.model, self.physics.data, i, wrench)
            fn = float(max(0.0, wrench[0]))  # normal component in contact frame (positive)
            # names
            g1 = self._geom_names.get(c.geom1, f"geom#{int(c.geom1)}")
            g2 = self._geom_names.get(c.geom2, f"geom#{int(c.geom2)}")
            cat1, cat2 = _who(g1), _who(g2)

            # write a per-contact line (JSONL)
            self.jsonl_f.write(json.dumps({
                "t_sim": self.tsim,
                "geom1": g1, "geom2": g2,
                "fn": fn, "wrench": wrench.tolist()
            }) + "\n")

            # aggregate by pair type (orderless)
            pair = {cat1, cat2}
            if pair == {"gripper","peg"}:
                agg["gripper_peg"] += fn
            elif "gripper" in pair and "block" in pair:
                agg["gripper_block"] += fn
            elif "gripper" in pair and "table" in pair:
                agg["gripper_table"] += fn
            elif pair == {"peg","table"}:
                agg["peg_table"] += fn
            else:
                agg["other"] += fn

        # write CSV row
        self.csv_writer.writerow([
            f"{t_wall:.6f}", f"{self.tsim:.6f}",
            *[f"{v:.8f}" for v in (*cmd_p, *cmd_q, cmd_grip,
                                   *ee_p, *ee_q, jaw,
                                   *peg_p, *peg_q,
                                   agg["gripper_peg"], agg["gripper_block"], agg["gripper_table"], agg["peg_table"], agg["other"])]
        ])



logger = StepLogger(physics, nd, BASE_BODY, PEG_SITE, MOCAP_NAME, BLOCK_SITE, out_dir="logs")


def smoothstep(x: float) -> float:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)

class TaskSequenceEnv:
    def __init__(self, physics, frame_skip: int=1):
        self.physics = physics
        self._action_spec = specs.BoundedArray(shape=(1,), dtype=np.float32, minimum=0.0, maximum=255.0)
        self._frame_skip = frame_skip

        self._pos0 = nd.xpos[BASE_BODY].copy()
        self._quat0 = nd.xquat[BASE_BODY].copy()
        print("I AM INSIDE INITIALITAIONS!!!!!")


        self.start = nd.mocap_pos[MOCAP_NAME].copy()         # gripper's current origin
        self.peg   = nd.site_xpos[PEG_SITE].copy()           # peg's world position
        OFFSET_Y = -0.04 
        self.peg[1] += OFFSET_Y
        self.block = nd.site_xpos[BLOCK_SITE].copy() 

        print("peg site:", self.peg)

        self.current_task = 0
        self.task_timer = 0.0
        self.dt = float(self.physics.model.opt.timestep)
 # simulation timestep
        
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
        block_adjust = np.array([block[0], block[1] -offset, rise[2]])

        descend_block =  np.array([block[0], block[1] -offset, DESCEND_BLOCK])
        descend_offset = 0.01
        offset_2 = 0.008
        drop =  np.array([block[0], block[1] -offset, DESCEND_BLOCK - descend_offset])
        drop_2 =  np.array([block[0], block[1] -offset, DESCEND_BLOCK - 2*descend_offset])
        drop_3 =  np.array([block[0], block[1] -offset + offset_2, DESCEND_BLOCK - 2*descend_offset])
        drop_4 =  np.array([block[0], block[1] -offset + offset_2, DESCEND_BLOCK - descend_offset])
  


        IDENTITY = [1, 0, 0, 0]
        FLIP_X   = [0, 1, 0, 0]  


        self.tasks = [
                {"pos": rise,    "quat": FLIP_X, "grip": 0,   "duration": 1.5, "name": "rise"},
                {"pos": rise,    "quat": FLIP_X,   "grip": 0,   "duration": 1, "name": "flip"},
                {"pos": to_x,    "quat": FLIP_X,   "grip": 0,   "duration": 1.0, "name": "move_x_to_peg"},
                {"pos": to_xy,   "quat": FLIP_X,   "grip": 0,   "duration": 1.0, "name": "move_y_to_peg"},
                {"pos": descend, "quat": FLIP_X,   "grip": 0,   "duration": 1.0, "name": "descend"},
                 {"pos": grasp, "quat": FLIP_X,   "grip": 175,   "duration": 1.0, "name": "grasp"},
                 {"pos": lift, "quat": FLIP_X,   "grip": 175,   "duration": 3, "name": "lift"},
                 {"pos": lift,    "quat": FLIP_X,   "grip": 175, "duration": 5, "name": "move_to_rise_after_grasp"},
                {"pos": lift,    "quat": FLIP_X,   "grip": 174, "duration": 5.0, "name": "hold_at_rise"},
                {"pos": block_x,  "quat": FLIP_X,  "grip": 175, "duration": 2.0, "name": "move_to_block_x"},
                {"pos": block_xy, "quat": FLIP_X,  "grip": 175, "duration": 2.0, "name": "move_to_block_y"},  
                {"pos": block_adjust, "quat": FLIP_X,  "grip": 175, "duration": 2.0, "name": "move_to_block_closer"},  
                {"pos": descend_block, "quat": FLIP_X,   "grip": 175,   "duration": 3.0, "name": "descend_to_block"},  
                 {"pos": descend_block,    "quat": FLIP_X,   "grip": 174, "duration": 5.0, "name": "hold_at_drop"},
                 {"pos": drop, "quat": FLIP_X,   "grip": 175,   "duration": 3.0, "name": "drop"},   
                 {"pos": drop_2, "quat": FLIP_X,   "grip": 175,   "duration": 2.0, "name": "drop_2"},  
                 {"pos": drop_3, "quat": FLIP_X,   "grip": 175,   "duration": 2.0, "name": "drop_3"},
                 {"pos": drop_3, "quat": FLIP_X,   "grip": 170,   "duration": 2.0, "name": "drop_3"},  
                 {"pos": drop_4, "quat": FLIP_X,   "grip": 170,   "duration": 2.0, "name": "drop_3"},   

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
        
                # ... after you update timers / task transitions
        # log current step
        try:
            logger.log_step(task, self.task_timer)
        except Exception as e:
            # keep sim robust even if logging hiccups
            print("[log warning]", e)
        return TimeStep(1, 0.0, 1.0, {})



def policy(_):
    return [0]  

import cv2

def record_sim_video_cv(env,
                        physics,
                        seconds=30.0,
                        path="sim.mp4",
                        fps=30,
                        size=(640, 480),
                        camera=None):   

    timestep = env.reset()
    sim_dt = getattr(env, "dt", float(physics.model.opt.timestep))
    steps_per_frame = max(1, int(round((1.0 / fps) / sim_dt)))

    W, H = size
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    try:
        for _ in range(int(round(seconds * fps))):
    
            for __ in range(steps_per_frame):
                timestep = env.step([0])  


            frame = physics.render(height=H, width=W, camera_id=camera)
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    print(f"[record_sim_video_cv] Saved {path} ({fps} FPS, {W}x{H})")




env = TaskSequenceEnv(physics)



# record_sim_video_cv(env, physics,
#                     seconds=35.0,
#                     path="sim.mp4",
#                     fps=30,
#                     size=(1920, 1080),
#                     camera="cam")
viewer.launch(env, policy=policy)