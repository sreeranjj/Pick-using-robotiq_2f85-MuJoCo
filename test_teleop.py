from dm_control import mjcf, viewer
from dm_env import specs, TimeStep
import numpy as np

import time, csv, math, os
from collections import deque



XML = "./robotiq/pick_scene.xml"
PEG_SITE   = "peg_origin"
BASE_BODY  = "base"
MOCAP_NAME = "gripper_target"
BLOCK_SITE = "block_origin"

# Start height settings
START_Z_OFFSET = 0.20         
TABLE_SITE     = "table_top"   



# Limit where the mocap can go (safety box in meters)
WORKSPACE_AABB = np.array([
    [-0.3, -0.5, 0.05],   # min x,y,z
    [ 1,  1, 0.5],   # max x,y,z
], dtype=float)


CTRL_MIN, CTRL_MAX = 0.0, 255.0


OPEN_WIDTH_M = 0.085   # ~85 mm for a 2F-85


LEFT_TIP_SITE  = "left_fingertip"    
RIGHT_TIP_SITE = "right_fingertip"
TIP_P_GAIN     = 3000.0             

# ---- small utilities ----
def clamp_workspace(p):
    p = np.asarray(p, dtype=float)
    return np.minimum(np.maximum(p, WORKSPACE_AABB[0]), WORKSPACE_AABB[1])

def normalize_quat(q):
    q = np.asarray(q, dtype=float)
    n = np.linalg.norm(q)
    if n < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return q / n

def meters_to_ctrl_linear(width_m, ctrl_min=CTRL_MIN, ctrl_max=CTRL_MAX, open_m=OPEN_WIDTH_M):
    w = float(np.clip(width_m, 0.0, max(1e-6, open_m)))
    u = ctrl_min + (ctrl_max - ctrl_min) * (w / open_m)
    return float(np.clip(u, ctrl_min, ctrl_max))

def find_site_or_none(named_data, site_name):
    try:
        _ = named_data.site_xpos[site_name]
        return site_name
    except KeyError:
        return None

def measure_jaw_width(physics, left_site, right_site):
    nd_local = physics.named.data
    L = nd_local.site_xpos[left_site]
    R = nd_local.site_xpos[right_site]
    return float(np.linalg.norm(L - R))

# ---- CSV logger for commands + state ----
class CSVLogger:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._f = open(path, "w", newline="")
        self._w = csv.writer(self._f)
        self._w.writerow([
            "t_wall","t_sim",
            "cmd_x","cmd_y","cmd_z","cmd_qw","cmd_qx","cmd_qy","cmd_qz","cmd_width_m",
            "mocap_x","mocap_y","mocap_z","mocap_qw","mocap_qx","mocap_qy","mocap_qz",
            "base_x","base_y","base_z",
            "meas_width_m","applied_ctrl"
        ])
        self._t0 = time.time()

    def log(self, physics, cmd_pos, cmd_quat, cmd_width_m, applied_ctrl, meas_width_m):
        nd_local = physics.named.data
        t_wall = time.time() - self._t0
        t_sim  = float(physics.data.time)
        moc_p  = nd_local.mocap_pos[MOCAP_NAME]
        moc_q  = nd_local.mocap_quat[MOCAP_NAME]
        base_p = nd_local.xpos[BASE_BODY]
        self._w.writerow([
            f"{t_wall:.6f}", f"{t_sim:.6f}",
            f"{cmd_pos[0]:.6f}",f"{cmd_pos[1]:.6f}",f"{cmd_pos[2]:.6f}",
            f"{cmd_quat[0]:.6f}",f"{cmd_quat[1]:.6f}",f"{cmd_quat[2]:.6f}",f"{cmd_quat[3]:.6f}",
            f"{cmd_width_m:.6f}",
            f"{moc_p[0]:.6f}",f"{moc_p[1]:.6f}",f"{moc_p[2]:.6f}",
            f"{moc_q[0]:.6f}",f"{moc_q[1]:.6f}",f"{moc_q[2]:.6f}",f"{moc_q[3]:.6f}",
            f"{base_p[0]:.6f}",f"{base_p[1]:.6f}",f"{base_p[2]:.6f}",
            f"{(meas_width_m if meas_width_m is not None else float('nan')):.6f}",
            f"{applied_ctrl:.3f}"
        ])

    def close(self):
        self._f.flush()
        self._f.close()


physics = mjcf.Physics.from_mjcf_model(mjcf.from_path(XML))
nd, nm = physics.named.data, physics.named.model

def smoothstep(x: float) -> float:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)

class TaskSequenceEnv:
    def __init__(self, physics):
        self.physics = physics
        self._action_spec = specs.BoundedArray(shape=(1,), dtype=np.float32, minimum=0.0, maximum=255.0)
        # Cache base pose (unchanged)
        self._pos0 = nd.xpos[BASE_BODY].copy()
        self._quat0 = nd.xquat[BASE_BODY].copy()
        print("INSIDE INITIALITAIONS!!!!!")

                # --- NEW: compute dynamic waypoints from current mocap origin and peg site ---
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
        self.physics.forward()  # ensure site/world poses are valid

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
        
        # Set mocap position and gripper command
        nd.mocap_pos[MOCAP_NAME] = pos
        nd.mocap_quat[MOCAP_NAME] = task.get("quat", [1, 0, 0, 0])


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
            self.new_task_flag = True
            print(f"Starting task: {self.tasks[self.current_task]['name']}")
            print(f"Position: {self.tasks[self.current_task]['pos']}")
        
        return TimeStep(1, 0.0, 1.0, {})


def policy(_):
    return [0]  # Not used since gripper is controlled by task




class TeleopRunner:
    """
    Real-time teleop for 6D pose + 1-DOF jaw width (meters).
    Uses mocap to move the gripper base; converts width_m to actuator control.
    Logs each step to CSV.
    """
    def __init__(self, physics, ctrl_index=0, log_path="logs/teleop_episode.csv"):
        self.physics = physics
        self.nd, self.nm = physics.named.data, physics.named.model
        self.dt = float(self.physics.model.opt.timestep)
        self.ctrl_index = int(ctrl_index)

        # logging
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        self.logger = CSVLogger(log_path)

        # try fingertip sites (closed-loop width control)
        self.left_tip  = find_site_or_none(self.nd, LEFT_TIP_SITE)
        self.right_tip = find_site_or_none(self.nd, RIGHT_TIP_SITE)
        self.have_tips = (self.left_tip is not None) and (self.right_tip is not None)

        # discover ctrlrange if available
        try:
            cr = self.nm.actuator_ctrlrange
            if cr.shape[0] > self.ctrl_index:
                self.ctrl_min = float(cr[self.ctrl_index, 0])
                self.ctrl_max = float(cr[self.ctrl_index, 1])
            else:
                self.ctrl_min, self.ctrl_max = CTRL_MIN, CTRL_MAX
        except Exception:
            self.ctrl_min, self.ctrl_max = CTRL_MIN, CTRL_MAX

    def _width_to_ctrl(self, target_width_m):
        # Preferred: servo measured tip distance to target width
        if self.have_tips:
            meas = measure_jaw_width(self.physics, self.left_tip, self.right_tip)
            err  = float(target_width_m - meas)
            # integrate simple P control in control space
            u = float(self.physics.data.ctrl[self.ctrl_index]) + TIP_P_GAIN * err * self.dt
            return float(np.clip(u, self.ctrl_min, self.ctrl_max)), meas

        # Fallback: linear mapping based on OPEN_WIDTH_M
        u = meters_to_ctrl_linear(target_width_m, self.ctrl_min, self.ctrl_max, OPEN_WIDTH_M)
        return u, None

    def _apply_pose(self, pos, quat):
        pos  = clamp_workspace(np.asarray(pos, dtype=float))
        quat = normalize_quat(quat)
        self.nd.mocap_pos[MOCAP_NAME]  = pos
        self.nd.mocap_quat[MOCAP_NAME] = quat

    def run(self, command_stream, seconds=None, video=None, preview=True):

        physics = self.physics

        import cv2
        preview_on = bool(preview)
        prev_W, prev_H = (1920, 1080)  # preview size (can be larger later)
        prev_cam = video.get('camera', None) if (video is not None and 'camera' in video) else None
        sim_dt  = self.dt

        # optional video writer
        writer = None
        if video is not None:
            import cv2
            W, H = video.get('size',(1920,1080))
            fps  = video.get('fps',30)
            writer = cv2.VideoWriter(video['path'],
                                     cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (W,H))
            # choose steps per frame based on sim dt / fps
            spf = max(1, int(round((1.0/fps)/sim_dt)))
        t0 = time.time()
        wall_next = time.time()
        steps = 0

        for cmd in command_stream:
            if seconds is not None and (time.time() - t0) >= seconds:
                break

            # 1) desired pose + jaw width (meters)
            pos   = cmd.get("pos",  self.nd.mocap_pos[MOCAP_NAME].copy())
            quat  = cmd.get("quat", self.nd.mocap_quat[MOCAP_NAME].copy())
            width = float(cmd.get("width_m", OPEN_WIDTH_M))

            # 2) pose → mocap
            self._apply_pose(pos, quat)

            # 3) width → control
            u, meas_width = self._width_to_ctrl(width)
            physics.data.ctrl[self.ctrl_index] = u

            # 4) integrate physics one step
            physics.step()

            # 5) rendering (preview and/or video)
            if preview_on or (video is not None):
                # Preview frame size
                ph, pw = prev_H, prev_W
                # Video frame size if recording
                if video is not None:
                    W, H = video.get('size', (1920, 1080))
                # Render once at the larger of the two (saves work). We'll reuse/resize.
                render_W = max(pw, video.get('size',(0,0))[0] if video else pw)
                render_H = max(ph, video.get('size',(0,0))[1] if video else ph)
                frame_rgb = physics.render(height=render_H, width=render_W, camera_id=prev_cam)

                # Preview
                if preview_on:
                    # resize for preview if needed
                    if (render_W, render_H) != (pw, ph):
                        frame_prev = cv2.resize(frame_rgb, (pw, ph), interpolation=cv2.INTER_AREA)
                    else:
                        frame_prev = frame_rgb
                    cv2.imshow("Tele-op Preview (press q to quit)", cv2.cvtColor(frame_prev, cv2.COLOR_RGB2BGR))
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break  # exit loop, will close logger/writer below

                # Video
                if video is not None:
                    # downscale to requested video size if needed
                    if (render_W, render_H) != (W, H):
                        frame_out = cv2.resize(frame_rgb, (W, H), interpolation=cv2.INTER_AREA)
                    else:
                        frame_out = frame_rgb
                    writer.write(cv2.cvtColor(frame_out, cv2.COLOR_RGB2BGR))


            # 6) log
            self.logger.log(physics, pos, quat, width, applied_ctrl=u, meas_width_m=meas_width)

            # 7) pace to real time
            wall_next += sim_dt
            delay = wall_next - time.time()
            if delay > 0:
                time.sleep(delay)
            else:
                wall_next = time.time()  # resync if behind

            steps += 1

        if writer is not None:
            writer.release()
        self.logger.close()
        cv2.destroyAllWindows()

        print(f"[teleop] finished after {steps} steps. Log saved.")
# ==== Keyboard Tele-op (WASD/RF for XYZ, I/K J/L U/O for rotations, [ ] for jaw, 0 reset, ESC quit) ====
from pynput import keyboard
import threading

class KeyboardCommandStream:
    """
    Yields dicts: {'pos':[x,y,z], 'quat':[w,x,y,z], 'width_m': float}
    Hold keys to move; release to stop. Runs at your sim timestep.
    """
    def __init__(self, physics,
                 lin_speed=0.15,        # m/s translation speed
                 ang_speed_deg=120.0,    # deg/s rotation speed
                 jaw_speed=0.09,        # m/s jaw width change
                 start_width=0.04):     # initial jaw width (m)
        self.physics = physics
        nd_local = physics.named.data

        # start pose from current mocap
        self.pos  = nd_local.mocap_pos[MOCAP_NAME].copy().astype(float)
        self.rpy  = np.array([0.0, 0.0, 0.0], dtype=float)   # roll, pitch, yaw radians
        self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self.width = float(np.clip(start_width, 0.0, OPEN_WIDTH_M))

        # rates
        self.lin_speed = float(lin_speed)
        self.ang_speed = math.radians(float(ang_speed_deg))
        self.jaw_speed = float(jaw_speed)

        # key state
        self._held = set()
        self._stop = False
        self._lock = threading.Lock()

        # listener on a background thread
        self.listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self.listener.daemon = True
        self.listener.start()

        self.dt = float(self.physics.model.opt.timestep)

    def _on_press(self, key):
        try:
            k = key.char.lower()
        except AttributeError:
            k = key 
        with self._lock:
            if k == keyboard.Key.esc:
                self._stop = True
                return
            self._held.add(k)

    def _on_release(self, key):
        try:
            k = key.char.lower()
        except AttributeError:
            k = key
        with self._lock:
            if k in self._held:
                self._held.remove(k)

    @staticmethod
    def _quat_from_rpy(roll, pitch, yaw):
        cr, sr = math.cos(roll/2),  math.sin(roll/2)
        cp, sp = math.cos(pitch/2), math.sin(pitch/2)
        cy, sy = math.cos(yaw/2),   math.sin(yaw/2)
        w = cr*cp*cy + sr*sp*sy
        x = sr*cp*cy - cr*sp*sy
        y = cr*sp*cy + sr*cp*sy
        z = cr*cp*sy - sr*sp*cy
        q = np.array([w,x,y,z], dtype=float)
        return q / max(1e-12, np.linalg.norm(q))

    def _integrate_from_keys(self):
        with self._lock:
            held = set(self._held)
        dt = self.dt

        # translation in world frame
        vx = (1.0 if 'w' in held else 0.0) + (-1.0 if 's' in held else 0.0)
        vy = (1.0 if 'd' in held else 0.0) + (-1.0 if 'a' in held else 0.0)
        vz = (1.0 if 'r' in held else 0.0) + (-1.0 if 'f' in held else 0.0)
        self.pos = self.pos + self.lin_speed * dt * np.array([vx, vy, vz], dtype=float)
        self.pos = np.minimum(np.maximum(self.pos, WORKSPACE_AABB[0]), WORKSPACE_AABB[1])

        # rotations (roll, pitch, yaw)
        droll  = ((1.0 if 'o' in held else 0.0) + (-1.0 if 'u' in held else 0.0)) * self.ang_speed * dt
        dpitch = ((1.0 if 'i' in held else 0.0) + (-1.0 if 'k' in held else 0.0)) * self.ang_speed * dt
        dyaw   = ((1.0 if 'l' in held else 0.0) + (-1.0 if 'j' in held else 0.0)) * self.ang_speed * dt
        self.rpy += np.array([droll, dpitch, dyaw], dtype=float)

        # reset orientation/pos to current mocap with '0'
        if '0' in held:
            nd_local = self.physics.named.data
            self.pos = nd_local.mocap_pos[MOCAP_NAME].copy().astype(float)
            self.rpy[:] = 0.0
        # instant 180° roll when pressing '9'
        if '9' in held:
            self.rpy[0] += math.pi
            self.quat = self._quat_from_rpy(*self.rpy)


        self.quat = self._quat_from_rpy(*self.rpy)

        dw = ((1.0 if ']' in held else 0.0) + (-1.0 if '[' in held else 0.0)) * self.jaw_speed * dt
        self.width = float(np.clip(self.width + dw, 0.0, OPEN_WIDTH_M))

    def __iter__(self):

        while True:
            if self._stop:
                return
            self._integrate_from_keys()
            yield {"pos": self.pos.tolist(), "quat": self.quat.tolist(), "width_m": self.width}
       
            if self.dt < 0.005:
                time.sleep(self.dt * 0.25)


import cv2

def record_sim_video_cv(env,
                        physics,
                        seconds=30.0,
                        path="sim.mp4",
                        fps=30,
                        size=(1920, 1080),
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




if __name__ == "__main__":
    # Prepare physics
    physics.reset()
    physics.forward()

    try:
        table_z = float(physics.named.data.site_xpos[TABLE_SITE][2])  # tabletop absolute z
        target_z = table_z + START_Z_OFFSET
        start_xy = physics.named.data.mocap_pos[MOCAP_NAME][:2].copy()
        physics.named.data.mocap_pos[MOCAP_NAME] = np.array([start_xy[0], start_xy[1], target_z], dtype=float)
    except KeyError:

        mp = physics.named.data.mocap_pos[MOCAP_NAME].copy()
        mp[2] = mp[2] + START_Z_OFFSET
        physics.named.data.mocap_pos[MOCAP_NAME] = mp


    tele = TeleopRunner(
        physics,
        ctrl_index=0,                         
        log_path="logs/teleop_keyboard.csv"   
    )

    # Create keyboard stream (tune speeds if you like)
    kb_stream = KeyboardCommandStream(
        physics,
        lin_speed=4,        # m/s translation
        ang_speed_deg=300.0,    # deg/s rotation
        jaw_speed=0.9,        # m/s jaw width change
        start_width=0.05       # initial jaw opening (m)
    )

    kb_stream.pos = physics.named.data.mocap_pos[MOCAP_NAME].copy().astype(float)

    # OPTIONAL: record video while tele-op runs (comment out to skip)
    video_cfg = {
        "path":   "logs/teleop.mp4",
        "fps":    30,
        "size":   (1920, 1080),      # (W,H)
        "camera": "cam"            # set to your camera name or None
    }

    # Start tele-op.    seconds=None → runs until the keyboard stream ends (ESC).
    tele.run(
        command_stream=kb_stream,
        seconds=None,
        video=video_cfg          # set to None if you don't want to record
    )

    print("Tele-op finished. CSV at logs/teleop_keyboard.csv")

#viewer.launch(env, policy=policy)