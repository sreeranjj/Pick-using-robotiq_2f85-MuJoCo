from dm_control import mjcf
import numpy as np, time, json, os

from dm_control import viewer
import threading, time


# --- Load your scene XML (adjust the path if needed) ---
physics = mjcf.Physics.from_mjcf_model(mjcf.from_path("./robotiq/pick_scene.xml"))

# Start an interactive viewer in a background thread
threading.Thread(target=viewer.launch, args=(physics,), daemon=True).start()

# (Optional) tiny pause so the window can appear before the loop starts
time.sleep(0.2)


nd = physics.named.data
nm = physics.named.model

# --- Named bindings (these raise KeyError if names are wrong) ---
_ = nd.mocap_pos['gripper_target']
_ = nd.mocap_quat['gripper_target']
_ = nm.actuator_ctrlrange['grip_servo']
_ = nd.site_xpos['left_tip']
_ = nd.site_xpos['right_tip']

# Actuator control range (for the tendon position actuator)
TMIN, TMAX = nm.actuator_ctrlrange['grip_servo']

# --- Timing config ---
CTRL_HZ = 100.0
CTRL_DT = 1.0 / CTRL_HZ
# Keep MuJoCo integrator small (good contacts) but not larger than existing
physics.model.opt.timestep = min(physics.model.opt.timestep, 0.001)

# --- Jaw width measurement (meters) from the two pad tip sites ---
def measured_jaw_width():
    L = nd.site_xpos['left_tip']
    R = nd.site_xpos['right_tip']
    return float(np.linalg.norm(L - R))

# --- Track a desired jaw width in meters by nudging actuator target ---
# Lower K_WIDTH = gentler (slower), higher = snappier
K_WIDTH = 250.0

def track_jaw_width_m(desired_w_m):
    u = float(nd.ctrl['grip_servo'])  # current target (0.0..0.8)
    w = measured_jaw_width()
    err = desired_w_m - w
    u_new = np.clip(u + K_WIDTH * err * physics.model.opt.timestep, TMIN, TMAX)
    nd.ctrl['grip_servo'] = u_new
    return u_new, w

# --- Example "teleop" command stream (replace with your live input later) ---
def teleop_commands(t):
    """
    Returns (pos_xyz, quat_wxyz, jaw_width_m).
    This is a simple scripted demo you can replace with your teleop feed.
    """
    hover = np.array([0.25, 0.00, 0.32])
    near  = np.array([0.25, 0.00, 0.26])
    quat  = np.array([1.0, 0.0, 0.0, 0.0])  # world-up
    w_open, w_grip = 0.030, 0.010           # meters

    if t < 1.5:
        pos = hover; w = w_open
    elif t < 3.0:
        alpha = (t - 1.5) / 1.5
        pos = hover * (1 - alpha) + near * alpha
        w = w_open
    elif t < 4.5:
        pos = near; w = w_grip
    else:
        pos = hover; w = w_grip
    return pos, quat, w

# --- Lightweight logging ---
log = {k: [] for k in [
    "time","cmd_pos","cmd_quat","cmd_w_m","tendon_u","meas_w_m","qpos","qvel"
]}

def record(t, pos, quat, w, u, meas):
    log["time"].append(t)
    log["cmd_pos"].append(pos.tolist())
    log["cmd_quat"].append(quat.tolist())
    log["cmd_w_m"].append(float(w))
    log["tendon_u"].append(float(u))
    log["meas_w_m"].append(float(meas))
    log["qpos"].append(physics.data.qpos.copy().tolist())
    log["qvel"].append(physics.data.qvel.copy().tolist())

def save_logs(path="episode_peg_insertion.npz"):
    np.savez_compressed(path, **{k: np.asarray(v, dtype=object) for k, v in log.items()})
    print(f"saved {path}")

# --- Run real-time loop ---
physics.reset()
nd.ctrl['grip_servo'] = TMIN  # start fully open

t0 = time.perf_counter()
next_tick = t0
DUR = 6.0

while True:
    now = time.perf_counter()
    t = now - t0
    if t >= DUR:
        break

    # 1) Get teleop/script commands
    pos, quat, w_m = teleop_commands(t)

    # 2) Apply 6D pose via mocap
    nd.mocap_pos['gripper_target']  = pos
    nd.mocap_quat['gripper_target'] = quat

    # 3) Track desired jaw width (meters)
    u, meas = track_jaw_width_m(w_m)

    # 4) Step MuJoCo up to the next control tick
    target_time = physics.data.time + CTRL_DT
    while physics.data.time < target_time:
        physics.step()

    # 5) Log
    record(t, pos, quat, w_m, u, meas)

    # 6) Wall-clock sync for real-time
    next_tick += CTRL_DT
    sleep_s = next_tick - time.perf_counter()
    if sleep_s > 0:
        time.sleep(sleep_s)

save_logs()
