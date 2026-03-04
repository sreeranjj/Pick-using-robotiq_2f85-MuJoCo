# Python, MuJoCo (Python binding), dm-control, dm_env, NumPy, OpenCV, GLFW

import sys, importlib
mods = "mujoco dm_control dm_env numpy cv2 glfw".split()
print("Python:", sys.version.split()[0])
for m in mods:
    try:
        mod = importlib.import_module(m)
        v = getattr(mod, "__version__", getattr(mod, "version", "?"))
        # OpenCV puts version in cv2.__version__
        if m == "cv2": v = getattr(mod, "__version__", v)
        print(f"{m}:", v)
    except Exception as e:
        print(f"{m}: not installed ({e.__class__.__name__})")