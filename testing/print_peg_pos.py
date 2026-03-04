# print_peg_position.py
from dm_control import mjcf
import time
import numpy as np

XML = "./robotiq/pick_scene.xml"   # path to your XML with <site name="peg_origin">

physics = mjcf.Physics.from_mjcf_model(mjcf.from_path(XML))
nd = physics.named.data

physics.reset()

try:
    while True:
        physics.step()  # advance simulation (peg is free, so it will move with gravity/contacts)
        p = nd.site_xpos["peg_origin"]  # world coords (x, y, z) in meters
        print(f"peg_origin: [{p[0]: .4f}, {p[1]: .4f}, {p[2]: .4f}]")
        time.sleep(0.02)  # ~50 Hz print rate; adjust or remove if you want it faster
except KeyboardInterrupt:
    pass
