\# Peg-Insertion Demo (dm\_control \+ MuJoCo \+ OpenCV)

This repository runs a scripted peg-pick-and-place sequence with a Robotiq 2F-85 gripper in \*\*dm-control\*\* / \*\*MuJoCo\*\*, and records a 1080p MP4 via \*\*OpenCV\*\*.

✅ Verified with the following environment:

\- \*\*Python\*\*: 3.9.23    
\- \*\*mujoco\*\*: 3.3.2    
\- \*\*dm\_env\*\*: 1.6    
\- \*\*numpy\*\*: 2.0.2    
\- \*\*opencv-python (cv2)\*\*: 4.12.0    
\- \*\*glfw\*\*: 2.9.0    
\- \*\*dm\_control\*\*: (installed latest that supports mujoco 3.3.2; works with this setup)

IMPORTANT: Please install dm\_control and not dm-control  
This is the dm\_control I have in my system:  
Name: dm\_control  
Version: 1.0.27  
Summary: Continuous control environments and MuJoCo Python bindings.  
Home-page: https://github.com/google-deepmind/dm\_control

\---

\#\# 1\. Prerequisites

\- \*\*OS\*\*: Windows 10/11, Ubuntu 20.04+, or macOS 12+    
\- Working \*\*OpenGL drivers\*\*  

\---

\#\# 2\. Setup (Conda)

\`\`\`bash  
\# Create and activate environment  
conda create \-n dmctrl python=3.9 \-y  
conda activate dmctrl

\# Core dependencies  
pip install mujoco==3.3.2 dm\_control dm-env==1.6 numpy==2.0.2

\# Rendering \+ video  
pip install glfw==2.9.0 opencv-python==4.12.0

IMPORTANT:

For simulated agent:  
\# Run test\_sequence.py  
**\> python test\_sequence.py**

For teleop controlled agent:  
\# Run test\_teleop.py  
**\> python test\_teleop.py**  
The following are the controls:

**Translate** (world frame):  
W / S → \+X / −X  
A / D → −Y / \+Y  
R / F → \+Z / −Z

**Rotate** (roll/pitch/yaw):  
I / K → \+Pitch / −Pitch  
J / L → −Yaw / \+Yaw  
U / O → −Roll / \+Roll

**Gripper** width (meters):  
\[ → close (decrease width)  
\] → open (increase width)

**Other**:  
0 → reset pose/orientation to current mocap origin  
Esc → end tele-op (saves CSV / closes video)  
q in the preview window → also quits (if preview enabled)

For adjusting the simulation pacing:  
\# Run test\_simulation\_pacing.py  
**\> python test\_simulation\_pacing.py**  
Use the ‘\[‘ and ‘\]’ keys to decrease and increase the simulation pace

NOTE:  
All logs from teleop and simulation mode are stored in **logs** folder  
Final simulation demo is saved as final\_sim.mp4  
An example demo from teleop commands is saved inside **logs** folder

