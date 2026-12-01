"""Writes scene_conveyor.xml: UR5e + table + conveyor belt (along +y) + 4 colour bins + overhead camera
+ a pool of 8 coloured objects (2 per colour) parked beside the table until they are spawned on the belt.

Layout (world frame, robot base at origin, table top z = 0.40):
    belt      x 0.43..0.57, y -0.40..0.00, top z = 0.41   (objects travel in +y)
    pick zone belt stops when an object centre reaches y = -0.08
    bins      4 trays at y = 0.22, x = 0.345 / 0.44 / 0.535 / 0.63  (red, green, blue, yellow), 8 cm inner width
    camera    'top': overhead at (0.50, -0.17, 1.00), fovy 50, 640x480, looks straight down (image up = +y)
              'view': oblique camera for the video (1280x720)
The belt itself is kinematic: conveyor_demo.py sets the velocity of objects that are on it."""
D = '/root/ur5_project/mujoco_ur5/models/working_ur5e'
TABLE_TOP = 0.40
BELT_TOP = 0.41
F = 'friction="0.5 0.005 0.0001"'

# base name, geom, half-height, rgba
BASES = [
    ('red_cube',    'type="box" size="0.02 0.02 0.02"',     0.02,  '0.85 0.10 0.10 1'),
    ('green_cyl',   'type="cylinder" size="0.02 0.03"',     0.03,  '0.10 0.70 0.15 1'),
    ('blue_box',    'type="box" size="0.03 0.015 0.02"',    0.02,  '0.10 0.25 0.90 1'),
    ('yellow_cube', 'type="box" size="0.018 0.018 0.018"',  0.018, '0.95 0.85 0.10 1'),
]
POOL = 2                                    # copies per colour
BIN_X = [0.395, 0.52, 0.395, 0.52]          # 2 x 2 grid, order = BASES order; x < 0.30 would hit the upper arm, x > 0.63 is out of reach
BIN_Y = [0.19, 0.19, 0.34, 0.34]
BIN_RGBA = ['0.80 0.62 0.62 1', '0.62 0.78 0.64 1', '0.62 0.66 0.85 1', '0.85 0.82 0.60 1']

import numpy as np
def lookat_xyaxes(pos, target):
    z = np.array(pos, float) - np.array(target, float); z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return ' '.join(f'{v:.4f}' for v in (*x, *y))
VIEW_POS, VIEW_TARGET = (1.12, -0.55, 0.80), (0.48, 0.00, 0.47)

bodies = ''
for i, (base, geom, hz, rgba) in enumerate(BASES):
    for c in range(POOL):
        name = f'{base}_{c}'
        park_y = -0.60 + 0.16 * (i * POOL + c)           # parked on the floor beside the table
        bodies += f'''    <body name="{name}" pos="1.5 {park_y:.3f} {hz}">
      <freejoint name="{name}_free"/>
      <geom name="{name}" {geom} mass="0.1" {F} material="matte" rgba="{rgba}"/>
    </body>
'''

bins = ''
for k, (x, rgba) in enumerate(zip(BIN_X, BIN_RGBA)):
    hx, hy, t, wz = 0.055, 0.060, 0.004, 0.010   # inner half-sizes (x, y), wall half-thickness, wall half-height
    fz = TABLE_TOP + 0.003
    by = BIN_Y[k]
    bins += f'''    <geom name="bin{k}_floor" type="box" size="{hx+t} {hy+t} 0.003" pos="{x} {by} {fz}" material="matte" rgba="{rgba}" {F}/>
    <geom name="bin{k}_w1" type="box" size="{t} {hy+t} {wz}" pos="{x+hx+t} {by} {fz+0.003+wz}" material="matte" rgba="{rgba}" {F}/>
    <geom name="bin{k}_w2" type="box" size="{t} {hy+t} {wz}" pos="{x-hx-t} {by} {fz+0.003+wz}" material="matte" rgba="{rgba}" {F}/>
    <geom name="bin{k}_w3" type="box" size="{hx} {t} {wz}" pos="{x} {by+hy+t} {fz+0.003+wz}" material="matte" rgba="{rgba}" {F}/>
    <geom name="bin{k}_w4" type="box" size="{hx} {t} {wz}" pos="{x} {by-hy-t} {fz+0.003+wz}" material="matte" rgba="{rgba}" {F}/>
'''

scene = f'''<mujoco model="ur5e_conveyor">
  <include file="ur5e.xml"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual>
    <headlight diffuse="0.25 0.25 0.25" ambient="0.25 0.25 0.25" specular="0 0 0"/>
    <global offwidth="1280" offheight="720"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.42 0.47 0.56" rgb2="0.12 0.13 0.16" width="512" height="512"/>
    <material name="matte" specular="0" shininess="0" reflectance="0"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" diffuse="0.45 0.45 0.45" specular="0 0 0" castshadow="false"/>
    <geom name="floor" type="plane" size="3 3 0.1" rgba="0.35 0.35 0.38 1" material="matte" friction="1 0.005 0.0001"/>
    <geom name="table" type="box" size="0.25 0.45 0.2" pos="0.55 0.05 0.2" rgba="0.75 0.72 0.68 1" material="matte" {F}/>
    <geom name="belt" type="box" size="0.07 0.20 0.005" pos="0.50 -0.20 {BELT_TOP - 0.005}" rgba="0.18 0.18 0.20 1" material="matte" {F}/>
{bins}    <camera name="top" pos="0.50 -0.17 1.00" xyaxes="1 0 0 0 1 0" fovy="50"/>
    <camera name="view" pos="{VIEW_POS[0]} {VIEW_POS[1]} {VIEW_POS[2]}" xyaxes="{lookat_xyaxes(VIEW_POS, VIEW_TARGET)}" fovy="42"/>
{bodies}  </worldbody>
  <actuator>
    <motor name="finger_r" joint="finger_r_joint" ctrlrange="-8 8"/>
    <motor name="finger_l" joint="finger_l_joint" ctrlrange="-8 8"/>
  </actuator>
</mujoco>'''
open(f'{D}/scene_conveyor.xml', 'w').write(scene)
print('written', f'{D}/scene_conveyor.xml')
