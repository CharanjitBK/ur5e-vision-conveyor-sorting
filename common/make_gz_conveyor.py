"""Generates the Gazebo Classic world for the conveyor-sorting task from the existing pick-and-place world.
Same layout as the MuJoCo scene (world frame, robot base at the origin, table top z = 0.40):
    belt   x 0.43..0.57, y -0.40..0.00, top z = 0.41 (objects travel in +y; the belt motion is added later)
    bins   2 x 2 trays, inner 110 x 120 mm: red (0.395,0.19) green (0.52,0.19) blue (0.395,0.34) yellow (0.52,0.34)
    camera 'top_cam': overhead at (0.50,-0.17,1.00), 640x480, vertical fov 50 deg, image up = +y, topics /top_cam/top_cam/image_raw (RGB) and /top_cam/top_cam/depth/image_raw (depth, metres)
    pool   8 coloured objects (2 per colour) parked on the floor beside the table until they are placed on the belt
Usage (container):  python3 make_gz_conveyor.py     ->  <ur5_experiment>/worlds/ur5e_conveyor.world"""
import re, math

R = '/root/ur5_project/ur5_comparison_ws/src/ur5_experiment'
TABLE_TOP, BELT_TOP = 0.40, 0.41
BIN_X, BIN_Y = [0.395, 0.52, 0.395, 0.52], [0.19, 0.19, 0.34, 0.34]
HX, HY, T, WZ = 0.055, 0.060, 0.004, 0.010          # bin inner half sizes, wall half thickness, wall half height
MU = 0.5
VFOV_DEG, W_PX, H_PX = 50.0, 640, 480
HFOV = 2 * math.atan(math.tan(math.radians(VFOV_DEG / 2)) * W_PX / H_PX)

# name, shape, size tuple, half height, rgb
BASES = [
    ('red_cube',    'box', (0.04, 0.04, 0.04),     0.02,  (0.85, 0.10, 0.10)),
    ('green_cyl',   'cyl', (0.02, 0.06),           0.03,  (0.10, 0.70, 0.15)),
    ('blue_box',    'box', (0.06, 0.03, 0.04),     0.02,  (0.10, 0.25, 0.90)),
    ('yellow_cube', 'box', (0.036, 0.036, 0.036),  0.018, (0.95, 0.85, 0.10)),
]
MASS = 0.1

def mat(rgb):
    c = ' '.join(str(v) for v in rgb) + ' 1'
    return f'<material><ambient>{c}</ambient><diffuse>{c}</diffuse><specular>0 0 0 1</specular></material>'

SURF = (f'<surface><friction><ode><mu>{MU}</mu><mu2>{MU}</mu2></ode></friction>'
        '<contact><ode><kp>1e6</kp><kd>1</kd><min_depth>0.001</min_depth></ode></contact></surface>')

def geom(shape, size):
    if shape == 'box':
        return f'<box><size>{size[0]} {size[1]} {size[2]}</size></box>'
    return f'<cylinder><radius>{size[0]}</radius><length>{size[1]}</length></cylinder>'

def inertia(shape, size, m):
    if shape == 'box':
        x, y, z = size
        return (m / 12 * (y * y + z * z), m / 12 * (x * x + z * z), m / 12 * (x * x + y * y))
    r, h = size
    return (m / 12 * (3 * r * r + h * h), m / 12 * (3 * r * r + h * h), m * r * r / 2)

def static_box(name, px, py, pz, sx, sy, sz, rgb):
    return (f'<collision name="{name}_c"><pose>{px} {py} {pz} 0 0 0</pose><geometry>{geom("box", (sx, sy, sz))}</geometry>{SURF}</collision>'
            f'<visual name="{name}_v"><pose>{px} {py} {pz} 0 0 0</pose><geometry>{geom("box", (sx, sy, sz))}</geometry>{mat(rgb)}</visual>')

w = open(f'{R}/worlds/ur5e_experiment.world').read()
for n in ('cube', 'target', 'table'):
    w = re.sub(rf'<model name="{n}">.*?</model>', '', w, count=1, flags=re.S)
assert 'name="cube"' not in w and 'name="table"' not in w

# --- table, belt and bins: one static model
links = [static_box('table', 0.55, 0.05, 0.20, 0.50, 0.90, 0.40, (0.75, 0.72, 0.68)),
         static_box('belt', 0.50, -0.20, BELT_TOP - 0.005, 0.14, 0.40, 0.01, (0.18, 0.18, 0.20))]
rgbs = [(0.80, 0.62, 0.62), (0.62, 0.78, 0.64), (0.62, 0.66, 0.85), (0.85, 0.82, 0.60)]
fz = TABLE_TOP + 0.003
for k, (x, y, c) in enumerate(zip(BIN_X, BIN_Y, rgbs)):
    links += [static_box(f'bin{k}_floor', x, y, fz, 2 * (HX + T), 2 * (HY + T), 0.006, c),
              static_box(f'bin{k}_w1', x + HX + T, y, fz + 0.003 + WZ, 2 * T, 2 * (HY + T), 2 * WZ, c),
              static_box(f'bin{k}_w2', x - HX - T, y, fz + 0.003 + WZ, 2 * T, 2 * (HY + T), 2 * WZ, c),
              static_box(f'bin{k}_w3', x, y + HY + T, fz + 0.003 + WZ, 2 * HX, 2 * T, 2 * WZ, c),
              static_box(f'bin{k}_w4', x, y - HY - T, fz + 0.003 + WZ, 2 * HX, 2 * T, 2 * WZ, c)]
static = f'''
    <model name="workcell">
      <static>true</static>
      <link name="link">
        {chr(10).join("        " + s for s in links).strip()}
      </link>
    </model>'''

# --- object pool
pool = ''
for i, (base, shape, size, hz, rgb) in enumerate(BASES):
    for c in range(2):
        name = f'{base}_{c}'
        py = -0.60 + 0.16 * (i * 2 + c)
        ix, iy, iz = inertia(shape, size, MASS)
        pool += f'''
    <model name="{name}">
      <pose>1.5 {py:.3f} {hz} 0 0 0</pose>
      <link name="link">
        <inertial><mass>{MASS}</mass><inertia><ixx>{ix:.3e}</ixx><iyy>{iy:.3e}</iyy><izz>{iz:.3e}</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
        <collision name="c"><geometry>{geom(shape, size)}</geometry>{SURF}</collision>
        <visual name="v"><geometry>{geom(shape, size)}</geometry>{mat(rgb)}</visual>
      </link>
    </model>'''

# --- overhead camera: rpy 0 pi/2 pi/2 -> looks along -z, image up = +y, image right = +x (as the MuJoCo 'top' camera)
camera = f'''
    <model name="top_cam">
      <static>true</static>
      <pose>0.50 -0.17 1.00 0 {math.pi / 2:.6f} {math.pi / 2:.6f}</pose>
      <link name="link">
        <sensor name="top_cam" type="depth">
          <always_on>true</always_on><visualize>false</visualize><update_rate>10</update_rate>
          <camera>
            <horizontal_fov>{HFOV:.6f}</horizontal_fov>
            <image><width>{W_PX}</width><height>{H_PX}</height><format>R8G8B8</format></image>
            <clip><near>0.05</near><far>5</far></clip>
          </camera>
          <plugin name="top_cam_plugin" filename="libgazebo_ros_camera.so">
            <ros><namespace>/top_cam</namespace></ros>
            <camera_name>top_cam</camera_name>
            <frame_name>top_cam_link</frame_name>
          </plugin>
        </sensor>
      </link>
    </model>'''

scene = '<scene><ambient>0.45 0.45 0.45 1</ambient><background>0.35 0.38 0.46 1</background><shadows>false</shadows></scene>'
assert '</world>' in w
w = w.replace('<include><uri>model://sun</uri></include>', '<include><uri>model://sun</uri></include>\n    ' + scene, 1)
w = w.replace('</world>', static + pool + camera + '\n  </world>', 1)
open(f'{R}/worlds/ur5e_conveyor.world', 'w').write(w)
print('written', f'{R}/worlds/ur5e_conveyor.world', ' hfov %.4f rad' % HFOV)
