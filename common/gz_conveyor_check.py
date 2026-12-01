"""Checks the Gazebo conveyor world: places 4 objects on the belt and 4 in their bins, waits, saves the overhead
camera image.  Run in the container (system python3) while Gazebo is running with ur5e_conveyor.world.
Usage:  python3 common/gz_conveyor_check.py          -> data/gz_check_top.png"""
import os, time, threading, numpy as np, rclpy
from PIL import Image
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image as Img
from rosgraph_msgs.msg import Clock
from gazebo_msgs.srv import GetEntityState, SetEntityState

OUT = '/root/ur5_project/data'; os.makedirs(OUT, exist_ok=True)
HZ = dict(red_cube=0.02, green_cyl=0.03, blue_box=0.02, yellow_cube=0.018)
BIN_X, BIN_Y = [0.395, 0.52, 0.395, 0.52], [0.19, 0.19, 0.34, 0.34]
BELT_TOP, BIN_FLOOR = 0.41, 0.406
# four on the belt (as if just spawned) and one per bin
PLACE = {'red_cube_0': (0.50, -0.33, BELT_TOP), 'green_cyl_0': (0.46, -0.22, BELT_TOP),
         'blue_box_0': (0.54, -0.12, BELT_TOP), 'yellow_cube_0': (0.50, -0.05, BELT_TOP)}
for k, b in enumerate(['red_cube_1', 'green_cyl_1', 'blue_box_1', 'yellow_cube_1']):
    PLACE[b] = (BIN_X[k], BIN_Y[k], BIN_FLOOR)

class N(Node):
    def __init__(self):
        super().__init__('gz_check', parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.g = self.create_client(GetEntityState, '/gazebo/get_entity_state')
        self.s = self.create_client(SetEntityState, '/gazebo/set_entity_state')
        self.img = None; self.simt = 0.0
        self.create_subscription(Img, '/top_cam/top_cam/image_raw', lambda m: setattr(self, 'img', m), qos_profile_sensor_data)
        self.create_subscription(Clock, '/clock', lambda m: setattr(self, 'simt', m.clock.sec + m.clock.nanosec * 1e-9), qos_profile_sensor_data)
    def call(self, cli, req):
        f = cli.call_async(req)
        while not f.done(): time.sleep(0.005)
        return f.result()
    def put(self, name, x, y, z):
        rq = SetEntityState.Request(); s = rq.state; s.name = name; s.reference_frame = 'world'
        s.pose.position.x, s.pose.position.y, s.pose.position.z = x, y, z; s.pose.orientation.w = 1.0
        self.call(self.s, rq)
    def get(self, name):
        rq = GetEntityState.Request(); rq.name = name; rq.reference_frame = 'world'
        p = self.call(self.g, rq).state.pose.position; return np.array([p.x, p.y, p.z])

rclpy.init(); n = N()
threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()
n.g.wait_for_service(); n.s.wait_for_service()
for name, (x, y, zb) in PLACE.items():
    n.put(name, x, y, zb + HZ[name.rsplit('_', 1)[0]] + 0.002)
t0 = n.simt
while n.simt - t0 < 2.0: time.sleep(0.05)
n.img = None
t = time.time()
while n.img is None and time.time() - t < 10: time.sleep(0.05)
if n.img is None:
    print('no image on /top_cam/top_cam/image_raw - is Gazebo running with ur5e_conveyor.world?'); os._exit(1)
m = n.img
a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, -1)[:, :, :3]
Image.fromarray(a).save(f'{OUT}/gz_check_top.png')
print(f'image {m.width}x{m.height} {m.encoding} -> {OUT}/gz_check_top.png')
for name, (x, y, zb) in PLACE.items():
    p = n.get(name)
    print(f'{name:14s} placed ({x:.3f},{y:.3f})  now ({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})  z above support {1000*(p[2]-zb-HZ[name.rsplit("_",1)[0]]):+.1f} mm')
os._exit(0)
