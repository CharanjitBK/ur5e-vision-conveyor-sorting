"""Gazebo counterpart of conveyor_demo.py: belt + bins check, no robot.  Same seeds, same spawn poses, same belt speed,
same light barrier.  Objects are spawned one at a time at the belt start and carried in +y; the belt is kinematic
(each object's pose is set from a clock-driven y position every 20 ms of simulated time).  At the light barrier
(y = Y_STOP) the belt stops, the objects settle, a camera snapshot and a depth check are saved, then the object is
moved into its colour bin (stand-in for the robot).
Usage (container, system python3, Gazebo running with ur5e_conveyor.world):
    python3 common/gz_conveyor_demo.py [SEED=0]      -> data/vision/gz_conveyor_demo/*.png"""
import sys, os, time, threading, numpy as np, rclpy
from PIL import Image
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image as Img
from rosgraph_msgs.msg import Clock
from gazebo_msgs.srv import GetEntityState, SetEntityState

P = '/root/ur5_project'
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
OUT = f'{P}/data/vision/gz_conveyor_demo'; os.makedirs(OUT, exist_ok=True)
BASES = ['red_cube', 'green_cyl', 'blue_box', 'yellow_cube']
HZ = dict(red_cube=0.02, green_cyl=0.03, blue_box=0.02, yellow_cube=0.018)
BIN_X, BIN_Y = [0.395, 0.52, 0.395, 0.52], [0.19, 0.19, 0.34, 0.34]
BELT_X, BELT_TOP = 0.50, 0.41
V_BELT, Y_START, Y_STOP, MIN_GAP = 0.08, -0.37, -0.08, 0.12
CAM = np.array([0.50, -0.17, 1.00]); FPX = 240 / np.tan(np.radians(25))      # focal length in pixels (fovy 50, 480 rows)
DT = 0.02

class N(Node):
    def __init__(self):
        super().__init__('gz_belt_demo', parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.g = self.create_client(GetEntityState, '/gazebo/get_entity_state')
        self.s = self.create_client(SetEntityState, '/gazebo/set_entity_state')
        self.rgb = None; self.depth = None; self.simt = 0.0
        self.create_subscription(Img, '/top_cam/top_cam/image_raw', lambda m: setattr(self, 'rgb', m), qos_profile_sensor_data)
        self.create_subscription(Img, '/top_cam/top_cam/depth/image_raw', lambda m: setattr(self, 'depth', m), qos_profile_sensor_data)
        self.create_subscription(Clock, '/clock', lambda m: setattr(self, 'simt', m.clock.sec + m.clock.nanosec * 1e-9), qos_profile_sensor_data)
    def call(self, cli, req):
        f = cli.call_async(req)
        while not f.done(): time.sleep(0.002)
        return f.result()
    def put(self, name, x, y, z, yaw=0.0):
        rq = SetEntityState.Request(); s = rq.state; s.name = name; s.reference_frame = 'world'
        s.pose.position.x, s.pose.position.y, s.pose.position.z = float(x), float(y), float(z)
        s.pose.orientation.z, s.pose.orientation.w = float(np.sin(yaw / 2)), float(np.cos(yaw / 2))
        self.call(self.s, rq)
    def get(self, name):
        rq = GetEntityState.Request(); rq.name = name; rq.reference_frame = 'world'
        p = self.call(self.g, rq).state.pose.position; return np.array([p.x, p.y, p.z])
    def wait(self, T):
        t0 = self.simt
        while self.simt - t0 < T: time.sleep(0.002)
    def fresh(self, attr):
        setattr(self, attr, None)
        t = time.time()
        while getattr(self, attr) is None and time.time() - t < 5: time.sleep(0.02)
        return getattr(self, attr)

rclpy.init(); n = N()
threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()
n.g.wait_for_service(); n.s.wait_for_service()
while n.simt == 0.0: time.sleep(0.05)

pool = [f'{b}_{c}' for b in BASES for c in range(2)]
def park(name):
    i = pool.index(name)
    n.put(name, 1.5, -0.60 + 0.16 * i, HZ[name.rsplit('_', 1)[0]])
for nm in pool: park(nm)
n.wait(0.5)

rng = np.random.default_rng(SEED)
queue = [pool[i] for i in rng.permutation(len(pool))]
on_belt = {}                     # name -> dict(x, y, z, yaw)
done, snap = [], 0

def bin_of(name): return BASES.index(name.rsplit('_', 1)[0])
def in_bin(name):
    p = n.get(name)
    for k in range(4):
        if abs(p[0] - BIN_X[k]) < 0.065 and abs(p[1] - BIN_Y[k]) < 0.07 and p[2] > 0.40: return k
    return None

def snapshot(lead):
    global snap
    rgb = n.fresh('rgb'); dep = n.fresh('depth')
    tag = f'stop_{snap:02d}_{lead}'; snap += 1
    if rgb is not None:
        a = np.frombuffer(bytes(rgb.data), np.uint8).reshape(rgb.height, rgb.width, -1)[:, :, :3]
        Image.fromarray(a).save(f'{OUT}/{tag}.png')
    msg = f'  stop {snap - 1}: {lead:14s}'
    if dep is not None and dep.encoding == '32FC1':
        d = np.frombuffer(bytes(dep.data), np.float32).reshape(dep.height, dep.width)
        p = n.get(lead); top = p[2] + HZ[lead.rsplit('_', 1)[0]]
        z_true = CAM[2] - top
        u = int(round(dep.width / 2 + FPX * (p[0] - CAM[0]) / z_true)); v = int(round(dep.height / 2 - FPX * (p[1] - CAM[1]) / z_true))
        patch = d[v - 2:v + 3, u - 2:u + 3]
        msg += f' depth at object {np.nanmedian(patch):.4f} m, expected {z_true:.4f} m (err {1000 * (np.nanmedian(patch) - z_true):+.1f} mm)'
    else:
        msg += ' (no depth image)'
    print(msg, flush=True)

t_last = n.simt
while queue or on_belt:
    if queue and all(s['y'] - Y_START > MIN_GAP for s in on_belt.values()):
        nm = queue.pop(0)
        yaw = rng.uniform(-np.pi, np.pi)
        x = BELT_X + rng.uniform(-0.025, 0.025)
        on_belt[nm] = dict(x=x, y=Y_START, z=BELT_TOP + HZ[nm.rsplit('_', 1)[0]] + 0.002, yaw=yaw)
        n.put(nm, x, Y_START, on_belt[nm]['z'], yaw)
    while n.simt - t_last < DT: time.sleep(0.001)
    dt = n.simt - t_last; t_last = n.simt
    for nm, s in on_belt.items():                         # kinematic belt: advance y with the sim clock
        s['y'] += V_BELT * dt
        n.put(nm, s['x'], s['y'], s['z'], s['yaw'])
    lead = max(on_belt, key=lambda k: on_belt[k]['y'], default=None)
    if lead is not None and on_belt[lead]['y'] >= Y_STOP:
        n.wait(0.5)                                       # belt stopped: no more pose updates, objects settle
        snapshot(lead)
        k = bin_of(lead)
        n.put(lead, BIN_X[k], BIN_Y[k], 0.44)
        del on_belt[lead]; done.append(lead)
        n.wait(1.0); t_last = n.simt
n.wait(1.5)
ok = sum(in_bin(nm) == bin_of(nm) for nm in done)
print(f'{len(done)} objects handled, {ok} in the right bin, sim time {n.simt:.1f} s')
for nm in done: print(f'  {nm:14s} -> bin {in_bin(nm)} (expected {bin_of(nm)})')
print('snapshots in', OUT)
os._exit(0)
