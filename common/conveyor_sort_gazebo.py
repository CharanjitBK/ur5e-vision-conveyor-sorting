"""Gazebo Classic counterpart of conveyor_sort_mujoco.py: same belt, bins, camera, YOLO weights, seeds (100 + run),
spawn poses, light barrier and joint-space plan (conveyor_plan.py).  Control as in trials_gazebo.py (velocity
controller + P term on the joint error, finger effort controller).
Usage (container, system python3; Gazebo running with ur5e_conveyor.world, controllers set up):
    python3 common/conveyor_sort_gazebo.py [N_RUNS=1] [yolo|oracle] [WEIGHTS]
Results: data/raw/gazebo_conveyor_<mode>/picks.csv"""
import sys, os, csv, time, json, struct, subprocess, threading
import numpy as np, rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState, Image as Img
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Float64MultiArray
from gazebo_msgs.srv import GetEntityState, SetEntityState
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conveyor_plan as cp

P = '/root/ur5_project'
N_RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MODE = sys.argv[2] if len(sys.argv) > 2 else 'yolo'
WEIGHTS = sys.argv[3] if len(sys.argv) > 3 else f'{P}/data/yolo_runs/obb_n/weights/best.pt'
OUT = f'{P}/data/raw/gazebo_conveyor_{MODE}'; os.makedirs(OUT, exist_ok=True)

CLASSES, HOME = cp.CLASSES, cp.HOME
BASES = ['red_cube', 'green_cyl', 'blue_box', 'yellow_cube']
HZ = dict(red_cube=0.02, green_cyl=0.03, blue_box=0.02, yellow_cube=0.018)
BIN_X, BIN_Y, BELT_X, BELT_TOP = cp.BIN_X, cp.BIN_Y, cp.BELT_X, cp.BELT_TOP
V_BELT, Y_START, Y_STOP, MIN_GAP = 0.08, -0.37, -0.08, 0.12
GF = 8.0; OPEN, CLOSED = -GF, GF; KP = 10.0
YAW_PERIOD = {'red': 90, 'yellow': 90, 'blue': 180, 'green': None}
JN = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
POOL = [f'{b}_{c}' for b in BASES for c in range(2)]
DT = 0.02


class G(Node):
    def __init__(self):
        super().__init__('conveyor_gz', parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.gcli = self.create_client(GetEntityState, '/gazebo/get_entity_state')
        self.scli = self.create_client(SetEntityState, '/gazebo/set_entity_state')
        self.fpub = self.create_publisher(Float64MultiArray, '/finger_effort_controller/commands', 10)
        self.vpub = self.create_publisher(Float64MultiArray, '/forward_velocity_controller/commands', 10)
        self.grip = OPEN; self.ref = None; self.qm = None; self.simt = 0.0; self.rgb = None; self.depth = None
        self.create_timer(0.02, lambda: self.fpub.publish(Float64MultiArray(data=[self.grip, self.grip])))
        self.create_timer(0.005, self.vtick)
        self.create_subscription(Clock, '/clock', lambda m: setattr(self, 'simt', m.clock.sec + m.clock.nanosec * 1e-9), qos_profile_sensor_data)
        self.create_subscription(JointState, '/joint_states', self.on_js, qos_profile_sensor_data)
        self.create_subscription(Img, '/top_cam/top_cam/image_raw', lambda m: setattr(self, 'rgb', m), qos_profile_sensor_data)
        self.create_subscription(Img, '/top_cam/top_cam/depth/image_raw', lambda m: setattr(self, 'depth', m), qos_profile_sensor_data)

    def on_js(self, m):
        dd = dict(zip(m.name, m.position))
        if all(j in dd for j in JN):
            self.qm = np.array([dd[j] for j in JN])

    def vtick(self):
        if self.ref is None or self.qm is None: return
        q, v = self.ref
        self.vpub.publish(Float64MultiArray(data=np.clip(v + KP * (q - self.qm), -2, 2).tolist()))

    def call(self, cli, req):
        f = cli.call_async(req)
        while not f.done(): time.sleep(0.002)
        return f.result()

    def put(self, name, x, y, z, yaw=0.0):
        rq = SetEntityState.Request(); s = rq.state; s.name = name; s.reference_frame = 'world'
        s.pose.position.x, s.pose.position.y, s.pose.position.z = float(x), float(y), float(z)
        s.pose.orientation.z, s.pose.orientation.w = float(np.sin(yaw / 2)), float(np.cos(yaw / 2))
        self.call(self.scli, rq)

    def get(self, name):
        rq = GetEntityState.Request(); rq.name = name; rq.reference_frame = 'world'
        pose = self.call(self.gcli, rq).state.pose
        q = pose.orientation
        yaw = float(np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        return np.array([pose.position.x, pose.position.y, pose.position.z]), yaw

    def wait(self, T):
        t0 = self.simt
        while self.simt - t0 < T: time.sleep(0.002)

    def fresh(self, attr):
        setattr(self, attr, None)
        t = time.time()
        while getattr(self, attr) is None and time.time() - t < 10: time.sleep(0.01)
        return getattr(self, attr)


def sig(T, t):
    s = np.clip(t / T, 0, 1)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5, (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / T


def move(q1, T, g):
    n.grip = g
    q0 = n.q_cmd.copy(); q1 = np.array(q1); t0 = n.simt
    while n.simt - t0 < T:
        s, sd = sig(T, n.simt - t0)
        n.ref = (q0 + (q1 - q0) * s, (q1 - q0) * sd); time.sleep(0.002)
    n.ref = (q1, np.zeros(6)); n.q_cmd = q1.copy()


def play(path, T, g):
    n.grip = g
    N = len(path) - 1; t0 = n.simt
    while n.simt - t0 < T:
        s, sd = sig(T, n.simt - t0)
        u = s * N; i = min(int(u), N - 1)
        seg = path[i + 1] - path[i]
        n.ref = (path[i] + seg * (u - i), seg * N * sd); time.sleep(0.002)
    n.ref = (path[-1], np.zeros(6)); n.q_cmd = path[-1].copy()


def hold(T, g):
    n.grip = g; n.wait(T)


def park(name):
    i = POOL.index(name)
    n.put(name, 1.5, -0.60 + 0.16 * i, HZ[name.rsplit('_', 1)[0]])


def wrap(a, period):
    return (a + period / 2) % period - period / 2


def in_bin(name):
    p, _ = n.get(name)
    for k in range(4):
        if abs(p[0] - BIN_X[k]) < 0.065 and abs(p[1] - BIN_Y[k]) < 0.07 and p[2] > 0.40:
            return k
    return None


# ---------------------------------------------------------------- detection
srv = None
def start_server():
    global srv
    srv = subprocess.Popen([f'{P}/venv/bin/python', f'{P}/common/yolo_server.py', WEIGHTS],
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    t = time.time()
    while True:
        line = srv.stdout.readline().decode(errors='ignore')
        if line.strip() == 'READY': break
        if not line and srv.poll() is not None:
            raise SystemExit('yolo_server.py exited - check that venv/bin/python has ultralytics')
        if time.time() - t > 180: raise SystemExit('yolo_server.py did not start')


def detect(lead):
    """Returns (cls, x, y, z_top, yaw, ms) of the leading object, or None."""
    if MODE == 'oracle':
        p, yaw = n.get(lead)
        return lead.split('_')[0], p[0], p[1], p[2] + HZ[lead.rsplit('_', 1)[0]], yaw, 0.0
    rgb, dep = n.fresh('rgb'), n.fresh('depth')
    if rgb is None or dep is None:
        print('  no camera image received'); return None
    a = np.frombuffer(bytes(rgb.data), np.uint8).reshape(rgb.height, rgb.width, -1)[:, :, :3]
    z = np.frombuffer(bytes(dep.data), np.float32).reshape(dep.height, dep.width)
    srv.stdin.write(struct.pack('<II', rgb.width, rgb.height) + np.ascontiguousarray(a).tobytes() + np.ascontiguousarray(z).tobytes())
    srv.stdin.flush()
    while True:
        line = srv.stdout.readline().decode(errors='ignore')
        if line.startswith('RESULT '): break
        if not line: raise SystemExit('yolo_server.py died')
    dets = json.loads(line[7:])
    if not dets: return None
    b = max(dets, key=lambda e: e['y'])                    # leading object = largest y
    return b['cls'], b['x'], b['y'], b['zt'], b['yaw'], b['ms']


BIN_N = [0, 0, 0, 0]
def pick_and_sort(lead, det):
    cls, x, y, zt, yaw, _ = det
    plan, err = cp.plan_pick(cls, x, y, zt, yaw, BIN_N[CLASSES.index(cls)])
    if plan is None:
        print('  ' + err); return 'ik_fail', float('nan')
    BIN_N[CLASSES.index(cls)] += 1
    move(cp.Q_HIGH, 2, OPEN)
    play(plan['approach'], 3.5, OPEN)
    move(plan['q_pk'], 1.5, OPEN); hold(1.0, CLOSED)
    move(plan['q_ap'], 1.5, CLOSED); lift_z = float(n.get(lead)[0][2])
    play(plan['carry'], 3.5, CLOSED)
    move(plan['q_pl'], 2, CLOSED)
    hold(0.5, CLOSED); hold(1.0, OPEN)
    move(plan['q_rt'], 2, OPEN); hold(0.3, OPEN)
    play(plan['leave'], 3.5, OPEN)
    move(HOME, 2, OPEN)
    return 'done', lift_z


# ---------------------------------------------------------------- main
rclpy.init(); n = G(); ex = MultiThreadedExecutor(); ex.add_node(n)
threading.Thread(target=ex.spin, daemon=True).start()
n.gcli.wait_for_service(); n.scli.wait_for_service()
while n.simt == 0.0 or n.qm is None: time.sleep(0.05)
if MODE == 'yolo': start_server()

rows = []; t_wall0 = time.time()
for run in range(N_RUNS):
    BIN_N[:] = [0, 0, 0, 0]
    rng = np.random.default_rng(100 + run)
    for nm in POOL: park(nm)
    n.q_cmd = n.qm.copy(); n.ref = (n.qm.copy(), np.zeros(6)); n.grip = OPEN
    move(HOME, 4.0, OPEN); n.wait(1.0)
    if np.abs(n.qm - HOME).max() > 0.1:
        raise SystemExit(f'arm did not reach HOME (max error {np.abs(n.qm - HOME).max():.2f} rad): run ./setup_controllers.sh first')
    queue = [POOL[i] for i in rng.permutation(len(POOL))]
    on_belt = {}; k_pick = 0
    t_last = n.simt; t_progress = n.simt; run_wall0 = time.time(); run_sim0 = n.simt
    while queue or on_belt:
        if n.simt - t_progress > 150:
            print(f'  WARNING run {run}: no progress for 150 s of simulated time, stopping this run'); break
        if queue and all(s['y'] - Y_START > MIN_GAP for s in on_belt.values()):
            nm = queue.pop(0)
            yaw = rng.uniform(-np.pi, np.pi)
            x = BELT_X + rng.uniform(-0.025, 0.025)
            on_belt[nm] = dict(x=x, y=Y_START, z=BELT_TOP + HZ[nm.rsplit('_', 1)[0]] + 0.002, yaw=yaw)
            n.put(nm, x, Y_START, on_belt[nm]['z'], yaw); t_progress = n.simt
        while n.simt - t_last < DT: time.sleep(0.001)
        dt = n.simt - t_last; t_last = n.simt
        for nm, s in on_belt.items():                      # kinematic belt: advance y with the sim clock
            s['y'] += V_BELT * dt
            n.put(nm, s['x'], s['y'], s['z'], s['yaw'])
        lead = max(on_belt, key=lambda k: on_belt[k]['y'], default=None)
        if lead is None or on_belt[lead]['y'] < Y_STOP: continue
        # ---- light barrier tripped: stop the belt, look, pick, sort
        n.wait(0.5)
        t_pick0 = n.simt; w_pick0 = time.time()
        print('  belt stopped, detecting ...')
        gt, gt_yaw = n.get(lead); true_cls = lead.split('_')[0]
        det = detect(lead)
        rec = dict(run=run, k=k_pick, name=lead, true_cls=true_cls, det_cls='', status='', expected_bin=CLASSES.index(true_cls),
                   actual_bin='', sorted_ok=0, det_xy_err_mm='', det_yaw_err_deg='', lift_z='', pick_sim_s='', det_ms='', wall_s='')
        if det is None:
            rec['status'] = 'no_detection'; park(lead)
        else:
            cls, x, y, zt, yaw, ms = det
            rec.update(det_cls=cls, det_ms=round(ms, 1), det_xy_err_mm=round(1000 * float(np.hypot(x - gt[0], y - gt[1])), 2))
            if YAW_PERIOD[true_cls]:
                rec['det_yaw_err_deg'] = round(float(wrap(np.degrees(yaw - gt_yaw), YAW_PERIOD[true_cls])), 2)
            status, lift_z = pick_and_sort(lead, det)
            rec.update(status=status, lift_z=round(lift_z, 3) if lift_z == lift_z else '', pick_sim_s=round(n.simt - t_pick0, 1))
            if status == 'done':
                n.wait(0.5)
                b = in_bin(lead)
                rec['actual_bin'] = '' if b is None else b
                rec['sorted_ok'] = int(b == rec['expected_bin'])
                if b is None:
                    rec['status'] = 'dropped'
                    print('  dropped: final pos', np.round(n.get(lead)[0], 3).tolist())
            if rec['status'] in ('ik_fail', 'dropped'): park(lead)
        rec['wall_s'] = round(time.time() - w_pick0, 1)
        del on_belt[lead]; rows.append(rec)
        print(f"run {run} pick {k_pick} {lead:14s} det={rec['det_cls']:7s} status={rec['status']:12s} "
              f"bin {rec['actual_bin']}/{rec['expected_bin']}  xy_err={rec['det_xy_err_mm']} mm  ok={rec['sorted_ok']}", flush=True)
        k_pick += 1
        for nm in list(on_belt):                           # did the arm disturb the objects still waiting on the belt?
            p, yw = n.get(nm); s = on_belt[nm]
            if p[2] < 0.38 or abs(p[0] - BELT_X) > 0.12:
                print(f'  object {nm} left the belt at {np.round(p, 3).tolist()}: counted as lost')
                tc = nm.split('_')[0]
                rows.append(dict(run=run, k=k_pick, name=nm, true_cls=tc, det_cls='', status='lost', expected_bin=CLASSES.index(tc),
                                 actual_bin='', sorted_ok=0, det_xy_err_mm='', det_yaw_err_deg='', lift_z='', pick_sim_s='', det_ms='', wall_s=''))
                park(nm); del on_belt[nm]
            else:
                s['x'], s['y'], s['yaw'] = float(p[0]), float(p[1]), yw
        n.wait(0.5); t_last = n.simt; t_progress = n.simt
    sim_t, wall_t = n.simt - run_sim0, time.time() - run_wall0
    print(f'  run {run}: sim {sim_t:.0f} s, wall {wall_t:.0f} s, RTF {sim_t / wall_t:.2f}', flush=True)
    if queue or on_belt:
        print(f'  WARNING run {run} ended early: never spawned {queue}; still on the belt {list(on_belt)}')

with open(f'{OUT}/picks.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
ok = sum(r['sorted_ok'] for r in rows)
print(f'\nsorted correctly: {ok}/{len(rows)}   ({MODE} mode, {N_RUNS} run(s), wall time {time.time() - t_wall0:.0f} s)')
print('results in', OUT)
n.ref = None
if srv: srv.stdin.close()
sys.stdout.flush(); rclpy.shutdown(); os._exit(0)
