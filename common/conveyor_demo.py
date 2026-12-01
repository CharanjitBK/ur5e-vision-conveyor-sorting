"""Belt + bins check, no robot motion.  Objects are spawned one at a time at the belt start, the belt
carries them in +y, stops when the leading object reaches the pick zone (a 'light barrier' at y = Y_STOP),
a snapshot is saved, the object is dropped into its colour bin (stand-in for the robot), the belt restarts.
Usage: MUJOCO_GL=egl python3 conveyor_demo.py [SEED=0] [OUT=data/vision/conveyor_demo]"""
import sys, os
import numpy as np
import mujoco

P = '/root/ur5_project'
XML = f'{P}/mujoco_ur5/models/working_ur5e/scene_conveyor.xml'
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
OUT = sys.argv[2] if len(sys.argv) > 2 else f'{P}/data/vision/conveyor_demo'
os.makedirs(OUT, exist_ok=True)

BASES = ['red_cube', 'green_cyl', 'blue_box', 'yellow_cube']
BIN_X, BIN_Y = [0.395, 0.52, 0.395, 0.52], [0.19, 0.19, 0.34, 0.34]
BELT_X, BELT_Y0, BELT_Y1, BELT_TOP = 0.50, -0.40, 0.00, 0.41
V_BELT, Y_START, Y_STOP, MIN_GAP = 0.08, -0.37, -0.08, 0.12
ARM = dict(zip(['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
                'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'],
              [-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]))

m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
ren = mujoco.Renderer(m, 480, 640)
for jn, q in ARM.items():
    try:
        d.qpos[m.joint(jn).qposadr[0]] = q
    except KeyError:
        pass
mujoco.mj_forward(m, d)

rng = np.random.default_rng(SEED)
pool = [f'{b}_{c}' for b in BASES for c in range(2)]
order = [pool[i] for i in rng.permutation(len(pool))]


def adr(name):
    j = m.joint(f'{name}_free')
    return j.qposadr[0], j.dofadr[0]


def pos(name):
    return d.xpos[m.body(name).id].copy()


def spawn(name):
    qa, da = adr(name)
    yaw = rng.uniform(-np.pi, np.pi)
    d.qpos[qa:qa + 3] = [BELT_X + rng.uniform(-0.025, 0.025), Y_START, BELT_TOP + m.body(name).pos[2]]
    d.qpos[qa + 3:qa + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    d.qvel[da:da + 6] = 0


def bin_of(name):
    return BASES.index(name.rsplit('_', 1)[0])


def in_bin(name):
    p = pos(name)
    for k, x in enumerate(BIN_X):
        if abs(p[0] - x) < 0.065 and abs(p[1] - BIN_Y[k]) < 0.07 and p[2] > 0.40:
            return k
    return None


def snapshot(tag):
    ren.update_scene(d, camera='top')
    from PIL import Image
    Image.fromarray(ren.render()).save(f'{OUT}/{tag}.png')


on_belt, queue, done = [], list(order), []
t_stop_events = 0
steps = 0
while (queue or on_belt) and steps < 400_000:
    # spawn next object when the start of the belt is free
    if queue and all(pos(n)[1] - Y_START > MIN_GAP for n in on_belt):
        n = queue.pop(0)
        spawn(n)
        on_belt.append(n)
    # belt: set the +y velocity of every object on it (kinematic belt)
    for n in on_belt:
        qa, da = adr(n)
        d.qvel[da + 1] = V_BELT
    mujoco.mj_step(m, d)
    steps += 1
    lead = max(on_belt, key=lambda n: pos(n)[1], default=None)
    if lead is not None and pos(lead)[1] >= Y_STOP:
        # light barrier: stop the belt, settle, snapshot, 'pick' (drop into the bin by colour)
        for n in on_belt:
            qa, da = adr(n)
            d.qvel[da:da + 6] = 0
        for _ in range(250):
            mujoco.mj_step(m, d)
        snapshot(f'stop_{t_stop_events:02d}_{lead}')
        t_stop_events += 1
        k = bin_of(lead)
        qa, da = adr(lead)
        d.qpos[qa:qa + 3] = [BIN_X[k], BIN_Y[k], 0.44]
        d.qvel[da:da + 6] = 0
        on_belt.remove(lead)
        done.append(lead)
for _ in range(1000):
    mujoco.mj_step(m, d)

ok = sum(in_bin(n) == bin_of(n) for n in done)
print(f'{len(done)} objects handled, {ok} in the right bin, sim time {d.time:.1f} s')
for n in done:
    print(f'  {n:14s} -> bin {in_bin(n)} (expected {bin_of(n)})')
print('snapshots in', OUT)
