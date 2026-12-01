"""Closed-loop conveyor sorting in MuJoCo.
The belt carries coloured objects to a pick zone and stops; the overhead RGB-D camera looks at the belt;
YOLO (or the true pose, in 'oracle' mode) gives class, position and yaw of the leading object; the UR5e
solves IK, picks it with the same quintic joint moves and finger forces as the earlier pick-and-place
experiment, and drops it into the bin of its (detected) colour.  Then the belt restarts.

Usage (analysis venv, it has mujoco + ultralytics):
  MUJOCO_GL=egl venv/bin/python common/conveyor_sort_mujoco.py [N_RUNS=1] [yolo|oracle] [WEIGHTS] [view]
  'view' opens the live MuJoCo viewer at real time (SPEED=2 plays faster) so you can screen-record it.
One run = the 8 pool objects in a seeded random order.  Results: data/raw/mujoco_conveyor_<mode>/picks.csv
and detection snapshots detect_<run>_<k>.png.

Video: set VIDEO=path.mp4 (and optionally SPEED=3 for 3x time-lapse) to record the oblique 'view' camera with a
status bar, a live score and the YOLO detection as an inset.  Example:
  VIDEO=/root/ur5_project/data/sorting.mp4 SPEED=3 MUJOCO_GL=egl venv/bin/python common/conveyor_sort_mujoco.py 1 yolo"""
import sys, os, csv, time, subprocess, shutil
import numpy as np
import mujoco
from PIL import Image, ImageDraw

P = '/root/ur5_project'
XML = f'{P}/mujoco_ur5/models/working_ur5e/scene_conveyor.xml'
VIEW = 'view' in sys.argv[1:]                    # live MuJoCo viewer window (for screen recording)
ARGS = [a for a in sys.argv[1:] if a != 'view']
N_RUNS = int(ARGS[0]) if len(ARGS) > 0 else 1
MODE = ARGS[1] if len(ARGS) > 1 else 'yolo'
WEIGHTS = ARGS[2] if len(ARGS) > 2 else f'{P}/data/yolo_runs/obb_n/weights/best.pt'
OUT = f'{P}/data/raw/mujoco_conveyor_{MODE}'
os.makedirs(OUT, exist_ok=True)

CLASSES = ['red', 'green', 'blue', 'yellow']
BASES = ['red_cube', 'green_cyl', 'blue_box', 'yellow_cube']
BIN_X, BIN_Y = [0.395, 0.52, 0.395, 0.52], [0.19, 0.19, 0.34, 0.34]
BELT_X, BELT_TOP = 0.50, 0.41
V_BELT, Y_START, Y_STOP, MIN_GAP = 0.08, -0.37, -0.08, 0.12
OPEN, CLOSED = -8.0, 8.0                       # finger motor commands, as in trials_mujoco.py
SITE_OFF = 0.095                               # tool site above the object centre when grasping (0.515 - 0.42)
HOVER = 0.105                                  # 'above' waypoints, as in solve_ik.py
HOME = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
DOWN = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)    # tool z axis pointing down
YAW_PERIOD = {'red': 90, 'yellow': 90, 'blue': 180, 'green': None}
W, H = 640, 480

m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
d_ik = mujoco.MjData(m)
site = m.site('attachment_site').id
if MODE == 'yolo':                                           # loaded BEFORE the EGL renderer: CUDA after EGL segfaults
    import torch
    from ultralytics import YOLO
    model = YOLO(WEIGHTS)
    dev = os.environ.get('YOLO_DEVICE', 'cpu')               # CPU by default (11n is fast enough); YOLO_DEVICE=0 for GPU
    if dev != 'cpu':
        dev = int(dev)
    model.predict(np.zeros((480, 640, 3), np.uint8), imgsz=640, device=dev, verbose=False)   # warm-up
cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, 'top')
ren = mujoco.Renderer(m, H, W)
POOL = [f'{b}_{c}' for b in BASES for c in range(2)]




# ---------------------------------------------------------------- optional video recorder
VIDEO = os.environ.get('VIDEO', '')
SPEED = float(os.environ.get('SPEED', '3'))
FPS, VW, VH = 30, 1280, 720
status_text, inset_img, score = ['Belt running'], [None], [0, 0]       # text, PIL image, [sorted ok, picks done]
vrec = dict(acc=0.0, n=0, pipe=None, tmp=None, cv=None)
if VIDEO:
    from PIL import ImageFont
    ren_v = mujoco.Renderer(m, VH, VW)
    try:
        FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 24)
    except OSError:
        FONT = ImageFont.load_default()
    TITLE = f"MuJoCo  |  UR5e conveyor sorting  |  {'YOLO11n-OBB detection' if MODE == 'yolo' else 'ground-truth poses (oracle)'}"
    vrec['tmp'] = VIDEO[:-4] + '.part.mp4'
    if shutil.which('ffmpeg'):
        vrec['pipe'] = subprocess.Popen(
            ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{VW}x{VH}',
             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '18', '-preset', 'veryfast',
             '-pix_fmt', 'yuv420p', vrec['tmp']], stdin=subprocess.PIPE)
    else:
        import cv2
        vrec['cv'] = cv2.VideoWriter(vrec['tmp'], cv2.VideoWriter_fourcc(*'mp4v'), FPS, (VW, VH))
        print('ffmpeg not found: writing mp4v video with OpenCV (install ffmpeg for a more compatible file)')


def video_frame():
    ren_v.update_scene(d, camera='view')
    im = Image.fromarray(ren_v.render().copy())
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, VW, 46], fill=(18, 18, 22))
    dr.text((18, 9), TITLE, font=FONT, fill=(235, 235, 235))
    dr.text((VW - 18, 9), f'sorted {score[0]} / {score[1]}', font=FONT, fill=(120, 220, 140), anchor='ra')
    dr.rectangle([0, VH - 46, VW, VH], fill=(18, 18, 22))
    dr.text((18, VH - 38), status_text[0], font=FONT, fill=(235, 235, 235))
    if inset_img[0] is not None:
        im.paste(inset_img[0], (VW - 336, 62))
        dr.rectangle([VW - 336, 62, VW - 16, 302], outline=(235, 235, 235), width=2)
    raw = np.asarray(im)
    if vrec['pipe'] is not None:
        vrec['pipe'].stdin.write(raw.tobytes())
    elif vrec['cv'] is not None:
        vrec['cv'].write(raw[:, :, ::-1])
    vrec['n'] += 1


def video_tick():
    vrec['acc'] += m.opt.timestep
    if vrec['acc'] >= SPEED / FPS:
        vrec['acc'] -= SPEED / FPS
        video_frame()


def video_close():
    if not VIDEO:
        return
    for _ in range(FPS * 2):
        video_frame()                                           # hold the last frame for 2 s
    ok = True
    if vrec['pipe'] is not None:
        vrec['pipe'].stdin.close()
        ok = vrec['pipe'].wait() == 0
    else:
        vrec['cv'].release()
    if ok:
        os.replace(vrec['tmp'], VIDEO)
        print(f"video: {VIDEO}  ({vrec['n'] / FPS:.0f} s, {SPEED:g}x speed)")
    else:
        print('ffmpeg failed, video not written')


# ---------------------------------------------------------------- optional live viewer
if VIEW:
    import mujoco.viewer
    VSPEED = float(os.environ.get('SPEED', '1'))
    viewer = mujoco.viewer.launch_passive(m, d)
    viewer.cam.lookat[:] = [0.48, 0.0, 0.47]            # same view as the 'view' camera of the video
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.95, 139.3, -21.4
    vt = dict(acc=0.0, sim=0.0, wall0=None)


def view_tick():
    if vt['wall0'] is None:
        vt['wall0'] = time.time()
    vt['sim'] += m.opt.timestep
    vt['acc'] += m.opt.timestep
    if vt['acc'] >= 1 / 60:
        vt['acc'] -= 1 / 60
        if not viewer.is_running():
            print('viewer closed, stopping')
            sys.exit(0)
        viewer.sync()
        wait = vt['wall0'] + vt['sim'] / VSPEED - time.time()
        if wait > 0:
            time.sleep(wait)                              # keep real-time pace

# ---------------------------------------------------------------- helpers
def wrap(a, period):
    return (a + period / 2) % period - period / 2


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def quintic(a, b, T, t):
    s = np.clip(t / T, 0, 1)
    return a + (b - a) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)


def solve_ik(target, delta, q0):
    """Damped least squares, as solve_ik.py, with the tool rotated by delta about the vertical."""
    Rt = Rz(delta) @ DOWN
    q = q0.copy()
    for _ in range(800):
        d_ik.qpos[:6] = q
        mujoco.mj_forward(m, d_ik)
        pe = target - d_ik.site_xpos[site]
        R = d_ik.site_xmat[site].reshape(3, 3)
        re = 0.5 * sum(np.cross(R[:, i], Rt[:, i]) for i in range(3))
        if np.linalg.norm(pe) < 1e-4 and np.linalg.norm(re) < 1e-3:
            break
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d_ik, jp, jr, site)
        J = np.vstack([jp[:, :6], jr[:, :6]])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), np.concatenate([pe, re]))
        n = np.abs(dq).max()
        if n > 0.15:                                         # limit the step so the solver cannot jump
            dq *= 0.15 / n
        q = q + 0.5 * dq
    d_ik.qpos[:6] = q
    mujoco.mj_forward(m, d_ik)
    return q, float(np.linalg.norm(target - d_ik.site_xpos[site]))


def adr(name):
    j = m.joint(f'{name}_free')
    return j.qposadr[0], j.dofadr[0]


def pos(name):
    return d.xpos[m.body(name).id].copy()


def yaw_of(name):
    w, x, y, z = d.xquat[m.body(name).id]
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def hz_of(name):
    g = m.geom(name)
    return float(g.size[1] if g.type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER else g.size[2])


def park(name):
    i = POOL.index(name)
    qa, da = adr(name)
    d.qpos[qa:qa + 3] = [1.5, -0.6 + 0.16 * i, m.body(name).pos[2]]
    d.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
    d.qvel[da:da + 6] = 0


def spawn(name, rng):
    qa, da = adr(name)
    yaw = rng.uniform(-np.pi, np.pi)
    d.qpos[qa:qa + 3] = [BELT_X + rng.uniform(-0.025, 0.025), Y_START, BELT_TOP + m.body(name).pos[2]]
    d.qpos[qa + 3:qa + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    d.qvel[da:da + 6] = 0


def in_bin(name):
    p = pos(name)
    for k, x in enumerate(BIN_X):
        if abs(p[0] - x) < 0.065 and abs(p[1] - BIN_Y[k]) < 0.07 and p[2] > 0.40:
            return k
    return None


def edge_to_world(ue, ve, dep, cam):
    f = (cam['height'] / 2) / np.tan(np.radians(cam['fovy_deg']) / 2)
    X = (ue - cam['width'] / 2) / f * dep
    Y = -(ve - cam['height'] / 2) / f * dep
    return np.array(cam['pos']) + np.array(cam['R']) @ np.array([X, Y, -dep])


def pose_from_polygon(poly, depth, cam):
    ue, ve = poly[:, 0].mean(), poly[:, 1].mean()
    iu, iv = int(round(ue - 0.5)), int(round(ve - 0.5))
    dep = float(np.median(depth[max(iv - 3, 0):iv + 4, max(iu - 3, 0):iu + 4]))
    pw = edge_to_world(ue, ve, dep, cam)
    e1, e2 = poly[1] - poly[0], poly[2] - poly[1]
    e = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
    return pw[0], pw[1], pw[2], float(np.arctan2(-e[1], e[0]))


def look():
    """Render RGB + depth from the overhead camera."""
    mujoco.mj_forward(m, d)
    ren.disable_depth_rendering()
    ren.update_scene(d, camera='top')
    rgb = ren.render().copy()
    ren.enable_depth_rendering()
    ren.update_scene(d, camera='top')
    depth = ren.render().copy()
    ren.disable_depth_rendering()
    cam = dict(pos=d.cam_xpos[cam_id].copy(), R=d.cam_xmat[cam_id].reshape(3, 3).copy(),
               fovy_deg=float(m.cam_fovy[cam_id]), width=W, height=H)
    return rgb, depth, cam


def detect(on_belt, tag):
    """Returns (cls, x, y, z_top, yaw, latency_ms) of the leading object, or None."""
    if MODE == 'oracle':
        lead = max(on_belt, key=lambda n: pos(n)[1])
        p = pos(lead)
        return lead.split('_')[0], p[0], p[1], p[2] + hz_of(lead), yaw_of(lead), 0.0
    rgb, depth, cam = look()
    t0 = time.perf_counter()
    r = model.predict(rgb[:, :, ::-1].copy(), imgsz=640, conf=0.25, device=dev, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000
    if r.obb is None or len(r.obb) == 0:
        Image.fromarray(rgb).save(f'{OUT}/detect_{tag}.png')
        return None
    polys = r.obb.xyxyxyxy.cpu().numpy().reshape(-1, 4, 2)
    clss = r.obb.cls.cpu().numpy().astype(int)
    confs = r.obb.conf.cpu().numpy()
    poses = [pose_from_polygon(p, depth, cam) for p in polys]
    im = Image.fromarray(rgb)
    dr = ImageDraw.Draw(im)
    for p, c, cf in zip(polys, clss, confs):
        dr.polygon([tuple(q) for q in p], outline=(255, 255, 255))
        dr.text((p[0][0], p[0][1] - 12), f'{CLASSES[c]} {cf:.2f}', fill=(255, 255, 255))
    im.save(f'{OUT}/detect_{tag}.png')
    inset_img[0] = im.resize((320, 240))
    k = int(np.argmax([ps[1] for ps in poses]))          # leading object = largest y
    x, y, zt, yaw = poses[k]
    return CLASSES[clss[k]], x, y, zt, yaw, ms


# closing direction of the fingers in the world frame when the tool is not rotated
_q, _e = solve_ik(np.array([BELT_X, Y_STOP, 0.53]), 0.0, HOME)
_fr, _fl = d_ik.xpos[m.body('finger_r').id], d_ik.xpos[m.body('finger_l').id]
PHI0 = float(np.arctan2(_fr[1] - _fl[1], _fr[0] - _fl[0]))
print(f'finger closing axis at tool yaw 0: {np.degrees(PHI0):.1f} deg '
      f'(finger_r - finger_l = {np.round(_fr - _fl, 3)}), IK check {1000 * _e:.2f} mm')


def tool_delta(cls, yaw):
    """Rotation of the tool about the vertical so that the fingers close across the object."""
    if cls == 'green':
        return 0.0                                          # cylinder: any angle works
    if cls == 'blue':
        return float(wrap(yaw - PHI0, np.pi))   # close across the long side (60 mm; the short side, 30 mm, equals the minimum finger gap)
    return float(wrap(yaw - PHI0, np.pi / 2))               # cube: align with a face


def step():
    mujoco.mj_step(m, d)
    if VIDEO:
        video_tick()
    if VIEW:
        view_tick()


def move(q1, T, g):
    q0 = d.ctrl[:6].copy(); t0 = d.time
    while d.time - t0 < T:
        d.ctrl[:6] = quintic(q0, q1, T, d.time - t0)
        d.ctrl[6:8] = g
        step()


def hold(T, g):
    t0 = d.time
    d.ctrl[6:8] = g
    while d.time - t0 < T:
        step()


BIN_N = [0, 0, 0, 0]


def check(tag, target):
    """Prints a line when the real tool position is far from where the plan says it should be."""
    e = 1000 * float(np.linalg.norm(d.site_xpos[site] - target))
    if e > 40:
        lo, hi = m.actuator_ctrlrange[:6, 0], m.actuator_ctrlrange[:6, 1]
        print(f'  TRACKING {tag}: tool is {e:.0f} mm from target {np.round(target, 3).tolist()}, '
              f'actual {np.round(d.site_xpos[site], 3).tolist()}, ctrl {np.round(d.ctrl[:6], 2).tolist()}, '
              f'ctrlrange ok={bool(np.all(d.ctrl[:6] >= lo) and np.all(d.ctrl[:6] <= hi))}')


def within_limits(q):
    lo, hi = m.actuator_ctrlrange[:6, 0], m.actuator_ctrlrange[:6, 1]
    jl, jh = m.jnt_range[:6, 0], m.jnt_range[:6, 1]
    lim = m.jnt_limited[:6].astype(bool)
    lo = np.where(lim, np.maximum(lo, jl), lo); hi = np.where(lim, np.minimum(hi, jh), hi)
    return bool(np.all(q >= lo - 1e-6) and np.all(q <= hi + 1e-6))


def plan_line(q_a, pa, da, pb, db, n=10):
    """Joint path that follows a straight line pa -> pb in the world (tool yaw da -> db). None if IK fails."""
    path, q = [q_a], q_a
    for i in range(1, n + 1):
        f = i / n
        q, e = solve_ik(pa + (pb - pa) * f, da + (db - da) * f, q)
        if e > 0.0015 or not within_limits(q):
            return None
        path.append(q)
    return np.array(path)


def play(path, T, g):
    n = len(path) - 1
    t0 = d.time
    while d.time - t0 < T:
        s = quintic(0.0, 1.0, T, d.time - t0) * n
        i = min(int(s), n - 1)
        d.ctrl[:6] = path[i] + (path[i + 1] - path[i]) * (s - i)
        d.ctrl[6:8] = g
        step()
    d.ctrl[:6] = path[-1]


# high park point: straight above the home pose (derived from the model, so it is always on the home branch)
d_ik.qpos[:6] = HOME
mujoco.mj_forward(m, d_ik)
P_HOME = d_ik.site_xpos[site].copy()
for _dz in (0.20, 0.15, 0.10, 0.05, 0.0):
    P_HIGH = P_HOME + np.array([0.0, 0.0, _dz])
    Q_HIGH, _e = solve_ik(P_HIGH, 0.0, HOME)
    if _e < 0.0015:
        break
print('joint ctrl range:', np.round(m.actuator_ctrlrange[:6], 2).tolist(), ' HOME within limits:', within_limits(HOME))
print(f'home tool point {np.round(P_HOME, 3).tolist()}, high park point {np.round(P_HIGH, 3).tolist()} (err {1000 * _e:.2f} mm)')
assert _e < 0.0015, 'no reachable high park point above the home pose'


def pick_and_sort(name, det):
    """Executes one pick + place with straight-line (Cartesian) transfers at a safe height.
    Returns (status, lift_z)."""
    cls, x, y, zt, yaw, _ = det
    delta = tool_delta(cls, yaw)
    cz = (zt + BELT_TOP) / 2                                 # object centre height from the measured top
    k = CLASSES.index(cls)
    hbin = 0.406 + 0.004 + (zt - BELT_TOP) / 2               # object centre when released just above the bin floor
    sg = -1 if BIN_N[k] % 2 == 0 else 1
    bx, by = BIN_X[k], BIN_Y[k] + 0.025 * sg                     # 2nd object of a colour goes to the other half of the bin
    P = dict(above_pick=np.array([x, y, cz + SITE_OFF + HOVER]), pick=np.array([x, y, cz + SITE_OFF]),
             above_bin=np.array([bx, by, hbin + SITE_OFF + HOVER]), place=np.array([bx, by, hbin + SITE_OFF]),
             retreat=np.array([bx, by, hbin + SITE_OFF + 0.15]))
    paths = {}
    plan = [('approach', Q_HIGH, P_HIGH, 0.0, 'above_pick', delta), ('carry', None, 'pick_up', delta, 'above_bin', delta),
            ('leave', None, 'retreat', delta, 'high', 0.0)]
    # ---- plan everything first, so a failure never leaves the arm half-way
    ok = True
    def line(tag, qa, pa, da, pb, db):
        nonlocal ok
        pth = plan_line(qa, pa, da, pb, db)
        if pth is None:
            print(f"  IK failed on the straight path '{tag}': tool angle {np.degrees(delta):.0f} deg, "
                  f"from {np.round(pa, 3).tolist()} to {np.round(pb, 3).tolist()}, class {cls}")
            ok = False
        paths[tag] = pth
        return pth
    def point(tag, p, dl, q0):
        nonlocal ok
        q, e = solve_ik(p, dl, q0)
        if e > 0.0015 or not within_limits(q):
            print(f"  IK failed (or joint limit) at '{tag}': error {1000 * e:.1f} mm, tool angle {np.degrees(dl):.0f} deg, "
                  f"target {np.round(p, 3).tolist()}, class {cls}")
            ok = False
        return q
    pa_ = line('approach', Q_HIGH, P_HIGH, 0.0, P['above_pick'], delta)
    if not ok: return 'ik_fail', float('nan')
    q_ap = pa_[-1]
    q_pk = point('pick', P['pick'], delta, q_ap)
    if not ok: return 'ik_fail', float('nan')
    pc = line('carry', q_ap, P['above_pick'], delta, P['above_bin'], delta)
    if not ok: return 'ik_fail', float('nan')
    q_ab = pc[-1]
    q_pl = point('place', P['place'], delta, q_ab)
    q_rt = point('retreat', P['retreat'], delta, q_pl)
    if not ok: return 'ik_fail', float('nan')
    pl = line('leave', q_rt, P['retreat'], delta, P_HIGH, 0.0)
    if not ok: return 'ik_fail', float('nan')
    BIN_N[k] += 1
    # ---- execute
    move(Q_HIGH, 2, OPEN); check('high park', P_HIGH)
    play(paths['approach'], 3.5, OPEN); check('above_pick', P['above_pick'])
    move(q_pk, 1.5, OPEN); check('pick', P['pick']); hold(1.0, CLOSED)
    move(q_ap, 1.5, CLOSED); lift_z = float(pos(name)[2])
    play(paths['carry'], 3.5, CLOSED); check('above_bin', P['above_bin'])
    move(q_pl, 2, CLOSED); check('place', P['place'])
    hold(0.5, CLOSED); hold(1.0, OPEN)
    move(q_rt, 2, OPEN); hold(0.3, OPEN); check('retreat', P['retreat'])
    play(paths['leave'], 3.5, OPEN); check('high park (back)', P_HIGH)
    move(HOME, 2, OPEN)
    return 'done', lift_z


# ---------------------------------------------------------------- main loop
rows = []
t_wall0 = time.time()
for run in range(N_RUNS):
    BIN_N[:] = [0, 0, 0, 0]
    rng = np.random.default_rng(100 + run)
    mujoco.mj_resetData(m, d)
    d.qpos[:6] = HOME; d.ctrl[:6] = HOME; d.ctrl[6:8] = OPEN
    for n in POOL:
        park(n)
    mujoco.mj_forward(m, d)
    for _ in range(250):
        step()
    queue = [POOL[i] for i in rng.permutation(len(POOL))]
    on_belt, k_pick, guard = [], 0, 0
    ANOM = set()
    t_progress = d.time                                       # sim time of the last pick / spawn
    while (queue or on_belt) and guard < 2_000_000:
        guard += 1
        if d.time - t_progress > 150:
            print(f'  WARNING run {run}: no progress for 150 s of simulated time, stopping this run')
            break
        if queue and all(pos(n)[1] - Y_START > MIN_GAP for n in on_belt):
            n = queue.pop(0); spawn(n, rng); on_belt.append(n); t_progress = d.time
        for n in on_belt:
            d.qvel[adr(n)[1] + 1] = V_BELT                    # kinematic belt: +y velocity
        step()
        for n in list(on_belt):                               # an object that fell off or was knocked off the belt
            p_ = pos(n)
            if n not in ANOM and (p_[1] < Y_START - 0.01 or abs(p_[0] - BELT_X) > 0.07 or p_[2] > BELT_TOP + 0.06):
                ANOM.add(n)                                   # first sign that the object is leaving its path
                bid_ = m.body(n).id
                print(f'  ANOMALY {n}: t={d.time:.2f}s pos={np.round(p_, 3).tolist()} vel={np.round(d.qvel[adr(n)[1]:adr(n)[1] + 3], 3).tolist()}')
                for c in d.contact[:d.ncon]:
                    if bid_ in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]):
                        print('     contact', m.geom(c.geom1).name or m.body(m.geom_bodyid[c.geom1]).name, '<->',
                              m.geom(c.geom2).name or m.body(m.geom_bodyid[c.geom2]).name, f'dist={1000 * c.dist:.1f} mm')
            if p_[2] < 0.38 or abs(p_[0] - BELT_X) > 0.12:
                print(f'  object {n} left the belt at {np.round(p_, 3).tolist()}: counted as lost')
                bid = m.body(n).id
                for c in d.contact[:d.ncon]:
                    b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                    if bid in (b1, b2):
                        o = b2 if b1 == bid else b1
                        print('     contact with body:', m.body(o).name or o)
                tc = n.split('_')[0]
                rows.append(dict(run=run, k=k_pick, name=n, true_cls=tc, det_cls='', status='lost',
                                 expected_bin=CLASSES.index(tc), actual_bin='', sorted_ok=0, det_xy_err_mm='',
                                 det_yaw_err_deg='', lift_z='', pick_sim_s='', det_ms=''))
                score[1] += 1
                park(n); on_belt.remove(n); t_progress = d.time
        if not on_belt and not queue:
            break
        lead = max(on_belt, key=lambda n: pos(n)[1], default=None)
        if lead is None or pos(lead)[1] < Y_STOP:
            continue
        # ---- light barrier tripped: stop the belt, look, pick, sort
        for n in on_belt:
            d.qvel[adr(n)[1]:adr(n)[1] + 6] = 0
        for _ in range(250):
            step()
        t_pick0 = d.time
        status_text[0] = 'Belt stopped: camera + detector'
        print('  belt stopped, detecting ...')
        gt = pos(lead); gt_yaw = yaw_of(lead); true_cls = lead.split('_')[0]
        det = detect(on_belt, f'{run}_{k_pick}')
        rec = dict(run=run, k=k_pick, name=lead, true_cls=true_cls, det_cls='', status='', expected_bin=CLASSES.index(true_cls),
                   actual_bin='', sorted_ok=0, det_xy_err_mm='', det_yaw_err_deg='', lift_z='', pick_sim_s='', det_ms='')
        if det is None:
            rec['status'] = 'no_detection'
            park(lead)
        else:
            cls, x, y, zt, yaw, ms = det
            rec.update(det_cls=cls, det_ms=round(ms, 1),
                       det_xy_err_mm=round(1000 * float(np.hypot(x - gt[0], y - gt[1])), 2))
            if YAW_PERIOD[true_cls]:
                rec['det_yaw_err_deg'] = round(float(wrap(np.degrees(yaw - gt_yaw), YAW_PERIOD[true_cls])), 2)
            status_text[0] = f'Picking {cls} object, placing it in the {cls} bin'
            status, lift_z = pick_and_sort(lead, det)
            rec.update(status=status, lift_z=round(lift_z, 3) if lift_z == lift_z else '',
                       pick_sim_s=round(d.time - t_pick0, 1))
            if status == 'done':
                b = in_bin(lead)
                rec['actual_bin'] = '' if b is None else b
                rec['sorted_ok'] = int(b == rec['expected_bin'])
                if b is None:
                    rec['status'] = 'dropped'
                    print('  dropped: final pos', np.round(pos(lead), 3).tolist(), 'target bin x', BIN_X[CLASSES.index(cls)])
            if rec['status'] in ('ik_fail', 'dropped'):
                park(lead)
        on_belt.remove(lead)
        rows.append(rec)
        score[0] += rec['sorted_ok']; score[1] += 1
        status_text[0] = 'Sorted correctly' if rec['sorted_ok'] else f"Failed ({rec['status']})"
        inset_img[0] = None
        print(f"run {run} pick {k_pick} {lead:14s} det={rec['det_cls']:7s} status={rec['status']:12s} "
              f"bin {rec['actual_bin']}/{rec['expected_bin']}  xy_err={rec['det_xy_err_mm']} mm  ok={rec['sorted_ok']}")
        k_pick += 1
        d.ctrl[:6] = HOME; d.ctrl[6:8] = OPEN
        for _ in range(250):
            step()
        status_text[0] = 'Belt running'
        t_progress = d.time
    if queue or on_belt:
        print(f'  WARNING run {run} ended early: {len(queue)} object(s) never spawned {queue}; '
              f'still on the belt: {[(n, np.round(pos(n), 3).tolist()) for n in on_belt]}')

video_close()
if VIEW:
    time.sleep(3)
    viewer.close()
with open(f'{OUT}/picks.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
ok = sum(r['sorted_ok'] for r in rows)
print(f'\nsorted correctly: {ok}/{len(rows)}   ({MODE} mode, {N_RUNS} run(s), wall time {time.time() - t_wall0:.0f} s)')
print('results in', OUT)
if VIEW:
    sys.stdout.flush()
    os._exit(0)                      # skips the viewer/EGL teardown, which can crash after the results are saved
