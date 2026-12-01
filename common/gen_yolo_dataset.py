"""Renders labelled belt images for YOLO (oriented boxes, 4 colour classes).
Usage: MUJOCO_GL=egl python3 gen_yolo_dataset.py [N_TRAIN=400] [N_VAL=100] [OUT=data/yolo] [N_TEST=100]
Each image: 1-4 objects at random belt positions and yaws, light brightness jitter, pixel noise.
Labels (YOLO-OBB): "class x1 y1 x2 y2 x3 y3 x4 y4" normalised, corners of the object's TOP FACE.
Cylinders get an axis-aligned square (they have no yaw).  A JSON with the true pose is saved next to
every image for later evaluation.  The test split also stores a depth image (meta/test/*.npz).
seeds: train 1000+i, val 5000+i, test 9000+i."""
import sys, os, json
import numpy as np
import mujoco
from PIL import Image, ImageDraw

P = '/root/ur5_project'
XML = f'{P}/mujoco_ur5/models/working_ur5e/scene_conveyor.xml'
N_TRAIN = int(sys.argv[1]) if len(sys.argv) > 1 else 400
N_VAL = int(sys.argv[2]) if len(sys.argv) > 2 else 100
OUT = sys.argv[3] if len(sys.argv) > 3 else f'{P}/data/yolo'
N_TEST = int(sys.argv[4]) if len(sys.argv) > 4 else 100
CLASSES = ['red', 'green', 'blue', 'yellow']
BASES = ['red_cube', 'green_cyl', 'blue_box', 'yellow_cube']       # class id = index
BELT_X, BELT_TOP = 0.50, 0.41
Y_RANGE, X_JIT, MIN_D = (-0.38, -0.02), 0.03, 0.09
HOME = dict(zip(['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
                 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'],
                [-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]))
W, H = 640, 480

m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
ren = mujoco.Renderer(m, H, W)
cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, 'top')
light0 = m.light_diffuse.copy()
head0 = m.vis.headlight.diffuse.copy()
f_pix = (H / 2) / np.tan(np.radians(m.cam_fovy[cam_id]) / 2)


def project(cam_pos, R, pw):
    """world point -> normalised image coords (MuJoCo camera: x right, y up, looks along -z)."""
    pc = R.T @ (np.asarray(pw) - cam_pos)
    dep = -pc[2]
    return (f_pix * pc[0] / dep + W / 2) / W, (-f_pix * pc[1] / dep + H / 2) / H


def geom_half_extent(name):
    g = m.geom(name)
    if g.type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return g.size[0], g.size[0], g.size[1], False
    return g.size[0], g.size[1], g.size[2], True            # hx, hy, hz, has_yaw


def render(seed):
    rng = np.random.default_rng(seed)
    mujoco.mj_resetData(m, d)
    for jn, q in HOME.items():
        try:
            d.qpos[m.joint(jn).qposadr[0]] = q
        except KeyError:
            pass
    # park every pool object, then place 1-4 of them on the belt
    names = [f'{b}_{c}' for b in BASES for c in range(2)]
    for i, n in enumerate(names):
        a = m.joint(f'{n}_free').qposadr[0]
        d.qpos[a:a + 3] = [1.5, -0.6 + 0.16 * i, m.body(n).pos[2]]
    k = int(rng.integers(1, 5))
    chosen = [names[i] for i in rng.permutation(len(names))[:k]]
    pts, placed = [], []
    for n in chosen:
        for _ in range(200):
            p = np.array([BELT_X + rng.uniform(-X_JIT, X_JIT), rng.uniform(*Y_RANGE)])
            if all(np.linalg.norm(p - q) > MIN_D for q in pts):
                break
        else:
            continue
        pts.append(p)
        yaw = float(rng.uniform(-np.pi, np.pi))
        a = m.joint(f'{n}_free').qposadr[0]
        z = BELT_TOP + m.body(n).pos[2]
        d.qpos[a:a + 3] = [p[0], p[1], z]
        d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        placed.append((n, p, z, yaw))
    # light jitter
    s = rng.uniform(0.7, 1.3)
    m.light_diffuse[:] = light0 * s
    m.vis.headlight.diffuse[:] = head0 * rng.uniform(0.7, 1.3)
    mujoco.mj_forward(m, d)
    ren.update_scene(d, camera='top')
    img = ren.render().astype(np.float32)
    img += rng.normal(0, rng.uniform(0, 5), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ren.enable_depth_rendering()
    ren.update_scene(d, camera='top')
    depth = ren.render().copy()
    ren.disable_depth_rendering()
    cam_pos, R = d.cam_xpos[cam_id].copy(), d.cam_xmat[cam_id].reshape(3, 3).copy()

    labels, gt = [], []
    for n, p, z, yaw in placed:
        base = n.rsplit('_', 1)[0]
        hx, hy, hz, has_yaw = geom_half_extent(n)
        ang = yaw if has_yaw else 0.0
        c, sn = np.cos(ang), np.sin(ang)
        corners = []
        for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
            dx, dy = sx * hx, sy * hy
            corners.append((p[0] + c * dx - sn * dy, p[1] + sn * dx + c * dy, z + hz))
        uv = [project(cam_pos, R, q) for q in corners]
        if not all(0 <= u <= 1 and 0 <= v <= 1 for u, v in uv):
            continue
        labels.append(f'{BASES.index(base)} ' + ' '.join(f'{u:.6f} {v:.6f}' for u, v in uv))
        gt.append(dict(name=n, cls=base.split('_')[0], x=float(p[0]), y=float(p[1]),
                       z_top=float(z + hz), yaw=float(yaw), has_yaw=bool(has_yaw)))
    cam = dict(pos=cam_pos.tolist(), R=R.tolist(), fovy_deg=float(m.cam_fovy[cam_id]), width=W, height=H)
    return img, labels, gt, cam, depth


def write_split(split, n, seed0):
    os.makedirs(f'{OUT}/images/{split}', exist_ok=True)
    os.makedirs(f'{OUT}/labels/{split}', exist_ok=True)
    os.makedirs(f'{OUT}/meta/{split}', exist_ok=True)
    for i in range(n):
        img, labels, gt, cam, depth = render(seed0 + i)
        tag = f'{split}_{i:04d}'
        Image.fromarray(img).save(f'{OUT}/images/{split}/{tag}.png')
        open(f'{OUT}/labels/{split}/{tag}.txt', 'w').write('\n'.join(labels) + ('\n' if labels else ''))
        json.dump(dict(objects=gt, camera=cam), open(f'{OUT}/meta/{split}/{tag}.json', 'w'))
        if split == 'test':
            np.savez_compressed(f'{OUT}/meta/{split}/{tag}.npz', depth=depth)
        if split == 'train' and i < 4:                  # overlay to check the labels by eye
            im = Image.fromarray(img)
            dr = ImageDraw.Draw(im)
            for ln in labels:
                v = ln.split()
                xy = [(float(v[1 + 2 * j]) * W, float(v[2 + 2 * j]) * H) for j in range(4)]
                dr.polygon(xy, outline=(255, 255, 255))
                dr.text((xy[0][0], xy[0][1] - 12), CLASSES[int(v[0])], fill=(255, 255, 255))
            im.save(f'{OUT}/check_{i}.png')


write_split('train', N_TRAIN, 1000)
write_split('val', N_VAL, 5000)
write_split('test', N_TEST, 9000)
open(f'{OUT}/data.yaml', 'w').write(
    f'path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n' +
    ''.join(f'  {i}: {c}\n' for i, c in enumerate(CLASSES)))
print(f'wrote {N_TRAIN} train + {N_VAL} val + {N_TEST} test images to {OUT}')
