"""Motion planning for the conveyor sorter, shared by the Gazebo run (system python3, no rendering needed).
Identical to the planning code inside conveyor_sort_mujoco.py: damped-least-squares IK on the MuJoCo UR5e model,
straight-line (Cartesian) transfers at a safe height, joint limits checked before anything moves.
Both simulators therefore execute the same joint-space plan for the same detection."""
import os
import numpy as np
import mujoco

P = '/root/ur5_project'
XML = os.environ.get('CONVEYOR_XML', f'{P}/mujoco_ur5/models/working_ur5e/scene_conveyor.xml')
CLASSES = ['red', 'green', 'blue', 'yellow']
BIN_X, BIN_Y = [0.395, 0.52, 0.395, 0.52], [0.19, 0.19, 0.34, 0.34]
BELT_X, BELT_TOP, Y_STOP = 0.50, 0.41, -0.08
SITE_OFF, HOVER = 0.095, 0.105
HOME = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
DOWN = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)

m = mujoco.MjModel.from_xml_path(XML)
d_ik = mujoco.MjData(m)
site = m.site('attachment_site').id


def wrap(a, period):
    return (a + period / 2) % period - period / 2


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def solve_ik(target, delta, q0):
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
        if n > 0.15:
            dq *= 0.15 / n
        q = q + 0.5 * dq
    d_ik.qpos[:6] = q
    mujoco.mj_forward(m, d_ik)
    return q, float(np.linalg.norm(target - d_ik.site_xpos[site]))


def within_limits(q):
    lo, hi = m.actuator_ctrlrange[:6, 0], m.actuator_ctrlrange[:6, 1]
    jl, jh = m.jnt_range[:6, 0], m.jnt_range[:6, 1]
    lim = m.jnt_limited[:6].astype(bool)
    lo = np.where(lim, np.maximum(lo, jl), lo); hi = np.where(lim, np.minimum(hi, jh), hi)
    return bool(np.all(q >= lo - 1e-6) and np.all(q <= hi + 1e-6))


def plan_line(q_a, pa, da, pb, db, n=10):
    path, q = [q_a], q_a
    for i in range(1, n + 1):
        f = i / n
        q, e = solve_ik(pa + (pb - pa) * f, da + (db - da) * f, q)
        if e > 0.0015 or not within_limits(q):
            return None
        path.append(q)
    return np.array(path)


# closing direction of the fingers in the world frame when the tool is not rotated
_q, _e = solve_ik(np.array([BELT_X, Y_STOP, 0.53]), 0.0, HOME)
_fr, _fl = d_ik.xpos[m.body('finger_r').id], d_ik.xpos[m.body('finger_l').id]
PHI0 = float(np.arctan2(_fr[1] - _fl[1], _fr[0] - _fl[0]))

d_ik.qpos[:6] = HOME
mujoco.mj_forward(m, d_ik)
P_HOME = d_ik.site_xpos[site].copy()
for _dz in (0.20, 0.15, 0.10, 0.05, 0.0):
    P_HIGH = P_HOME + np.array([0.0, 0.0, _dz])
    Q_HIGH, _e = solve_ik(P_HIGH, 0.0, HOME)
    if _e < 0.0015:
        break
assert _e < 0.0015, 'no reachable high park point above the home pose'


def tool_delta(cls, yaw):
    if cls == 'green':
        return 0.0
    if cls == 'blue':
        return float(wrap(yaw - PHI0, np.pi))
    return float(wrap(yaw - PHI0, np.pi / 2))


def plan_pick(cls, x, y, zt, yaw, bin_n):
    """Returns (plan dict, None) or (None, error text).  bin_n = objects already placed in this colour's bin."""
    delta = tool_delta(cls, yaw)
    cz = (zt + BELT_TOP) / 2
    k = CLASSES.index(cls)
    hbin = 0.406 + 0.004 + (zt - BELT_TOP) / 2
    sg = -1 if bin_n % 2 == 0 else 1
    bx, by = BIN_X[k], BIN_Y[k] + 0.025 * sg
    Pw = dict(above_pick=np.array([x, y, cz + SITE_OFF + HOVER]), pick=np.array([x, y, cz + SITE_OFF]),
              above_bin=np.array([bx, by, hbin + SITE_OFF + HOVER]), place=np.array([bx, by, hbin + SITE_OFF]),
              retreat=np.array([bx, by, hbin + SITE_OFF + 0.15]))
    ctx = f'class {cls}, tool angle {np.degrees(delta):.0f} deg'
    approach = plan_line(Q_HIGH, P_HIGH, 0.0, Pw['above_pick'], delta)
    if approach is None: return None, f"straight path 'approach' failed ({ctx})"
    q_ap = approach[-1]
    q_pk, e = solve_ik(Pw['pick'], delta, q_ap)
    if e > 0.0015 or not within_limits(q_pk): return None, f"IK failed at 'pick' ({ctx})"
    carry = plan_line(q_ap, Pw['above_pick'], delta, Pw['above_bin'], delta)
    if carry is None: return None, f"straight path 'carry' failed ({ctx})"
    q_pl, e = solve_ik(Pw['place'], delta, carry[-1])
    if e > 0.0015 or not within_limits(q_pl): return None, f"IK failed at 'place' ({ctx})"
    q_rt, e = solve_ik(Pw['retreat'], delta, q_pl)
    if e > 0.0015 or not within_limits(q_rt): return None, f"IK failed at 'retreat' ({ctx})"
    leave = plan_line(q_rt, Pw['retreat'], delta, P_HIGH, 0.0)
    if leave is None: return None, f"straight path 'leave' failed ({ctx})"
    return dict(delta=delta, approach=approach, q_ap=q_ap, q_pk=q_pk, carry=carry, q_pl=q_pl, q_rt=q_rt, leave=leave), None
