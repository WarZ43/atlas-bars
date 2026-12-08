"""Forward arm FK for initialization; hand-rooted FK for the running task."""
import xml.etree.ElementTree as ET
import numpy as np
from utils.TransformHelpers import Rotn as rotation
from hw5code.KinematicChain import KinematicChain, JointType

class Arm:
    """ pelvis->hand chain"""
    def __init__(self, node, urdf, side):
        # node: ROS node used by the course chain to receive /robot_description.
        # urdf: path to the matching Atlas URDF file, used to read joint limits.
        # side: 'l' for the left arm or 'r' for the right arm.
        self.names = [
            'back_bkz', 'back_bky', 'back_bkx',
            f'{side}_arm_shz', f'{side}_arm_shx',
            f'{side}_arm_ely', f'{side}_arm_elx',
            f'{side}_arm_wry', f'{side}_arm_wrx', f'{side}_arm_wry2',
        ]
        self.chain = KinematicChain(node, 'pelvis', side + '_hand', self.names)
        joints = {j.get('name'): j for j in ET.parse(urdf).getroot().findall('joint')}
        self.lower = np.array([float(joints[n].find('limit').get('lower')) for n in self.names])
        self.upper = np.array([float(joints[n].find('limit').get('upper')) for n in self.names])

    def fkin(self, q):
  
        q = np.asarray(q, dtype=float)
        if q.shape != (10,):
            raise ValueError('Expected three back angles followed by seven arm angles')
        T = np.eye(4)
        points, axes, frames = [], [], []
        for step in self.chain.chain:
            T = T @ step.Tshift
            if step.type == JointType.FIXED:
                continue
            if step.type != JointType.REVOLUTE:
                raise ValueError('Expected revolute Atlas back/arm joints')
            turn = np.eye(4)
            turn[:3, :3] = rotation(step.nlocal, q[step.dof])
            T = T @ turn
            points.append(T[:3, 3].copy())
            axes.append(T[:3, :3] @ step.nlocal)
            frames.append(T.copy())
        return T, np.array(points), np.array(axes), np.array(frames)


class HandChain:
    """Anchored hand->torso"""
    def __init__(self, arm, anchor):
        # arm: the Arm object for this hand (its pelvis->hand geometry).
        # anchor: 4x4 hand pose in world coordinates at zero grip angle;
        #         rotation in [:3, :3], position in meters in [:3, 3].
        self.arm = arm
        self.anchor = np.array(anchor, dtype=float, copy=True)
        self.lower = np.r_[-np.inf, arm.lower[3:]]
        self.upper = np.r_[np.inf, arm.upper[3:]]

    def fkin(self, q, back):
        q = np.asarray(q, dtype=float)
        if q.shape != (8,):
            raise ValueError('Expected grip angle followed by seven arm angles')
        T_PH, _, axes_P, frames_P = self.arm.fkin(np.r_[back, q[1:]])
        T_WH = self.anchor.copy()
        T_WH[:3, :3] = rotation([1, 0, 0], q[0]) @ T_WH[:3, :3]
        T_WP = T_WH @ np.linalg.inv(T_PH)
        T_WT = T_WP @ frames_P[2]
        points = np.empty((8, 3))
        axes = np.empty((8, 3))
        frames = np.empty((8, 4, 4))
        points[0], axes[0], frames[0] = T_WH[:3, 3], [1, 0, 0], T_WH
        for i in range(7):
            frames[i+1] = T_WP @ frames_P[i+3]
            points[i+1] = frames[i+1, :3, 3]
            axes[i+1] = -T_WP[:3, :3] @ axes_P[i+3]
        return T_WT, points, axes, frames


def elbow_clearance(T_WP, frames, axes, Jt, anchor_side, elbow_side, k=2):
    """Lateral clearance y_dist of elbow_side's elbow from the torso midplane, and dy_dist/dq (17,).
    anchor_side: anchored hand ('l'/'r'); elbow_side: 0 left arm, 1 right arm;
    k: arm-joint index of the elbow (ely = 2).
    """
    a = 0 if anchor_side == 'l' else 1
    R, p = T_WP[:3, :3], T_WP[:3, 3]
    x_T = R @ frames[a][2][:3, 3] + p
    x_E = R @ frames[elbow_side][k+3][:3, 3] + p
    R_T = R @ frames[a][2][:3, :3]
    n = np.array([0., 1., 0.]) if elbow_side == 0 else np.array([0., -1., 0.])
    n_W = R_T @ n
    d = x_E - x_T

    JE = np.zeros((3, 17))
    for i in range(7):                                # anchored arm: everything torso-side rotates about -axis
        if i == 5 or (elbow_side == a and i < k):     # locked wrx; shoulder joints don't move elbow
            continue
        axis = R @ axes[a][i+3]
        pos = R @ frames[a][i+3][:3, 3] + p
        JE[:, 3+7*a+i] = -np.cross(axis, x_E - pos)
    if elbow_side != a:                               # free arm: joints swing the elbow about +axis
        for i in range(k):
            axis = R @ axes[elbow_side][i+3]
            pos = R @ frames[elbow_side][i+3][:3, 3] + p
            JE[:, 3+7*elbow_side+i] = np.cross(axis, x_E - pos)

    y_dist = n_W @ d
    #dist = np.linalg.norm(d)
    row = n_W @ (JE - Jt[:3]) - np.cross(d, n_W) @ Jt[3:]
    #u = dist / s
    #row = u @ (JE - Jt[:3])
    return y_dist, row

def jacobian(torso_position, joint_origins, joint_axes):
    """Return a finite NumPy array (6,8), all expressed in WORLD.
    """
    J = np.empty((6, 8))
    J[:3] = np.cross(joint_axes, torso_position - joint_origins).T
    J[3:] = joint_axes.T
    return J


def full_jacobian(T_WP, tips, frames, axes, side):
    """Return world-frame hand, torso, pelvis Jacobians (Jr, Jt, Jp), each 6x17.
    Columns: back(3), left arm(7), right arm(7). Side is the anchored hand.
    """
    Jr_arm, Jt_arm = jacobian_without_back(T_WP, tips, frames, axes, side)
    Jr = np.zeros((6, 17))
    Jt = np.zeros((6, 17))
    Jp = np.zeros((6, 17))
    # Back motion moves the pelvis, not the torso or free hand relative to the anchor.
    Jr[:, 3:] = Jr_arm
    Jt[:, 3:] = Jt_arm

    s = 0 if side == 'l' else 1
    R, p = T_WP[:3, :3], T_WP[:3, 3]
    for i in range(10):
        axis = R @ axes[s][i]
        pos = R @ frames[s][i][:3, 3] + p
        column = i if i < 3 else i + 7*s
        Jp[:3, column] = -np.cross(axis, p - pos)
        Jp[3:, column] = -axis
    # lock the anchored wrx
    Jp[:, 8+7*s] = 0.
    return Jr, Jt, Jp


def jacobian_without_back(T_WP, tips, frames, axes, side):
    """Hand-to-hand from side ('l' or 'r'), excluding the back joints to pelvis.
    Return (Jr, Jt), each (6, 14), expressed in world coordinates:
    Jr: free-hand velocity; Jt: upper-torso velocity (linear xyz, then angular xyz).
    Columns: left arm(7), right arm(7).
    """
    s = 0 if side == 'l' else 1          # anchored (fixed) hand index; free hand is (1-s)
    R, p = T_WP[:3, :3], T_WP[:3, 3]     # pelvis rotation and position in world

    x_T = R @ frames[s][2][:3, 3] + p    # upper-torso origin in world
    x_H = R @ tips[1-s][:3, 3] + p       # free hand origin in world

    Jr = np.zeros((6, 14))
    Jt = np.zeros((6, 14))
    for i in range(7):
        # Anchored arm: the hand is fixed, so a positive step in this joint
        # rotates everything proximal to it (torso, free arm) about -axis.
        axis = R @ axes[s][i+3]              # arm joint rotation axis
        pos = R @ frames[s][i+3][:3, 3] + p  # arm joint position in world
        column = 7*s + i
        Jt[:3, column] = -np.cross(axis, x_T - pos)
        Jt[3:, column] = -axis
        Jr[:3, column] = -np.cross(axis, x_H - pos)
        Jr[3:, column] = -axis

        # Free arm: rotates only the free hand (distal), about +axis.
        axis = R @ axes[1-s][i+3]
        pos = R @ frames[1-s][i+3][:3, 3] + p
        column = 7*(1-s) + i
        Jr[:3, column] = np.cross(axis, x_H - pos)
        Jr[3:, column] = axis
    # lock the anchored wrx
    Jr[:, 5+7*s] = 0.
    Jt[:, 5+7*s] = 0.
    return Jr, Jt
