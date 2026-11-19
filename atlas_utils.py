"""Forward arm FK for initialization; hand-rooted FK for the running task."""
import xml.etree.ElementTree as ET
import numpy as np
from utils.TransformHelpers import Rotn as rotation, R_from_RPY

SUFFIXES = ('shz', 'shx', 'ely', 'elx', 'wry', 'wrx', 'wry2')

def origin(joint):
    element = joint.find('origin')
    T = np.eye(4)
    if element is not None:
        T[:3, 3] = np.fromstring(element.get('xyz', '0 0 0'), sep=' ')
        r, p, y = np.fromstring(element.get('rpy', '0 0 0'), sep=' ')
        T[:3, :3] = R_from_RPY(r, p, y)
    return T

class Arm:
    """Store the geometry of ONE arm, read from the existing Atlas URDF.

    This class follows the original torso -> hand direction. Specify 'l' or 'r' as the side
    """
    def __init__(self, urdf, side):

        joints = {j.get('name'): j for j in ET.parse(urdf).getroot().findall('joint')}


        self.names = [side + '_arm_' + s for s in SUFFIXES]


        self.shifts = [origin(joints[n]) for n in self.names]

        self.axes = [np.fromstring(joints[n].find('axis').get('xyz'), sep=' ') for n in self.names]

        self.lower = np.array([float(joints[n].find('limit').get('lower')) for n in self.names])
        self.upper = np.array([float(joints[n].find('limit').get('upper')) for n in self.names])

    def fkin(self, q):
        """Compute geometry at seven supplied joint angles (radians).

        Returns:
            T: (4,4) hand pose relative to utorso; maps hand coordinates
               into torso coordinates.
            points: (7,3) joint positions expressed in utorso.
            axes: (7,3) joint rotation axes expressed in utorso.
        """
        q = np.asarray(q, dtype=float)
        if q.shape != (7,):
            raise ValueError('Expected seven joint angles')

        T = np.eye(4)
        points, axes = [], []

        for shift, axis, angle in zip(self.shifts, self.axes, q):
            T = T @ shift

            points.append(T[:3, 3].copy())
            axes.append(T[:3, :3] @ axis)

            turn = np.eye(4)
            turn[:3, :3] = rotation(axis, angle)
            T = T @ turn


        return T, np.array(points), np.array(axes)


class HandChain:
    """Fixed bar -> free grip hinge -> reversed arm -> torso.

    Coordinates stay [grip, shz, shx, ely, elx, wry, wrx, wry2].
    Physical arm angles have the original URDF signs, despite reverse traversal.
    """
    def __init__(self, arm, anchor):
        # The node chooses this world hand pose at zero grip angle.
        self.arm = arm
        self.anchor = np.array(anchor, dtype=float, copy=True)
        self.lower = np.r_[-np.inf, arm.lower]
        self.upper = np.r_[np.inf, arm.upper]

    def fkin(self, q):
        """Return torso T, origins, signed axes, joint frames, all in WORLD.

        Shapes: (4,4), (8,3), (8,3), (8,4,4). Indices match q, not
        reverse traversal order. frames[i] locates joint i at this pose;
        axes[i] already includes the reverse-chain sign. The grip axis is
        world x, matching the displayed bars. All eight joints are revolute.
        """
        q = np.asarray(q, dtype=float)
        if q.shape != (8,):
            raise ValueError('Expected grip angle followed by seven arm angles')
        T = self.anchor.copy()
        T[:3,:3] = rotation([1,0,0], q[0]) @ T[:3,:3]
        points = np.empty((8,3))
        axes = np.empty((8,3))
        frames = np.empty((8,4,4))
        points[0], axes[0], frames[0] = T[:3,3], [1,0,0], T
        for i in range(6,-1,-1):
            points[i+1] = T[:3,3]
            axes[i+1] = -T[:3,:3] @ self.arm.axes[i]
            frames[i+1] = T
            turn = np.eye(4)
            turn[:3,:3] = rotation(self.arm.axes[i], -q[i+1])
            T = T @ turn @ np.linalg.inv(self.arm.shifts[i])
        return T, points, axes, frames


def jacobian(torso_position, joint_origins, joint_axes):
    """Return a finite NumPy array (6,8), all expressed in WORLD.

    """
    #raise NotImplementedError('Implement jacobian() in atlas_utils.py (6x8)')
    J = np.empty((6, 8))
    J[:3] = np.cross(joint_axes, torso_position - joint_origins).T
    J[3:] = joint_axes.T
    return J

