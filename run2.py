import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from ament_index_python.packages import get_package_share_directory
from sensor_msgs.msg import JointState
from geometry_msgs.msg import TransformStamped, Point, Vector3, Quaternion
from std_msgs.msg import Header, ColorRGBA
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray
from atlas_utils import Arm, jacobian_without_back
from utils.TransformHelpers import Transform_from_Rp, Rotx


class TrajectoryNode(Node):
    def __init__(self):
        super().__init__('atlas_swing')
        self.t, self.dt = 0., 0.01
        urdf = Path(get_package_share_directory('atlas_description'))/'urdf/atlas_v5.urdf'
        joints = {j.get('name'): j for j in ET.parse(urdf).getroot().findall('joint')}
        self.names = [name for name,j in joints.items() if j.get('type') != 'fixed']

        # Bar centers.
        self.bar_positions = np.array([
            [0.412583458,  0.592062025, 2.202803751],
            [0.412583458, -0.892062025, 2.202803751],
        ])

        # choose the starting pose and next bar
        self.arms = [Arm(self, urdf, side) for side in ('l', 'r')]
        self.q0 = np.array([0., 0., 0.,
                           0., 1.0, 1.3, 1.0, 0., 0., 0.,
                           0., -1.0, 1.3, -1.0, 0., 0., 0.])
        self.q = self.q0.copy()
        # back_bkz, back_bky, back_bkx, l_arm_shz, l_arm_shx, l_arm_ely, l_arm_elx, l_arm_wry, l_arm_wrx, l_arm_wry2, r_arm_shz, r_arm_shx, r_arm_ely, r_arm_elx, r_arm_wry, r_arm_wrx, r_arm_wry2
        T_PH, _, _, frames = self.arms[0].fkin(self.q[:10]) # pelvis->left hand transform
        self.anchor = np.linalg.inv(frames[2]) @ T_PH # initial left-hand orientation relative to torso
        self.anchor[:3, 3] = self.bar_positions[0] # use first bar's pose
        self.target = self.bar_positions[1]
        self.alpha, self.beta = 1, 1  #  reaching / torso-up weights
        self.gamma = 4.0  # Error-correction gain.
        self.omega = -0.8       # bar angular speed (rad/s).
        self.theta_reset = 0.8  # positive reset angle magnitude (radians).
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.pubbar = self.create_publisher(MarkerArray, '/bars', 10)
        self.broadcaster = TransformBroadcaster(self)

        # Build the stationary bar markers once; publish them with the robot.
        self.bars = MarkerArray()
        for i, position in enumerate(self.bar_positions):
            bar = Marker(header=Header(frame_id='world'), ns='bars', id=i,
                         type=Marker.CYLINDER, action=Marker.ADD,
                         scale=Vector3(x=0.035,y=0.035,z=0.8),
                         color=ColorRGBA(r=0.9,g=0.65,b=0.1,a=1.))
            bar.pose.position = Point(**dict(zip(('x','y','z'), map(float,position))))
            bar.pose.orientation = Quaternion(y=float(np.sqrt(0.5)), w=float(np.sqrt(0.5)))
            self.bars.markers.append(bar)


        self.create_timer(self.dt, self.update)

    def update(self):
        # reset after certain theta
        if abs(self.omega*self.t) >= self.theta_reset:
            self.q = self.q0.copy()
            self.t = 0.

        # get two pelvis -> hand chains
        tips, frames, axes = [], [], []
        for i in range(2):
            T, _, n, F = self.arms[i].fkin(np.r_[self.q[:3], self.q[3+7*i:10+7*i]])
            tips.append(T)
            frames.append(F)
            axes.append(n)
        # set anchor hand transform
        T_WH = self.anchor.copy()
        T_WH[:3, :3] = Rotx(self.omega*self.t) @ T_WH[:3, :3]
        # compute pelvis, right hand, and torso transforms
        T_WP = T_WH @ np.linalg.inv(tips[0])
        T_WR = T_WP @ tips[1]
        T_WT = T_WP @ frames[0][2]

        # get right hand and torso jacobians
        Jr, Jt = jacobian_without_back(T_WP, tips, frames, axes, side='l')
        # get right hand pose and torso up vector
        p = T_WR[:3, 3]
        up = T_WT[:3, 2]
        w = np.array([self.omega, 0., 0.])
        # compute errors
        vr = self.gamma*(self.target-p) - np.cross(w, p-T_WH[:3, 3])
        vu = self.gamma*(np.array([0., 0., 1.])-up) - np.cross(w, up)
        # compute jacobian for change in up vector
        Ju = np.cross(Jt[3:, :].T, up).T  
        # compute unit costs for reaching and upright
        A = np.vstack((np.sqrt(self.alpha)*Jr[:3, :], np.sqrt(self.beta)*Ju))
        b = np.r_[np.sqrt(self.alpha)*vr, np.sqrt(self.beta)*vu]
        qdot = np.linalg.pinv(A, rcond=1e-8) @ b

        stamp = self.get_clock().now().to_msg()
        values = dict.fromkeys(self.names, 0.)
        for i in range(2):
            values.update(zip(self.arms[i].names, map(float, np.r_[self.q[:3], self.q[3+7*i:10+7*i]])))
        self.pubjoint.publish(JointState(header=Header(stamp=stamp), name=self.names,
                                        position=[values[name] for name in self.names]))
        transform = TransformStamped(header=Header(stamp=stamp, frame_id='world'), child_frame_id='pelvis')
        transform.transform = Transform_from_Rp(T_WP[:3, :3], T_WP[:3, 3])
        self.broadcaster.sendTransform(transform)
        self.pubbar.publish(self.bars)
        self.q[3:] += self.dt*qdot
        self.t += self.dt


def main():
    rclpy.init()
    node = TrajectoryNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
