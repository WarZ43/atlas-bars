from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from ament_index_python.packages import get_package_share_directory
from sensor_msgs.msg import JointState
from geometry_msgs.msg import TransformStamped
from std_msgs.msg import Header
from tf2_ros import TransformBroadcaster
from atlas_utils import Arm, jacobian_without_back
from utils.TransformHelpers import Transform_from_Rp, Rotx


class TrajectoryNode(Node):
    def __init__(self):
        super().__init__('atlas_swing')
        self.t, self.dt = 0., 0.01
        urdf = Path(get_package_share_directory('atlas_description'))/'urdf/atlas_v5.urdf'
        self.names = [
            'back_bkz', 'back_bky', 'back_bkx',
            'l_arm_shz', 'l_arm_shx', 'l_arm_ely', 'l_arm_elx',
            'l_arm_wry', 'l_arm_wrx', 'l_arm_wry2',
            'r_arm_shz', 'r_arm_shx', 'r_arm_ely', 'r_arm_elx',
            'r_arm_wry', 'r_arm_wrx', 'r_arm_wry2',
            'l_leg_hpz', 'l_leg_hpx', 'l_leg_hpy', 'l_leg_kny', 'l_leg_aky', 'l_leg_akx',
            'r_leg_hpz', 'r_leg_hpx', 'r_leg_hpy', 'r_leg_kny', 'r_leg_aky', 'r_leg_akx',
            'neck_ry',
        ]

        # use the same bar centers as the launch file
        self.declare_parameter('bar_positions', rclpy.Parameter.Type.DOUBLE_ARRAY)
        self.bar_positions = np.array(self.get_parameter('bar_positions').value).reshape(3, 3)

        # choose the starting pose and next bar
        self.arms = [Arm(self, urdf, side) for side in ('l', 'r')]
        self.q0 = np.array([0., 0., 0.,
                           0., np.pi/2, 0., 0., 0., 0., 0.,
                           0., -1.0, 1.3, -1.0, 0., 0., 0.])
        self.q = self.q0.copy()
        # back_bkz, back_bky, back_bkx, l_arm_shz, l_arm_shx, l_arm_ely, l_arm_elx, l_arm_wry, l_arm_wrx, l_arm_wry2, r_arm_shz, r_arm_shx, r_arm_ely, r_arm_elx, r_arm_wry, r_arm_wrx, r_arm_wry2
        T_PH, _, _, frames = self.arms[0].fkin(self.q[:10]) # pelvis->left hand transform
        self.anchor = np.linalg.inv(frames[2]) @ T_PH # initial left-hand orientation relative to torso
        self.anchor[:3, 3] = self.bar_positions[0] # use first bar's pose
        self.anchor0 = self.anchor.copy()
        self.anchor_hand = 0  # 0 is left, 1 is right
        self.target_bar = 1
        self.target = self.bar_positions[self.target_bar]
        self.swing_start = 0.
        self.beta, self.phi = 1, 1  # torso-up / height weights
        self.L = 1.6  # desired hanging length below the bar (meters)
        self.gamma = 0.5  # Error-correction gain.
        self.omega = -0.2       # bar angular speed (rad/s).
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.broadcaster = TransformBroadcaster(self)

        self.create_timer(self.dt, self.update)

    def update(self):
        # reset after reaching the third bar
        if self.target_bar == len(self.bar_positions):
            self.q = self.q0.copy()
            self.anchor = self.anchor0.copy()
            self.anchor_hand = 0
            self.target_bar = 1
            self.target = self.bar_positions[1]
            self.t = 0.
            self.swing_start = 0.

        # get two pelvis -> hand chains
        tips, frames, axes = [], [], []
        for i in range(2):
            T, _, n, F = self.arms[i].fkin(np.r_[self.q[:3], self.q[3+7*i:10+7*i]])
            tips.append(T)
            frames.append(F)
            axes.append(n)
        # rotate the anchored hand around the bar
        T_WH = self.anchor.copy()
        if self.target_bar < len(self.bar_positions):
            theta = self.omega*(self.t-self.swing_start)
            T_WH[:3, :3] = Rotx(theta) @ T_WH[:3, :3]

        # compute pelvis and free hand transforms
        T_WP = T_WH @ np.linalg.inv(tips[self.anchor_hand])
        T_WF = T_WP @ tips[1-self.anchor_hand]

        # grab the next bar when the free hand is within 5 cm
        if self.target_bar < len(self.bar_positions):
            if np.linalg.norm(T_WF[:3, 3]-self.target) < 0.05:
                # switch the anchor hand and update the target bar
                self.anchor = T_WF.copy()
                self.anchor_hand = 1-self.anchor_hand
                self.swing_start = self.t
                self.target_bar += 1

                # switch the anchor and free hand transforms
                T_WH, T_WF = T_WF, T_WH
                if self.target_bar < len(self.bar_positions):
                    self.target = self.bar_positions[self.target_bar]


        # default for when resetting
        qdot = np.zeros(14)
        if self.target_bar < len(self.bar_positions):
            T_WT = T_WP @ frames[self.anchor_hand][2]
            side = 'l' if self.anchor_hand == 0 else 'r'

            # get free hand and torso jacobians
            Jr, Jt = jacobian_without_back(T_WP, tips, frames, axes, side)
            p = T_WF[:3, 3]
            up = T_WT[:3, 2]
            w = np.array([self.omega, 0., 0.])

            # hand stub direction toward the arm: left -y, right +y
            stub_axis = np.array([0., -1., 0.]) if self.anchor_hand == 0 else np.array([0., 1., 0.])
            direction = T_WH[:3, :3] @ stub_axis
            # measure the stub's world angle from straight down
            angle = np.arctan2(direction[1], -direction[2])
            r = T_WT[:3, 3] - T_WH[:3, 3]

            # keep the height reference within 60 degrees of straight down
            angle_rate = self.omega if abs(angle) < np.pi/3 else 0.
            angle = np.clip(angle, -np.pi/3, np.pi/3)
            bar_height = self.bar_positions[self.target_bar-1, 2]
            zd = bar_height - self.L*np.cos(angle)
            zd_dot = self.L*angle_rate*np.sin(angle)

            # compute errors
            vr = self.gamma*(self.target-p) - np.cross(w, p-T_WH[:3, 3])
            vu = self.gamma*(np.array([0., 0., 1.])-up) - np.cross(w, up)
            vz = zd_dot + self.gamma*(zd-T_WT[2, 3]) - np.cross(w, r)[2]
            # compute jacobian for change in up vector
            Ju = np.cross(Jt[3:, :].T, up).T
            # reach first, with damping near singular poses
            damping = 0.1
            # damped velocity for reaching task
            J = Jr[:3, :]
            qdot = J.T @ np.linalg.solve(J @ J.T + damping**2*np.eye(3), vr)
            # null space of reaching task
            N = np.eye(14) - np.linalg.pinv(J, rcond=1e-8) @ J

            # Upright torso and height control tasks
            # stack the weighted jacobians and weighted velocities of two tasks
            A = np.vstack((np.sqrt(self.beta)*Ju, np.sqrt(self.phi)*Jt[2, :]))
            b = np.r_[np.sqrt(self.beta)*vu, np.sqrt(self.phi)*vz]
            # remove the non null space components
            B = A @ N
            qdot += N @ B.T @ np.linalg.solve(
                B @ B.T + damping**2*np.eye(4), b - A @ qdot)

        stamp = self.get_clock().now().to_msg()
        values = dict.fromkeys(self.names, 0.)
        for i in range(2):
            values.update(zip(self.arms[i].names, map(float, np.r_[self.q[:3], self.q[3+7*i:10+7*i]])))
        self.pubjoint.publish(JointState(header=Header(stamp=stamp), name=self.names,
                                        position=[values[name] for name in self.names]))
        transform = TransformStamped(header=Header(stamp=stamp, frame_id='world'), child_frame_id='pelvis')
        transform.transform = Transform_from_Rp(T_WP[:3, :3], T_WP[:3, 3])
        self.broadcaster.sendTransform(transform)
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
