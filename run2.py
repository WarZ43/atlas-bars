from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from ament_index_python.packages import get_package_share_directory
from sensor_msgs.msg import JointState
from geometry_msgs.msg import TransformStamped
from std_msgs.msg import Header
from tf2_ros import TransformBroadcaster
from atlas_utils import Arm, full_jacobian
from utils.TransformHelpers import Transform_from_Rp, Rotx


def make_bars(scenario):
    # Edit the layout here. Distances are in meters and right means world +x.
    num_bars = 10
    amount = 0.2
    first = [0.412583458, 0.592062025, 2.202803751]
    step = [0., -1.43412405, 0.]
    if scenario == 'far':
        step[1] -= amount
    elif scenario == 'close':
        step[1] += amount
    elif scenario == 'right':
        step[0] = amount
    elif scenario == 'up':
        step[2] = amount
    elif scenario == 'down':
        step[2] = -amount
    elif scenario != 'normal':
        raise ValueError('Unknown bar scenario: ' + scenario)
    bars = []
    for i in range(num_bars):
        x = first[0] + i*step[0]
        y = first[1] + i*step[1]
        z = first[2] + i*step[2]
        bars.append([x, y, z])
    return bars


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

        # the launch file uses make_bars too, so the targets match the visible bars
        scenario = self.declare_parameter('scenario', 'normal').value
        self.bar_positions = np.array(make_bars(scenario))

        self.grip_offset = 0.1  # meters along each bar: left +x, right -x
        self.hand_offsets = np.array([[self.grip_offset, 0., 0.],
                                      [-self.grip_offset, 0., 0.]])

        # choose the starting pose and next bar
        self.arms = [Arm(self, urdf, side) for side in ('l', 'r')]
        self.q0 = np.array([0., 0., 0.,
                           0., np.pi/2, 0., 0., 0., 0., 0.,
                           0., -1.0, 1.3, -1.0, 0., 0., 0.])
        self.q = self.q0.copy()
        # back_bkz, back_bky, back_bkx, l_arm_shz, l_arm_shx, l_arm_ely, l_arm_elx, l_arm_wry, l_arm_wrx, l_arm_wry2, r_arm_shz, r_arm_shx, r_arm_ely, r_arm_elx, r_arm_wry, r_arm_wrx, r_arm_wry2
        T_PH, _, _, frames = self.arms[0].fkin(self.q[:10]) # pelvis->left hand transform
        self.anchor = np.linalg.inv(frames[2]) @ T_PH # initial left-hand orientation relative to torso
        self.anchor[:3, 3] = self.bar_positions[0] + self.hand_offsets[0] # left grip
        self.anchor0 = self.anchor.copy()
        self.anchor_hand = 0  # 0 is left, 1 is right
        self.target_bar = 1
        self.target = self.bar_positions[self.target_bar] + self.hand_offsets[1-self.anchor_hand]
        self.swing_start = 0.
        self.beta, self.phi = 1.5, 1  # pelvis-up / height weights
        self.L = 1.6  # desired pelvis hanging length below the bar (meters)
        self.gamma_reach = 20.0  # reaching correction
        self.gamma_pelvis = 3.0  # upright and height correction
        self.swing_period = 8.0  # seconds for a full back-and-forth swing
        self.min_elbow_torso_ydist = 0.1
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.broadcaster = TransformBroadcaster(self)

        self.create_timer(self.dt, self.update)

    def update(self):
        # reset after reaching the last bar
        if self.target_bar == len(self.bar_positions):
            self.q = self.q0.copy()
            self.anchor = self.anchor0.copy()
            self.anchor_hand = 0
            self.target_bar = 1
            self.target = self.bar_positions[1] + self.hand_offsets[1]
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
        # world angle about x: zero points down, negative points toward the next bar
        stub_axis = np.array([0., -1., 0.]) if self.anchor_hand == 0 else np.array([0., 1., 0.])
        direction = self.anchor[:3, :3] @ stub_axis
        theta_start = np.arctan2(direction[1], -direction[2])
        frequency = 2*np.pi/self.swing_period
        phase = frequency*(self.t-self.swing_start)
        # swing from the starting angle to -75 degrees, then back
        theta_end = np.radians(-75.)
        theta = theta_start + (theta_end-theta_start)*(1-np.cos(phase))/2
        omega = (theta_end-theta_start)*frequency*np.sin(phase)/2
        T_WH[:3, :3] = Rotx(theta-theta_start) @ T_WH[:3, :3]

        # compute pelvis and free hand transforms
        T_WP = T_WH @ np.linalg.inv(tips[self.anchor_hand])
        T_WF = T_WP @ tips[1-self.anchor_hand]

        # grab the next bar when the free hand is within 1 cm
        if np.linalg.norm(T_WF[:3, 3]-self.target) < 0.01:
            # switch the anchor hand and update the target bar
            self.anchor = T_WF.copy()
            self.anchor_hand = 1-self.anchor_hand
            self.swing_start = self.t
            omega = 0.  # new swing starts at rest
            self.target_bar += 1

            # switch the anchor and free hand transforms
            T_WH, T_WF = T_WF, T_WH
            if self.target_bar < len(self.bar_positions):
                self.target = self.bar_positions[self.target_bar] + self.hand_offsets[1-self.anchor_hand]


        # no joint motion after the final grab; reset next update
        qdot = np.zeros(17)
        if self.target_bar < len(self.bar_positions):
            side = 'l' if self.anchor_hand == 0 else 'r'

            # get free hand, torso, and pelvis jacobians
            Jr, Jt, Jp = full_jacobian(T_WP, tips, frames, axes, side)
            p = T_WF[:3, 3]
            up = T_WP[:3, 2]
            torso_up = (T_WP @ frames[0][2])[:3, 2]
            w = np.array([omega, 0., 0.])

            # measure again because the anchor hand may have just changed
            # hand stub direction toward the arm: left -y, right +y
            stub_axis = np.array([0., -1., 0.]) if self.anchor_hand == 0 else np.array([0., 1., 0.])
            direction = T_WH[:3, :3] @ stub_axis
            # measure the stub's world angle from straight down
            angle = np.arctan2(direction[1], -direction[2])
            r = T_WP[:3, 3] - T_WH[:3, 3]

            # keep the height reference within 60 degrees of straight down
            angle_rate = omega if abs(angle) < np.pi/3 else 0.
            angle = np.clip(angle, -np.pi/3, np.pi/3)
            # reference the supporting bar, including after a higher/lower handoff
            bar_height = self.bar_positions[self.target_bar-1, 2]
            zd = bar_height - self.L*np.cos(angle)
            zd_dot = self.L*angle_rate*np.sin(angle)

            # aim 5 cm toward the grip point, or at it when closer
            reach = self.target - p
            reach *= 0.05 / max(0.05, np.linalg.norm(reach))
            # subtract the motion already supplied by the prescribed swing
            vr = self.gamma_reach*reach - np.cross(w, p-T_WH[:3, 3])
            vu = self.gamma_pelvis*(np.array([0., 0., 1.])-up) - np.cross(w, up)
            vz = zd_dot + self.gamma_pelvis*(zd-T_WP[2, 3]) - np.cross(w, r)[2]
            vt = self.gamma_pelvis*(np.array([0., 0., 1.])-torso_up) - np.cross(w, torso_up)
            # jacobians for the two up vectors
            Ju = np.cross(Jp[3:, :].T, up).T
            Jtu = np.cross(Jt[3:, :].T, torso_up).T
            # reach first, with damping near singular poses
            damping = 0.1
            J = Jr[:3, :]
            # torso upright has weight 0.05
            A = np.vstack((np.sqrt(self.beta)*Ju, np.sqrt(0.05)*Jtu,
                           np.sqrt(self.phi)*Jp[2, :]))
            b = np.r_[np.sqrt(self.beta)*vu, np.sqrt(0.05)*vt,
                      np.sqrt(self.phi)*vz]

            # reach first; N leaves only joint motion that does not move the free hand
            qdot = J.T @ np.linalg.solve(J @ J.T + damping**2*np.eye(3), vr)
            N = np.eye(17) - np.linalg.pinv(J, rcond=1e-8) @ J
            B = A @ N
            # subtract what the reaching command already does for the secondary tasks
            qdot += N @ B.T @ np.linalg.solve(
                B @ B.T + damping**2*np.eye(7), b - A @ qdot)
            
            # keep only the three back joints inside their limits
            '''
            lower = (self.arms[0].lower[:3]-self.q[:3])/self.dt
            upper = (self.arms[0].upper[:3]-self.q[:3])/self.dt
            qdot[:3] = np.clip(qdot[:3], lower, upper)
            '''
            
            #'''
            # slight improvement
            # back, left arm, right arm
            lowers = np.r_[self.arms[0].lower, self.arms[1].lower[3:]]
            uppers = np.r_[self.arms[0].upper, self.arms[1].upper[3:]]
            mids, ranges = (uppers + lowers) / 2, uppers - lowers
            qdot_post = -0.6 * (self.q-mids) / ranges    # small gain
            qdot += N @ qdot_post
            #'''
            
            '''
            # slight improvement in some cases
            # elbow/wrist lateral clearance, one constraint per point
            k_c = 8
            margin = 0.1
            for a in range(2):
                sgn = 1. if a == 0 else -1.            # left arm is +y in the torso frame
                T_T = frames[a][2]                     # torso frame in the pelvis frame
                k, y_min = 5, self.min_elbow_torso_ydist
                pt = frames[a][k][:3, 3]
                g = sgn * T_T[:3, 1] @ (pt - T_T[:3, 3])
                grad = np.zeros(17)
                for i in range(3, k):
                    d = np.cross(axes[a][i], pt - frames[a][i][:3, 3])
                    grad[7*a + i] = sgn * T_T[:3, 1] @ d
                rate = grad @ qdot
                rhs = -k_c * (g - y_min)           # required minimum rate of change of g
                #if g - y_min < margin and rate < rhs and grad @ grad > 1e-9:
                #    qdot += grad * (rhs - rate) / (grad @ grad)   # smallest change that satisfies it
                T_T = frames[a][2]
                p_T = T_T[:3, :3].T @ (frames[a][k][:3, 3] - T_T[:3, 3])
                self.get_logger().info(f'g arm{a} pt{k}: {g:.3f}', throttle_duration_sec=0.5)
                self.get_logger().info(f'arm{a} pt{k} torso-frame xyz: {p_T}', throttle_duration_sec=0.5)
            '''
            

        stamp = self.get_clock().now().to_msg()
        # q already has back, left arm, right arm in the same order as names
        positions = np.r_[self.q, np.zeros(13)].tolist()  # legs and neck stay at zero
        self.pubjoint.publish(JointState(header=Header(stamp=stamp), name=self.names,
                                        position=positions))
        transform = TransformStamped(header=Header(stamp=stamp, frame_id='world'), child_frame_id='pelvis')
        transform.transform = Transform_from_Rp(T_WP[:3, :3], T_WP[:3, 3])
        self.broadcaster.sendTransform(transform)
        self.q += self.dt*qdot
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
