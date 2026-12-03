from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from ament_index_python.packages import get_package_share_directory
from sensor_msgs.msg import JointState
from geometry_msgs.msg import TransformStamped
from std_msgs.msg import Header
from tf2_ros import TransformBroadcaster
from atlas_utils import Arm, HandChain, jacobian
from utils.TransformHelpers import Transform_from_Rp, ep, eR


class TrajectoryNode(Node):
    def __init__(self):
        super().__init__('atlas_bars')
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
        self.bar_positions = np.array(self.get_parameter('bar_positions').value).reshape(2, 3)

        # Raised arms with bent elbows.
        self.arms = [Arm(self,urdf,side) for side in ('l','r')]
        
        self.torso = np.eye(4)
        self.torso[:3,3] = [0., 0., 1.6]
        q_arms = [np.array([0., 1.0, 1.57, 1.1, 0., 0., 0.]),
                  np.array([0., -1.0, 1.57, -1.1, 0., 0., 0.])]
        self.q = [np.array([0.] + list(q_a)) for q_a in q_arms]
        self.back = np.zeros(3)  # Hold back yaw/pitch/roll fixed for this task.
        anchors = []
        for i, (arm, q_arm) in enumerate(zip(self.arms, q_arms)):
            T_PH, _, _, frames = arm.fkin(np.r_[self.back, q_arm])
            T_WP = self.torso @ np.linalg.inv(frames[2])
            anchor = T_WP @ T_PH
            anchor[:3, 3] = self.bar_positions[i]
            anchors.append(anchor)
        #   self.torso: (4,4) initial world torso pose.
        #   self.q: [left, right], each (8,) in the order
        #           [grip, shz, shx, ely, elx, wry, wrx, wry2].
        #   anchors: [left, right] world hand poses (4,4) at grip angle zero.

        self.start_torso = self.torso.copy()
        self.chains = [HandChain(arm,anchor) for arm,anchor in zip(self.arms,anchors)]

        self.pelvis_offset = frames[2, :3, 3].copy()  # Pelvis->torso from FK above.
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.broadcaster = TransformBroadcaster(self)

        T,p,n,_ = self.chains[0].fkin(self.q[0], self.back)
        jacobian(T[:3,3],p,n)
        self.ready = True

        self.create_timer(self.dt, self.update)

    def update(self):
        if self.ready:
            # Forward kinematics and torso Jacobian from each anchored hand.
            TL,pL,nL,_ = self.chains[0].fkin(self.q[0], self.back)
            TR,pR,nR,_ = self.chains[1].fkin(self.q[1], self.back)
            JL = jacobian(TL[:3,3],pL,nL)
            JR = jacobian(TR[:3,3],pR,nR)

            # Primary task: both chains describe the same physical torso.
            A = np.column_stack((JL,-JR))
            Ap = np.linalg.pinv(A, rcond=1e-8)
            error = np.r_[ep(TR[:3,3],TL[:3,3]), eR(TR[:3,:3],TL[:3,:3])]
            qdot = Ap @ (5*error)
            N = np.eye(16) - Ap @ A

            # Secondary task: move +/-12 cm along world y around the chosen start pose.
            w = 2*np.pi/6
            pd = self.start_torso[:3,3] + np.array([0., 0.12*np.sin(w*self.t), 0.])
            vd = np.array([0., 0.12*w*np.cos(w*self.t), 0.])
            reference = np.r_[vd + 5*ep(pd,TL[:3,3]), 5*eR(self.start_torso[:3,:3],TL[:3,:3])]
            B = np.column_stack((JL,np.zeros((6,8))))
            C = B @ N
            qdot += N @ C.T @ np.linalg.solve(C @ C.T + 0.01**2*np.eye(6), reference-B @ qdot)

            # Integrate both chains together. Render the torso from actual FK.
            q = [q+self.dt*dq for q,dq in zip(self.q,np.split(qdot,2))]
            if any(not np.isfinite(a).all() or np.any(a<c.lower) or np.any(a>c.upper)
                   for a,c in zip(q,self.chains)):
                raise ValueError('Joint angle outside its limits')
            self.q = q
            self.torso = self.chains[0].fkin(self.q[0], self.back)[0]
            self.t += self.dt

        # Publish the physical joints (the two virtual grip angles are not URDF joints).
        stamp = self.get_clock().now().to_msg()
        values = dict.fromkeys(self.names,0.)
        for arm,q in zip(self.arms,self.q):
            values.update(zip(arm.names,map(float,np.r_[self.back, q[1:]])))
        self.pubjoint.publish(JointState(header=Header(stamp=stamp), name=self.names,
                                        position=[values[name] for name in self.names]))
        transform = TransformStamped(header=Header(stamp=stamp,frame_id='world'), child_frame_id='pelvis')
        p = self.torso[:3,3] - self.torso[:3,:3] @ self.pelvis_offset
        transform.transform = Transform_from_Rp(self.torso[:3,:3],p)
        self.broadcaster.sendTransform(transform)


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
