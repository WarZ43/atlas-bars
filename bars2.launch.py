"""Launch Atlas single-hand swing (based on HW6 P3)

   ros2 launch ./bars2.launch.py

This should start
  1) RVIZ, ready to view the robot
  2) The robot_state_publisher to broadcast the robot model
  3) The Atlas trajectory code to move the joints

"""

import os

from ament_index_python.packages import get_package_share_directory as pkgdir

from launch                            import LaunchDescription
from launch.actions                    import Shutdown, ExecuteProcess
from launch_ros.actions                import Node


#
# Generate the Launch Description
#
def generate_launch_description():

    ######################################################################
    # LOCATE FILES

    # Locate the RVIZ configuration file.
    project = os.path.dirname(os.path.abspath(__file__))
    rvizcfg = os.path.join(project, 'bars.rviz')

    # Locate the URDF file.
    urdf = os.path.join(pkgdir('atlas_description'), 'urdf', 'atlas_v5.urdf')

    # Load the robot's URDF file (XML).
    with open(urdf, 'r') as file:
        robot_description = file.read()


    # Bar centers. The third bar has the same spacing as the first two.
    bars = [[0.412583458, 0.592062025, 2.202803751],
            [0.412583458, -0.892062025, 2.202803751]]
    bars.append([2*bars[1][i] - bars[0][i] for i in range(3)])

    # Fixed URDF links, like the homework obstacles.
    bar_description = '<robot name="bars"><link name="world"/>'
    for i, (x, y, z) in enumerate(bars):
        bar_description += f'''
  <joint name="attach_bar{i}" type="fixed">
    <parent link="world"/><child link="bar{i}"/>
    <origin xyz="{x} {y} {z}" rpy="0 1.5707963267948966 0"/>
  </joint>
  <link name="bar{i}">
    <visual>
      <geometry><cylinder radius="0.0175" length="0.8"/></geometry>
      <material name="gold{i}"><color rgba="0.9 0.65 0.1 1"/></material>
    </visual>
  </link>'''
    bar_description += '</robot>'

    ######################################################################
    # PREPARE THE LAUNCH ELEMENTS

    # Configure a node for the robot_state_publisher.
    node_robot_state_publisher = Node(
        name       = 'robot_state_publisher', 
        package    = 'robot_state_publisher',
        executable = 'robot_state_publisher',
        output     = 'screen',
        parameters = [{'robot_description': robot_description}])

    node_bars = Node(
        name       = 'bar_state_publisher',
        package    = 'robot_state_publisher',
        executable = 'robot_state_publisher',
        parameters = [{'robot_description': bar_description}],
        remappings = [('robot_description', 'bars_description')])

    # Configure a node for RVIZ
    node_rviz = Node(
        name       = 'rviz', 
        package    = 'rviz2',
        executable = 'rviz2',
        output     = 'screen',
        arguments  = ['-d', rvizcfg],
        on_exit    = Shutdown())
    
    # Configure a node for the joint trajectory
    node_trajectory = ExecuteProcess(
        cmd        = ['/usr/bin/python3', os.path.join(project, 'run2.py'),
                      '--ros-args', '-p', 'bar_positions:=' + str([v for bar in bars for v in bar])],
        output     = 'screen')


    ######################################################################
    # RETURN THE ELEMENTS IN ONE LIST
    return LaunchDescription([
        # Start the robot_state_publisher, RVIZ, and the trajectory.
        node_robot_state_publisher,
        node_bars,
        node_rviz,
        node_trajectory,
    ])
