from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node


def generate_launch_description():
    project = Path(__file__).parent
    atlas = Path(get_package_share_directory('atlas_description'))
    return LaunchDescription([
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': (atlas/'urdf/atlas_v5.urdf').read_text()}]),
        ExecuteProcess(cmd=['/usr/bin/python3', str(project/'run.py')], output='screen'),
        Node(package='rviz2', executable='rviz2',
             arguments=['-d', str(project/'bars.rviz')]),
    ])
