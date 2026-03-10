from launch import LaunchDescription
from launch.substitutions import Command
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    robot_description = ParameterValue(
        Command([
            'ros2 param get /fr3_1/robot_state_publisher robot_description --hide-type'
        ]),
        value_type=str,
    )

    return LaunchDescription([
        Node(
            package='fr3_circular_motion',
            executable='fr3_circular_motion_node',
            parameters=[{'robot_description': robot_description}],
            output='screen',
        )
    ])
