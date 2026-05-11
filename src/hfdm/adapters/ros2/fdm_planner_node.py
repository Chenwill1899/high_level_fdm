"""ROS2 deployment placeholder.

Deployment node design:

Subscribers:
  /odom or /state_estimator/odometry
  /local_map or /traversability_map
  /cmd_vel_feedback or command history
  /goal

Publisher:
  /cmd_vel
  /fdm/debug/candidate_paths
  /fdm/debug/selected_path
  /fdm/debug/risk

The node should wrap:
  RealtimeHistoryBuffer -> LocalMapProvider -> MppiPlanner -> cmd_vel publisher

Keep this file as a template; actual message types are robot-stack specific.
"""


def main() -> None:
    raise RuntimeError(
        "ROS2 adapter is a template. Implement message bindings for your robot stack. "
        "Core FDM and MPPI code are in hfdm.models and hfdm.planning."
    )
