cmake_minimum_required(VERSION 2.8.3)
project(dummy_vlm)

## Find catkin macros and libraries
find_package(catkin REQUIRED COMPONENTS
  rospy
  geometry_msgs
  sensor_msgs
  std_msgs
)

catkin_python_setup()  # 添加setup.py

#############
## Install ##
#############

catkin_package(
  # CATKIN_DEPENDS 
  # rospy 
  # geometry_msgs 
  # sensor_msgs 
  # std_msgs
)
install(DIRECTORY launch/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/launch
)
install(DIRECTORY data/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/data
)


# 安装Python脚本到ROS包的bin目录
catkin_install_python(PROGRAMS
  scripts/llm_planner_node.py
  scripts/run_flask.py
  scripts/llm_query_publisher.py
  scripts/semantic_map_thread_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

