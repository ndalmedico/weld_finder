cmake_minimum_required(VERSION 2.8.3)
project(weld_finder)

set(CMAKE_CXX_FLAGS "-std=c++11 ${CMAKE_CXX_FLAGS}")
SET( CMAKE_BUILD_TYPE Release )
#set(PCL_DIR "/home/nicolas/pcl-pcl-1.13.0/build/PCLConfig.cmake")

find_package(PCL 1.3 REQUIRED)
find_package(catkin REQUIRED COMPONENTS cmake_modules )
find_package(Eigen REQUIRED)
find_package(OpenCV REQUIRED)
find_package(catkin REQUIRED COMPONENTS
  geometry_msgs
  visualization_msgs
  grid_map_core
  grid_map_ros
  grid_map_msgs
  grid_map_rviz_plugin
  grid_map_visualization
  grid_map_filters
  filters
  #darknet_ros_msgs
  message_generation
  pcl_ros
  roscpp
  roslib
  laser_filters
  eigen_stl_containers
  eigen_conversions
  rospy
  sensor_msgs
  std_msgs
  visualization_msgs
  roslaunch
  tf
  laser_geometry
)

# roslaunch_add_file_check(launch)
generate_messages(
  DEPENDENCIES std_msgs
)


catkin_package(
  CATKIN_DEPENDS #darknet_ros_msgs
  DEPENDS opencv
)

include_directories(include ${catkin_INCLUDE_DIRS} ${Boost_INCLUDE_DIRS} ${Eigen_INCLUDE_DIRS} ${PCL_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS})

link_directories(${PCL_LIBRARY_DIRS})
add_definitions(${PCL_DEFINITIONS})

add_executable(weld_finder src/weld_finder.cpp)
add_executable(setup_tf src/setup_tf.cpp)

target_link_libraries(
  weld_finder
  fuzzylite
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
  ${OpenCV_LIBS}
)
target_link_libraries(
  setup_tf
  ${catkin_LIBRARIES}
)

# #install the yaml files.
# install(DIRECTORY config
#   DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
#   FILES_MATCHING PATTERN "*.yaml"
# )
