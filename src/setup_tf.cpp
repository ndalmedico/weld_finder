#include <stdio.h>
#include <stdlib.h>
#include <boost/foreach.hpp>
#include <cmath>
#include <vector>
#include <sensor_msgs/PointCloud2.h>
#include <ros/ros.h>
#include <image_transport/image_transport.h>
#include <tf/tf.h>
#include <tf/transform_listener.h>
#include <tf/transform_datatypes.h>
#include <tf/transform_broadcaster.h>
#include <Eigen/Dense>
#include <tf2_ros/transform_listener.h>
#include <tf2_sensor_msgs/tf2_sensor_msgs.h>
#include <transform_point_cloud/LookupTransformConfig.h>

using namespace std;

class cloud_conv
{

  protected:
    ros::NodeHandle& nh; 
    ros::Subscriber pc_sub_;
    ros::Publisher pc_pub_;

    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;


  public:

    cloud_conv(ros::NodeHandle& nodeHandle) : nh(nodeHandle), tf_listener_(tf_buffer_)
    {
      pc_sub_ = nh.subscribe("/camera/depth/color/points", 1, &cloud_conv::pcCb, this);
      pc_pub_ = nh.advertise<sensor_msgs::PointCloud2>("/point_cloud_transformed",10,false);
    }

    ~cloud_conv(){}

    void pcCb (const sensor_msgs::PointCloud2ConstPtr& msg)
    {
      geometry_msgs::TransformStamped transform;
      sensor_msgs::PointCloud2 cloud_out;

      // pega a transform entre o frame da mensagem e weld_map e aplica com a nova referencia
      try{
        transform = tf_buffer_.lookupTransform("weld_map", msg->header.frame_id, msg->header.stamp, ros::Duration(1.0));
        tf2::doTransform(*msg, cloud_out, transform);
        pc_pub_.publish(cloud_out);
      }catch (tf2::TransformException& ex){
        ROS_WARN("%s", ex.what());
        return;
      }  
    }

};

int main(int argc, char** argv)
{
  ros::init(argc, argv, "setup_tf");
  ros::NodeHandle nodeHandle("~");
  ros::Rate loop_rate(10);
  cloud_conv cc(nodeHandle);
  ROS_INFO("Cloud conversion started.");
  while(ros::ok())
  {
    static tf::TransformBroadcaster br1, br2, br3, br4;
    tf::Transform tf1, tf2, tf3, tf4;
    tf::Quaternion q1, q2, q3, q4;

    // tf1.setOrigin( tf::Vector3(0.1065, 0, 0.073) );
    tf1.setOrigin( tf::Vector3(0.1065, 0.02, 0.096) );
    q1.setRPY(M_PI_2*1.2/90, M_PI_2*55.2/90, 0);
    // q1.setRPY(0, M_PI_2*54/90, 0);
    tf1.setRotation(q1);
    br1.sendTransform(tf::StampedTransform(tf1, ros::Time::now(), "base_link", "camera_link"));

    tf2.setOrigin( tf::Vector3(0.2865, 0, 0.145) );
    q2.setRPY(M_PI, 0, -M_PI_2);
    tf2.setRotation(q2);
    br2.sendTransform(tf::StampedTransform(tf2, ros::Time::now(), "base_link", "lrs_link"));

    // Mapa com centro 0.06 metros distante (adiante) do centro equivalente de leitura do sensor de perfil
    tf3.setOrigin( tf::Vector3(0.3465, 0, -0.202) );
    q3.setRPY(0, 0, 0);
    tf3.setRotation(q3);
    br3.sendTransform(tf::StampedTransform(tf3, ros::Time::now(), "base_link", "weld_map"));

    tf4.setOrigin( tf::Vector3(0.0, 0, -0.202) );
    q4.setRPY(0, 0, 0);
    tf4.setRotation(q4);
    br4.sendTransform(tf::StampedTransform(tf4, ros::Time::now(), "base_link", "base_footprint"));

    ros::spinOnce();
    loop_rate.sleep();
  }
  return 0;
}
