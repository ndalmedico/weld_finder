#include <stdio.h>
#include <stdlib.h>
#include <boost/foreach.hpp>
#include <cmath>
#include <vector>
#include <set>
#include <random>
#include <algorithm>
#include <numeric>
#include <limits>
#include <depth_image_proc/depth_conversions.h>
#include <nav_msgs/Odometry.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/JointState.h>
#include <visualization_msgs/Marker.h>
#include <geometry_msgs/Vector3.h>
#include <grid_map_ros/grid_map_ros.hpp>
#include <grid_map_msgs/GridMap.h>
#include <filters/filter_chain.h>
#include <ros/ros.h>
#include <pcl_ros/transforms.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/crop_box.h>
// #include <pcl/visualization/pcl_visualizer.h>
// #include <pcl/surface/on_nurbs/fitting_surface_tdm.h>
// #include <pcl/surface/on_nurbs/fitting_curve_2d_asdm.h>
// #include <pcl/surface/on_nurbs/triangulation.h>
#include <image_transport/image_transport.h>
#include <tf/tf.h>
#include <tf/transform_listener.h>
#include <tf/transform_datatypes.h>
#include <sensor_msgs/image_encodings.h>
#include <opencv2/core.hpp>
#include <opencv2/core/eigen.hpp>
#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/ximgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
//#include <darknet_ros_msgs/BoundingBoxes.h>
//#include <chrono>
#include <tf2_ros/transform_listener.h>
#include <tf2_sensor_msgs/tf2_sensor_msgs.h>
#include <transform_point_cloud/LookupTransformConfig.h>
#include <fl/Headers.h>

// #include "./fitter.cpp"

static const std::string OPENCV_WINDOW_1 = "Depth MONO8";
static const std::string OPENCV_WINDOW_2 = "Depth 16UC1";
static const std::string OPENCV_WINDOW_3 = "Depth 32FC1";
static const std::string OPENCV_WINDOW_4 = "Depth Normalized";
static const std::string OPENCV_WINDOW_5 = "Depth Mat";
static const std::string OPENCV_WINDOW_6 = "Depth Converted";
static const std::string OPENCV_WINDOW_7 = "Depth Otsu";
static const std::string OPENCV_WINDOW_8 = "Depth Adaptive Gaussian Threshold";
static const std::string OPENCV_WINDOW_9 = "Median of Last Acquisitions";


using namespace grid_map;
using namespace std;
// using namespace std::chrono;
using namespace Eigen;
using namespace fl;

//-----------------------------------------------------------------------------------------------------
///////////////////////////////// CLASSE AUXILIAR PRA GUARDAR ULTIMAS IMAGENS E FAZER MEDIA ///////////
//-----------------------------------------------------------------------------------------------------
class imgset : public std::vector<cv::Mat>
{
  int _maxSize;
  public:
    void setMaxSize(int maxSize) {_maxSize = maxSize;}
    void push_back(const cv::Mat& element)
    {
      std::vector<cv::Mat>::push_back(element);
      if (std::vector<cv::Mat>::size() > _maxSize)
      {
          std::vector<cv::Mat>::erase(std::vector<cv::Mat>::begin());
      }
    }
    cv::Mat median()
    {
      if(std::vector<cv::Mat>::size()>1){
        // cv::Mat aux;
        cv::Mat aux(std::vector<cv::Mat>::at(0).rows,std::vector<cv::Mat>::at(0).cols,std::vector<cv::Mat>::at(0).type());
        for(int i = 0; i < std::vector<cv::Mat>::size(); i++)
        {
          // cv::add(aux,std::vector<cv::Mat>::at(i),aux);
          aux = aux + std::vector<cv::Mat>::at(i);
        }
        aux = aux/std::vector<cv::Mat>::size();
        return aux;
      }
    }

    string type2str(int type) 
    {
      string r;

      uchar depth = type & CV_MAT_DEPTH_MASK;
      uchar chans = 1 + (type >> CV_CN_SHIFT);

      switch ( depth ) {
        case CV_8U:  r = "8U"; break;
        case CV_8S:  r = "8S"; break;
        case CV_16U: r = "16U"; break;
        case CV_16S: r = "16S"; break;
        case CV_32S: r = "32S"; break;
        case CV_32F: r = "32F"; break;
        case CV_64F: r = "64F"; break;
        default:     r = "User"; break;
      }

      r += "C";
      r += (chans+'0');

      return r;
    }

}; 

///////////////////////////////////////////////////////////////////////////////////////////////////
//-----------------------------------------------------------------
///////////////////////////////// CLASSE PRINCIPAL ///////////
//-----------------------------------------------------------------
///////////////////////////////////////////////////////////////////////////////////////////////////
class weld_depth{

  ros::NodeHandle& nh_;
  image_transport::ImageTransport it_;
  image_transport::Subscriber image_sub_;
  ros::Subscriber pc_sub_;
  ros::Subscriber lrs_sub_;
  ros::Subscriber odom_sub_;
  ros::Publisher pc_pub_;
  ros::Publisher pc_f_pub_;
  ros::Publisher wmap_publisher;
  ros::Publisher filter_publisher;
  ros::Publisher pc_marker_pub;
  ros::Publisher teste_marker_pub;
  ros::Publisher ransac_marker_pub;
  ros::Publisher fuzzy_marker_pub;
  ros::Publisher lrs_marker_pub;
  ros::Publisher marker_fzrg_pub;
  ros::Publisher marker_fzrs_pub;
  ros::Publisher weld_data_pub;
  image_transport::Publisher dnorm_pub_;
  image_transport::Publisher dgauss_pub_;
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  filters::FilterChain<grid_map::GridMap> filterChain_;

  // 2D Point structure
  // INCLUIR OPERADOR = PARA RECEBER X E Y DE UM ARRAY2I
  class Point2D {
    public:
      float x;
      float y;
  };

  class Line {
    public:
      float slope;
      float intercept;
  };


  // SUAVIZADOR DE SEGUNDA ORDEM PARA A LINHA RESULTANTE FUZZY. AJUDA A EVITAR SALTOS QUANDO O SCORE ENTRE RANSAC E REGRESSAO TROCA. SENSIVEL AO ALPHA: 0.8 PARECE SER IDEAL.
  struct LineSmoother {
      std::array<Line, 3> lines;        // [beforePrev, previous, current]
      std::array<ros::Time, 3> times;   // matching times
      bool initialized = false;

      // Call this once per iteration with new fuzzy input
      void update(const Line& newLine, const ros::Time& newTime) {
          // First-time init: fill everything
          if (!initialized) {
              lines.fill(newLine);
              times.fill(newTime);
              initialized = true;
              return;
          }

          // Shift values: 0 <- 1 <- 2 <- new
          lines[0] = lines[1];
          times[0] = times[1];

          lines[1] = lines[2];
          times[1] = times[2];

          lines[2] = newLine;
          times[2] = newTime;
      }

      // Original smoothing using derivative-based prediction + exponential blend
      Line getSmoothedLine(double alpha = 0.75) const {
          if (!initialized) return lines[2];

          double dtCurrent = (times[2] - times[1]).toSec();
          double dtPrevious = (times[1] - times[0]).toSec();

          if (dtPrevious <= 0.0 || dtCurrent <= 0.0)
              return lines[2];  // fallback to current line

          double dslope = (lines[1].slope - lines[0].slope) / dtPrevious;
          double dintercept = (lines[1].intercept - lines[0].intercept) / dtPrevious;

          double predictedSlope = lines[1].slope + dslope * dtCurrent;
          double predictedIntercept = lines[1].intercept + dintercept * dtCurrent;

          Line smoothed;
          smoothed.slope = (1 - alpha) * predictedSlope + alpha * lines[2].slope;
          smoothed.intercept = (1 - alpha) * predictedIntercept + alpha * lines[2].intercept;

          return smoothed;
      }

      // Optional: smoothed + rate-clamped to avoid whiplash
      Line getSmoothedLineClamped(
          double alpha,
          double maxSlopeRate,
          double maxInterceptRate
      ) const {
          if (!initialized) return lines[2];

          Line baseSmooth = getSmoothedLine(alpha);
          double dt = (times[2] - times[1]).toSec();

          if (dt <= 0.0) return baseSmooth;

          Line limited = lines[1];  // start from previous smoothed

          double dslope = baseSmooth.slope - lines[1].slope;
          double dintercept = baseSmooth.intercept - lines[1].intercept;

          double maxSlopeDelta = maxSlopeRate * dt;
          double maxInterceptDelta = maxInterceptRate * dt;

          if (std::abs(dslope) > maxSlopeDelta)
              limited.slope += maxSlopeDelta * (dslope > 0 ? 1 : -1);
          else
              limited.slope = baseSmooth.slope;

          if (std::abs(dintercept) > maxInterceptDelta)
              limited.intercept += maxInterceptDelta * (dintercept > 0 ? 1 : -1);
          else
              limited.intercept = baseSmooth.intercept;

          return limited;
      }

      // Simple linear exponential smoothing (EMA)
      Line getLinearSmoothedLine(double smoothingTime) const {
          if (!initialized) return lines[2];

          double dt = (times[2] - times[1]).toSec();
          if (dt <= 0.0) return lines[2];

          double alpha = dt / (smoothingTime + dt);

          Line smoothed;
          smoothed.slope = (1 - alpha) * lines[1].slope + alpha * lines[2].slope;
          smoothed.intercept = (1 - alpha) * lines[1].intercept + alpha * lines[2].intercept;

          return smoothed;
      }
  };

  imgset imgs;

  ros::Time time1, time2, time3;

  grid_map::GridMap wmap;
  float p_map_resolution; //metros
  float p_width;
  float p_length;
  bool p_verb;
  bool p_filter;
  bool p_cv_window;
  bool p_mean_filter;
  bool p_smooth_fuzzy;
  int p_nan_neighbor;
  int p_buffer;
  int p_stdev_i;
  bool p_surface_fitting;
  std::string p_method;
  int p_ransac_iterations;
  float p_inlier_dist_thrs;
  int p_ransac_min_inliers;
  float p_weld_width_expected;

  std::vector<double> p_weld_data;
  Point2D p_point1, p_point2;
  float p_weld_width;
  int p_n1, p_n2;

  int counter;

  float final_ang;
  float final_y;
  float final_x;
  float final_w;

  // WELD DATA
  ArrayXd lrs_y;
  ArrayXd lrs_ang;
  ArrayXd lrs_w;
  ArrayXd pc_y;
  ArrayXd pc_ang;
  ArrayXd pc_w;
  ArrayXd pc_y_r;
  ArrayXd pc_ang_r;

  // DESVIOS PADROES
  ArrayXd sd_lrs_y;
  ArrayXd sd_lrs_ang;
  ArrayXd sd_lrs_w;
  ArrayXd sd_pc_y;
  ArrayXd sd_pc_ang;
  ArrayXd sd_pc_w;
  ArrayXd sd_pc_y_r;
  ArrayXd sd_pc_ang_r;

  // ODOM
  ArrayXd robot_pos_x, robot_pos_y, robot_pos_z;
  ArrayXd robot_roll, robot_pitch, robot_yaw;
  ArrayXd robot_lin_x, robot_lin_y, robot_lin_z;
  ArrayXd robot_ang_x, robot_ang_y, robot_ang_z;

  std::vector<Point2D> prevInliers_r, prevInliers_pc;
  std::vector<Point2D> curInliers_r, curInliers_pc;

  Line line_f_pc;

  float meanZ;

  std::string filterChainParametersName_;

  fl::Engine* engine;
  InputVariable* center_pc;
  InputVariable* center_lrs;
  InputVariable* ang_pc;
  InputVariable* ang_diff;
  InputVariable* width_pc;
  InputVariable* width_lrs;
  OutputVariable* weight_pc_center;
  OutputVariable* weight_pc_ang;
  OutputVariable* weight_pc_width;

  // Loop detection state
  ros::Time last_msg_stamp;
  bool first_message;
  
  // transform listener
  tf::TransformListener listener;

  LineSmoother smoother;

  public:

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// CONTRUTORA E DESTRUTORA ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    weld_depth(ros::NodeHandle& nodeHandle) : nh_(nodeHandle), it_(nh_), wmap(grid_map::GridMap({"elevation"})), tf_listener_(tf_buffer_), filterChain_("grid_map::GridMap"){

      image_sub_ = it_.subscribe("/camera/depth/image_rect_raw", 1, &weld_depth::imageCb, this);
      // pc_sub_ = nh_.subscribe("/camera/depth/color/points", 1, &weld_depth::pcCb, this);
      pc_sub_ = nh_.subscribe("/point_cloud_transformed", 1, &weld_depth::pcCb, this);
      lrs_sub_ = nh_.subscribe("/lrs36/weld", 1, &weld_depth::lrsCb, this);
      odom_sub_ = nh_.subscribe("/odom", 1, &weld_depth::odomCb, this);
      // pc_pub_ = nh_.advertise<sensor_msgs::PointCloud2>("/point_cloud_transformed", 1);
      pc_f_pub_ = nh_.advertise<sensor_msgs::PointCloud2>("/point_cloud_calc", 1);
      wmap_publisher = nh_.advertise<grid_map_msgs::GridMap>("/weld_map", 1, true);
      filter_publisher = nh_.advertise<grid_map_msgs::GridMap>("/weld_map_filtered", 1, true);
      pc_marker_pub = nh_.advertise<visualization_msgs::Marker>("/weld_line_pc", 1);
      teste_marker_pub = nh_.advertise<visualization_msgs::Marker>("/weld_line_teste", 1);
      ransac_marker_pub = nh_.advertise<visualization_msgs::Marker>("/weld_line_ransac", 1);
      fuzzy_marker_pub = nh_.advertise<visualization_msgs::Marker>("/weld_line_fuzzy", 1);
      lrs_marker_pub = nh_.advertise<visualization_msgs::Marker>("/weld_lrs", 1);
      marker_fzrg_pub = nh_.advertise<visualization_msgs::Marker>("/weld_line_fuzzy_rg", 1);
      marker_fzrs_pub = nh_.advertise<visualization_msgs::Marker>("/weld_line_fuzzy_rs", 1);
      weld_data_pub = nh_.advertise<geometry_msgs::Vector3>("/weld_data", 1);
      dnorm_pub_ = it_.advertise("/depth_normalized", 1);
      dgauss_pub_ = it_.advertise("/depth_gaussian_threshold", 1);

      imgs.setMaxSize(3);

      nh_.param("filter_chain_parameter_name", filterChainParametersName_, std::string("grid_map_filters"));
      nh_.param("/weld_map/map_resolution", p_map_resolution, float(0.01));
      nh_.param("/weld_map/length", p_length, float(0.4));
      nh_.param("/weld_map/width", p_width, float(0.4));
      nh_.param("/weld_map/verbose", p_verb, true);
      nh_.param("/weld_map/filter_pc", p_filter, true);
      nh_.param("/weld_map/cv_window", p_cv_window, true);
      nh_.param("/weld_map/mean_filter", p_mean_filter, false);
      nh_.param("/weld_map/surface_fitting", p_surface_fitting, false);
      nh_.param("/weld_map/submap_buffer", p_buffer, int(2));
      nh_.param("/weld_map/stdev_i", p_stdev_i, int(5));
      nh_.param("/weld_map/smooth_fuzzy", p_smooth_fuzzy, false);
      nh_.param("/weld_map/NaN_neighbor_radius", p_nan_neighbor, 2);
      nh_.param("/weld_map/force_line_detection_method", p_method, std::string("DONT"));
      nh_.param("/weld_map/ransac_iterations", p_ransac_iterations, int(50));
      nh_.param("/weld_map/inlier_distance_threshold", p_inlier_dist_thrs, float(0.015));
      nh_.param("/weld_map/ransac_minimum_inliers", p_ransac_min_inliers, int(8));
      nh_.param("/weld_map/expected_weld_width", p_weld_width_expected, float(0.015));
      
      
      nh_.getParam("/weld_map/weld_data", p_weld_data);

      if (p_weld_data.size() != 8) {
        ROS_ERROR("weld_data must have 8 elements, got %lu", p_weld_data.size());
      }

      p_weld_width = p_weld_data[1];
      p_point1.x = p_weld_data[2];
      p_point2.x = p_weld_data[3];
      p_point1.y = p_weld_data[4];
      p_point2.y = p_weld_data[5];
      p_n1 = static_cast<int>(p_weld_data[6]);
      p_n2 = static_cast<int>(p_weld_data[7]);

      counter = 0;
      meanZ = 0;
      line_f_pc.intercept = 0;
      line_f_pc.slope = 0;
      first_message = false;

      lrs_y = ArrayXd::Zero(p_stdev_i);
      lrs_ang = ArrayXd::Zero(p_stdev_i);
      lrs_w = ArrayXd::Zero(p_stdev_i);
      pc_y = ArrayXd::Zero(3*p_stdev_i);
      pc_ang = ArrayXd::Zero(3*p_stdev_i);
      pc_w = ArrayXd::Zero(3*p_stdev_i);
      pc_y_r = ArrayXd::Zero(3*p_stdev_i);
      pc_ang_r = ArrayXd::Zero(3*p_stdev_i);

      sd_lrs_y = ArrayXd::Zero(p_stdev_i);
      sd_lrs_ang = ArrayXd::Zero(p_stdev_i);
      sd_lrs_w = ArrayXd::Zero(p_stdev_i);
      sd_pc_y = ArrayXd::Zero(p_stdev_i);
      sd_pc_ang = ArrayXd::Zero(p_stdev_i);
      sd_pc_w = ArrayXd::Zero(p_stdev_i);
      sd_pc_y_r = ArrayXd::Zero(p_stdev_i);
      sd_pc_ang_r = ArrayXd::Zero(p_stdev_i);

      robot_pos_x = ArrayXd::Zero(p_stdev_i);
      robot_pos_y = ArrayXd::Zero(p_stdev_i);
      robot_pos_z = ArrayXd::Zero(p_stdev_i);
      robot_roll  = ArrayXd::Zero(p_stdev_i);
      robot_pitch = ArrayXd::Zero(p_stdev_i);
      robot_yaw   = ArrayXd::Zero(p_stdev_i);
      robot_lin_x = ArrayXd::Zero(p_stdev_i);
      robot_lin_y = ArrayXd::Zero(p_stdev_i);
      robot_lin_z = ArrayXd::Zero(p_stdev_i);
      robot_ang_x = ArrayXd::Zero(p_stdev_i);
      robot_ang_y = ArrayXd::Zero(p_stdev_i);
      robot_ang_z = ArrayXd::Zero(p_stdev_i);

      if(p_cv_window){
        // cv::namedWindow(OPENCV_WINDOW_1);
        cv::namedWindow(OPENCV_WINDOW_2);
        // cv::namedWindow(OPENCV_WINDOW_3);
        // cv::namedWindow(OPENCV_WINDOW_4);
        cv::namedWindow(OPENCV_WINDOW_5);
        // cv::namedWindow(OPENCV_WINDOW_6);
        // cv::namedWindow(OPENCV_WINDOW_7);
        cv::namedWindow(OPENCV_WINDOW_8);
        cv::namedWindow(OPENCV_WINDOW_9);
      }
      
      // Setup fuzzylite engine using .fis file
      engine = new fl::Engine();
      // engine = fl::FisImporter().fromFile("/home/nicolas/catkin_ws/src/weld_finder/center_ang_weld.fis");
      engine = fl::FisImporter().fromFile("/home/nicolas/catkin_ws/src/weld_finder/weld_feat.fis");
      cout << engine->toString() << endl;
      // engine = fl::FisImporter().fromFile("$(find weld_finder)/center_ang_weld.fis");
      center_pc = new fl::InputVariable;
      center_lrs = new fl::InputVariable;
      ang_pc = new fl::InputVariable;
      ang_diff = new fl::InputVariable;
      width_pc = new fl::InputVariable;
      width_lrs = new fl::InputVariable;
      weight_pc_center = new fl::OutputVariable;
      weight_pc_ang = new fl::OutputVariable;
      weight_pc_width = new fl::OutputVariable;

      std::string status;
      if (not engine->isReady(&status)){
        throw Exception("[engine error] engine is not ready:\n" + status, FL_AT);
      }

      // Setup filter chain.
      if (!filterChain_.configure(filterChainParametersName_, nh_)) {
        ROS_ERROR("Could not configure the filter chain!");
        return;
      }

      wmap["elevation"].setConstant(0.0);
      if(init_map()){
        ROS_INFO("Weld map initialized.");
      }else{ROS_ERROR("Weld map failed to initialize.");}

      MatrixXf& wmapdata = wmap["elevation"];

      wmapdata_1.setZero(wmapdata.rows(),wmapdata.cols());
      wmapdata_2.setZero(wmapdata.rows(),wmapdata.cols());
    }

    ~weld_depth()
    {
      // cv::destroyWindow(OPENCV_WINDOW_1);
      cv::destroyWindow(OPENCV_WINDOW_2);
      // cv::destroyWindow(OPENCV_WINDOW_3);
      // cv::destroyWindow(OPENCV_WINDOW_4);
      cv::destroyWindow(OPENCV_WINDOW_5);
      // cv::destroyWindow(OPENCV_WINDOW_6);
      // cv::destroyWindow(OPENCV_WINDOW_7);
      cv::destroyWindow(OPENCV_WINDOW_8);
      cv::destroyWindow(OPENCV_WINDOW_9);

      delete engine;
      delete center_pc;
      delete center_lrs;
      delete ang_pc;
      delete ang_diff;
      delete width_pc;
      delete width_lrs;
      delete weight_pc_center;
      delete weight_pc_ang;
      delete weight_pc_width;
    }


    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// APLICA FUZZY ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    Vector3f weld_fuzzy(bool ransac_win){
      std::string status;
      if (not engine->isReady(&status))
          throw Exception("[engine error] engine is not ready:\n" + status, FL_AT);

      // Define entradas e saidas fuzzy
      center_pc = engine->getInputVariable("center_pc");
      center_lrs = engine->getInputVariable("center_lrs");
      ang_pc = engine->getInputVariable("ang_pc");
      ang_diff = engine->getInputVariable("ang_diff");
      width_pc = engine->getInputVariable("width_pc");
      width_lrs = engine->getInputVariable("width_lrs");
      weight_pc_center = engine->getOutputVariable("weight_pc_center");
      weight_pc_ang = engine->getOutputVariable("weight_pc_ang");
      weight_pc_width = engine->getOutputVariable("weight_pc_width");

      // Joga os desvios nas entradas respectivas
      if(ransac_win){
        ang_diff->setValue(pc_ang_r.tail(3).mean()-lrs_ang(0));
        center_pc->setValue(sd_pc_y_r(0));
        ang_pc->setValue(sd_pc_ang_r(0));
      }else{
        ang_diff->setValue(pc_ang.tail(3).mean()-lrs_ang(0));
        center_pc->setValue(sd_pc_y(0));
        ang_pc->setValue(sd_pc_ang(0));
      }
      center_lrs->setValue(sd_lrs_y(0));
      width_pc->setValue(sd_pc_w(0));
      width_lrs->setValue(sd_lrs_w(0));

      // Roda o fuzzy
      engine->process();

      // Pega as saidas
      float weight_c = weight_pc_center->getValue();
      float weight_ang = weight_pc_ang->getValue();
      float weight_w = weight_pc_width->getValue();
      Vector3f return_vec = {weight_c, weight_ang, weight_w};

      // FULL REPORT
      // if(p_verb) {
        // cout << "FUZZY REPORT: " << endl;
        // cout << "INPUT CENTER [pc_y_reg, pc_y_rans, lrs_y]: - [" << sd_pc_y(0) << ", " << sd_pc_y_r(0) << ", " << sd_lrs_y(0) << "]; OUTPUT CENTER WEIGHT: " << weight_c << endl;
        // cout << "INPUT ANG [pc_ang_reg, pc_ang_rans, ang_diff]: [" << sd_pc_ang(0) << ", " << sd_pc_ang_r(0) << ", " << pc_ang_r.tail(3).mean()-lrs_ang(0) << "]; OUTPUT ANG WEIGHT: " << weight_ang << endl;
        // cout << "INPUT WIDTH [pc_w, lrs_w]: [" << sd_pc_w(0) << ", " << sd_lrs_w(0) << "]; OUTPUT WIDTH WEIGHT: " << weight_w << endl;
      // }

      // if(p_verb) {
        // cout << "DESVIOS:" << endl;
        // cout << "PC_Y" << endl << sd_pc_y << endl;
        // cout << "PC_Y_R" << endl << sd_pc_y_r << endl;
        // cout << "LRS_Y" << endl << sd_lrs_y << endl;
        // cout << "PC_ANG" << endl << sd_pc_ang << endl;
        // cout << "PC_ANG_R" << endl << sd_pc_ang_r << endl;
        // cout << "LRS_ANG" << endl << sd_lrs_ang << endl;
        // cout << "PC_W" << endl << sd_pc_w << endl;
        // cout << "LRS_W" << endl << sd_lrs_w << endl;
      // }

      return return_vec;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// ENCONTRA DESVIO PADRAO ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    // Standard deviation
    double stdev(const ArrayXd& array) {
        double mean = array.mean();
        double variance = (array - mean).square().mean();
        return sqrt(variance);
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// ATUALIZA ARRAY REMOVENDO O MAIS VELHO E INSERINDO NOVO ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    void update_array(Eigen::ArrayXd& array, double new_value) {
        // Shift elements to the right
        array.tail(array.size() - 1) = array.head(array.size() - 1);
        // Insert new value at the beginning
        array(0) = new_value;
        
        return;
    }
    // void update_array(Eigen::ArrayXd& array, double new_value) {
    //     // Shift elements to the left
    //     array.head(array.size() - 1) = array.tail(array.size() - 1);
    //     // Insert new value at the end
    //     array(array.size() - 1) = new_value;

    //     return;
    // }


    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// LRS WELD DATA CALLBACK ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    void lrsCb(const geometry_msgs::Vector3& msg){
      if(p_verb) cout << "LRS DATA - CENTER: " << -msg.x << "; ANG: " << msg.z << "; WIDTH: " << msg.y << endl;

      // PRINT DADOS LRS
      cout << "[5 " << -0.06 << " " << -msg.x << " " << 0 << " " << msg.z << " " << msg.y << " 0 0];" << endl;
      update_array(lrs_y, -msg.x);
      update_array(lrs_ang, msg.z);
      update_array(lrs_w, msg.y);

      Point2D sphere_center;
      visualization_msgs::Marker marker_lrs;
      sphere_center.x = -0.06;
      sphere_center.y = -msg.x;
      marker_lrs = marker_sphere(sphere_center, 0, 1, 0);
      lrs_marker_pub.publish(marker_lrs);

      return;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// ODOM DATA CALLBACK ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    void odomCb(const nav_msgs::Odometry::ConstPtr& msg)
    {
        //Posicao
        update_array(robot_pos_x, msg->pose.pose.position.x);
        update_array(robot_pos_y, msg->pose.pose.position.y);
        update_array(robot_pos_z, msg->pose.pose.position.z);

        //Orientacao
        tf::Quaternion q(
            msg->pose.pose.orientation.x,
            msg->pose.pose.orientation.y,
            msg->pose.pose.orientation.z,
            msg->pose.pose.orientation.w
        );
        double roll, pitch, yaw;
        tf::Matrix3x3(q).getRPY(roll, pitch, yaw);

        update_array(robot_roll, roll);
        update_array(robot_pitch, pitch);
        update_array(robot_yaw, yaw);

        //Velocidade linear
        update_array(robot_lin_x, msg->twist.twist.linear.x);
        update_array(robot_lin_y, msg->twist.twist.linear.y);
        update_array(robot_lin_z, msg->twist.twist.linear.z);

        //Velocidade angular
        update_array(robot_ang_x, msg->twist.twist.angular.x);
        update_array(robot_ang_y, msg->twist.twist.angular.y);
        update_array(robot_ang_z, msg->twist.twist.angular.z);
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// POINT CLOUD CALLBACK ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    void pcCb (const sensor_msgs::PointCloud2ConstPtr& msg)
    {
      // pcl::PointCloud<pcl::PointXYZ> *output = new pcl::PointCloud<pcl::PointXYZ>;
      // pcl::PointCloud<pcl::PointXYZ>::Ptr outputptr (output);

      // // converte pra pcl
      // pcl_conversions::toPCL(*msg, *output);

      time1 = ros::Time::now();

      // geometry_msgs::TransformStamped transform;
      // sensor_msgs::PointCloud2 cloud_out;
      MatrixXf& wmapdata = wmap["elevation"];

      Vector3f fuzzy_data;

      // pega a transform entre o frame da mensagem e weld_map e aplica com a nova referencia
      // try{
      //   transform = tf_buffer_.lookupTransform("weld_map", msg->header.frame_id, msg->header.stamp, ros::Duration(1.0));
      //   tf2::doTransform(*msg, cloud_out, transform);
      //   pc_pub_.publish(cloud_out);
      // }catch (tf2::TransformException& ex){
      //   ROS_WARN("%s", ex.what());
      //   return;
      // }

      const sensor_msgs::PointCloud2ConstPtr& outptr = boost::make_shared<sensor_msgs::PointCloud2>(*msg);

      pcl::PointCloud<pcl::PointXYZ>::Ptr it_cloud(new pcl::PointCloud<pcl::PointXYZ>);
      pcl::PCLPointCloud2 it_pc2;
      
      pcl::PointCloud<pcl::PointXYZ>::Ptr it_f_cloud(new pcl::PointCloud<pcl::PointXYZ>);
      pcl::PCLPointCloud2 it_pc2_f;

      // FILTRO PARA O GRID - TROCANDO POR UM FILTRO PARA A INFERENCIA DA CURVATURA DO TANQUE 
      // // filter pointcloud
      // if(p_filter){
      //   // from ROS to PCL
      //   pcl::PCLPointCloud2* aux_pc2 = new pcl::PCLPointCloud2;
      //   pcl::PCLPointCloud2ConstPtr cloudPtr(aux_pc2);
      //   pcl_conversions::toPCL(*outptr, *aux_pc2);
      //   // set filter
      //   pcl::VoxelGrid<pcl::PCLPointCloud2> sor;
      //   sor.setInputCloud(cloudPtr);
      //   // set voxel and filter
      //   sor.setLeafSize(p_map_resolution, p_map_resolution, p_map_resolution);
      //   delete aux_pc2;
      //   sor.filter(it_pc2);
      // }else{
      //   // from ROS to PCL
      //   pcl_conversions::toPCL(*outptr, it_pc2);
      // }

      // SUFACE FITTING PARA FUTURA ESTRATEGIA DE SVM
      if(p_surface_fitting){
  
        // FILTRO PRA REDUZIR DRASTICAMENTE A QUANTIDADE DE PONTOS (NEIGHBOR + CROP) 
        // ENTRA = *outptr, SAI = it_pc2_f
        // from ROS to PCL
        pcl::PCLPointCloud2* aux_pc2 = new pcl::PCLPointCloud2;
        pcl::PCLPointCloud2ConstPtr cloudPtr(aux_pc2);
        pcl_conversions::toPCL(*outptr, *aux_pc2);
        delete aux_pc2;
        // set median neighbor filter
        pcl::VoxelGrid<pcl::PCLPointCloud2> nbf;
        nbf.setInputCloud(cloudPtr);
        // set voxel and filter
        float voxel = 0.1;
        nbf.setLeafSize(voxel, voxel, voxel);
        nbf.filter(it_pc2_f);
        if(p_verb) cout << "PONTOS NA PC FILTRADA SEM CROP: " << it_pc2_f.height*it_pc2_f.width << endl;
        // set crop filter
        pcl::CropBox<pcl::PCLPointCloud2> boxFilter;
        // set crop box  and filter
        boxFilter.setMin(Eigen::Vector4f(-p_length/2, -p_width/2, -0.2, 1.0));
        boxFilter.setMax(Eigen::Vector4f(p_length/2, p_width/2, 0.2, 1.0));
        const pcl::PCLPointCloud2ConstPtr& ptr = boost::make_shared<pcl::PCLPointCloud2>(it_pc2_f);
        boxFilter.setInputCloud(ptr);
        boxFilter.filter(it_pc2_f);
        if(p_verb) cout << "PONTOS NA PC FILTRADA: " << it_pc2_f.height*it_pc2_f.width << endl;

        // PUBLICAR PC FILTRADA
        // ENTRA = it_pc2_f, SAI = NADA
        // sensor_msgs::PointCloud2 pc_f_out;
        // pcl_conversions::fromPCL(it_pc2_f, pc_f_out);
        // pc_f_pub_.publish(pc_f_out);

        // ITERAR PC FILTRADA
        // ENTRA = it_pc2_f, SAI = vetor C[6]
        float sxi, sxi2, sxi3, sxi4, syi, syi2, syi3, syi4, sxiyi, sxi2yi, sxi3yi, sxi2yi2, sxiyi2, sxiyi3;
        pcl::fromPCLPointCloud2(it_pc2_f, *it_f_cloud);
        Eigen::Matrix<float, 6, 6> B = MatrixXf::Zero(6,6);
        Eigen::Matrix<float, 6, 1> F = MatrixXf::Zero(6,1);
        Eigen::Matrix<float, 6, 1> C = MatrixXf::Zero(6,1);
        // cv::Mat B = cv::Mat::zeros(6,6, CV_8UC3);
        // cv::Mat F = cv::Mat::zeros(1,6, CV_8UC3);
        if(it_f_cloud->points.size()>5){
          // cout << "PONTOS: " << endl;
          for (size_t i = 0; i < it_f_cloud->points.size(); ++i)
          {
            float xi = it_f_cloud->points[i].x;
            float yi = it_f_cloud->points[i].y;
            float zi = it_f_cloud->points[i].z;
            // cout << xi << ", " << yi << ", " << zi << "; ";

            Eigen::Matrix<float, 6, 6> Baux;
            Baux << 1, xi, yi, xi*xi, xi*yi, yi*yi, xi, xi*xi, xi*yi, xi*xi*xi, xi*xi*yi, xi*yi*yi, yi, xi*yi, yi*yi, xi*xi*yi, xi*yi*yi, yi*yi*yi, xi*xi, xi*xi*xi, xi*xi*yi, pow(xi,4), xi*xi*xi*yi, xi*xi*yi*yi, xi*yi, xi*xi*yi, xi*yi*yi, xi*xi*xi*yi, xi*xi*yi*yi, xi*yi*yi*yi, yi*yi, xi*yi*yi, yi*yi*yi, xi*xi*yi*yi, xi*yi*yi*yi, pow(yi,4);
            Eigen::Matrix<float, 6, 1> Faux;
            Faux << zi, xi*zi, yi*zi, xi*xi*zi, xi*yi*zi, yi*yi*zi;
            // cv::Mat Baux = (cv::Mat_<float>(6,6) << 00, 01, 02, 03, 04, 05, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25, 30, 31, 32, 33, 34, 35, 40, 41, 42, 43, 44, 45, 50, 51, 52, 53, 54, 55);
            // cv::Mat Faux = (cv::Mat_<float>(1,6) << zi, xi*zi, yi*zi, xi*xi*zi, xi*yi*zi, yi*yi*zi);
            // cv::Mat Baux = (cv::Mat_<float>(6,6) << 1, xi, yi, xi*xi, xi*yi, yi*yi, xi, xi*xi, xi*yi, xi*xi*xi, xi*xi*yi, xi*yi*yi, yi, xi*yi, yi*yi, xi*xi*yi, xi*yi*yi, yi*yi*yi, xi*xi, xi*xi*xi, xi*xi*yi, pow(xi,4), xi*xi*xi*yi, xi*xi*yi*yi, xi*yi, xi*xi*yi, xi*yi*yi, xi*xi*xi*yi, xi*xi*yi*yi, xi*yi*yi*yi, yi*yi, xi*yi*yi, yi*yi*yi, xi*xi*yi*yi, xi*yi*yi*yi, pow(yi,4));

            B = B + Baux;
            F = F + Faux;
          }
          // CRAMER
          C = cramer(B,F);
          C = C / it_f_cloud->points.size();
          if(p_verb) cout << endl << "RESULTADO: " << endl << C << endl;
        }
        
        // PAREI AQUI: TESTAR DETERMINANTES, RESOLVER SISTEMA LINEAR, CONTINUAR A INFERENCIA DE CURVATURA E PRINTAR EQ DO PLANO 

      }
      time2 = ros::Time::now();

      pcl_conversions::toPCL(*outptr, it_pc2);

      // CROP BOX FILTER (DEMORA MAIS QUE FAZER O IF NO ITERADOR)
      // ENTRA = it_pc2_f, SAI = it_pc2_f
      // pcl::CropBox<pcl::PCLPointCloud2> boxFilter;
      // const pcl::PCLPointCloud2ConstPtr& ptr = boost::make_shared<pcl::PCLPointCloud2>(it_pc2_f);
      // boxFilter.setMin(Eigen::Vector4f(-p_length/2, -p_width/2, -0.2, 1.0));
      // boxFilter.setMax(Eigen::Vector4f(p_length/2, p_width/2, 0.2, 1.0));
      // boxFilter.setInputCloud(ptr);
      // boxFilter.filter(it_pc2_f);

      // POINT CLOUD ORDENADA = 3 x TEMPO DE PROCESSAMENTO EM MEDIA

      // DEFINE BASE CONSTANTE - REMOVER SE NAO USAR FILTRO DE MEDIAS
      wmapdata.setConstant(std::numeric_limits<double>::infinity());
      // wmapdata.setConstant(0.0);Gridmap

      // DEFININDO UMA CAMADA DE DEBUG PARA VISUALIZAR O ALGORITMO
      wmap.add("debug",0.0);
      MatrixXf& debug = wmap["debug"];

      pcl::fromPCLPointCloud2(it_pc2, *it_cloud);
      // int count = 0;

      // variaveis para armazenar minimos e maximos em x e y da assinalacao da pointcloud no mapa
      int minpx, maxpx, minpy, maxpy;
      maxpx = maxpy = 0;
      minpx = p_length;
      minpy = p_width;

      // ROS_INFO("EXISTEM %d PONTOS!", int(it_cloud->points.size()));
      for (size_t i = 0; i < it_cloud->points.size(); ++i)
      {
        // TESTE PRA TER IDEIA DA FREQUENCIA
        // if(i==350){cout << "x: " << it_cloud->points[35].x << ", y: " << it_cloud->points[35].y << ", z: " << it_cloud->points[35].z << endl; ROS_INFO("FRAME!");}
        

        // BOX CROP USANDO IF - DEMORA MENOS QUE O BOX FILTER CONTANTO QUE OS PONTOS SO PRECISEM SER USADOS NESTE ESCOPO
        if((it_cloud->points[i].x < p_length/2 && it_cloud->points[i].x > -p_length/2) 
        && (it_cloud->points[i].y < p_width/2 && it_cloud->points[i].y > -p_width/2) 
        && (it_cloud->points[i].z < 0.09 && it_cloud->points[i].z > -0.09)){
          // define os pontos x e y em relacao as coordenadas do grid e joga o z na coordenada
          int px = (p_length/2 - it_cloud->points[i].x)/p_map_resolution;
          int py = (p_width/2 - it_cloud->points[i].y)/p_map_resolution;
          wmapdata(px,py) = it_cloud->points[i].z;
          // atualiza o px e py minimos e maximos desta assinalacao
          if(px<minpx)minpx=px;if(px>maxpx)maxpx=px;if(py<minpy)minpy=py;if(py>maxpy)maxpy=py;
          // TESTAR QUANTOS PONTOS EM MEDIA EM CADA CELULA DO GRID (definir 4 ou 6 px,py pra monitorar e contar quantas assinalacoes sao feitas em cada frame de pc)
          // count++;
        }

      }

      
      
      // ROS_INFO("EXISTEM %i PONTOS DENTRO DO MAPA!", count);


      // FILTRO DE MEDIAS (3)
      if(p_mean_filter){
        // wmapdata = (wmapdata + wmapdata_1);
        // wmapdata = (wmapdata + wmapdata_2);
        // wmapdata = wmapdata/3;
        wmapdata = meanIgnoringNaN(wmapdata, wmapdata_1, wmapdata_2);
        wmapdata_2 = wmapdata_1;
        wmapdata_1 = wmapdata;
        // cout << wmapdata_1 << endl;
      }

      // define camada booleana para indicar elevacoes coerentes com uma variacao de profundidade do trilho de solda
      MatrixXf& slopedata = wmap["slope_bool"];
      MatrixXf& debugdata = wmap["debug"];

      std::vector<Point2D> slopePoints;
      std::vector<Vector3f> wSlopePoints;
      float deadZone = 0.03;
      meanZ = 0;

      // // itera toda a matriz de slopes armazenando coordenadas que representam pontos validos
      // for (int i = 0; i < numRows; ++i) {
      //   for (int j = 0; j < numCols; ++j) {
      //     cout << slopedata(i, j) << ", ";
      //     if (!std::isnan(slopedata(i, j))) { // testing if is not nan (filtered out)
      //     // if(slopedata(i, j)<10) {  // testing if its not infinite (filtered out)
      //       // cout << j << ", " << i << "; ";
      //       Point2D slopePoint = {static_cast<float>(i), static_cast<float>(j)};
      //       slopePoints.push_back(slopePoint);
      //       debug(i,j)=1;
      //     }
      //   }
      // }

      // itera numa parte da matriz de slopes armazenando coordenadas que representam pontos validos
      // area de iteracao definida pelos limites de assinalacao da ultima aquisicao menos 'p_buffer' celulas de cada lado
      // p_buffer>1 elimina as celulas da borda, que geram uma normal elevada devido a vizinhanca com celula nao assinalada
      grid_map::Index submapStartIndex(minpx+p_buffer,minpy+p_buffer);
      grid_map::Index submapBufferSize(maxpx-minpx-p_buffer, maxpy-minpy-p_buffer);
      Line previousLine;
      previousLine.intercept = line_f_pc.intercept;
      previousLine.slope = line_f_pc.slope;
      
      // cout << "Previous line - slope: " << previousLine.slope << ", Intercept: " << previousLine.intercept << endl;

      // aplica filtros para identificar e remover curvas, e ressaltar linhas
      wmap["slope_bool"] = processMatrix(wmap["slope_bool"]);

      // eliminar outliers (pontos unicos cercados de 0) utilizando filtro de vizinhanca
      slopedata = neighboringFilter(wmap, "slope_bool",3,1);
      // slopedata = neighboringFilter(wmap, "slope_bool",5,3);
      // int count_b = 0;

      for (grid_map::SubmapIterator iterator(wmap, submapStartIndex, submapBufferSize); !iterator.isPastEnd(); ++iterator) {
        if (!std::isnan(wmap.at("slope_bool", *iterator))) { // testing if is not nan (filtered out)
        // count_b++;
          if(wmap.at("elevation", *iterator)<10) {  // testing if its not infinite (filtered out)
            Point2D slopePoint;
            Array2i aux = iterator.getSubmapIndex();
            aux(0,0) = aux(0,0)+p_buffer;
            aux(1,0) = aux(1,0)+p_buffer;
            slopePoint.x = aux(0,0);
            slopePoint.y = aux(1,0);
            meanZ += wmap.at("elevation", *iterator);
            float point_distance = calculateDistance(slopePoint, previousLine);   // calcula distancia do ponto em relacao a linha de solda passada
            float point_weight = (point_distance > deadZone)                      // atribui menor peso a cada ponto muito distante a linha passada
                                   ? 1.0f / (1.0f + (point_distance - deadZone)) // Diminished weight for distant points
                                   : 1.0f; 
            // point_weight = 1.0f / (1.0f + point_distance);
            if((previousLine.intercept != 0) && !isnan(previousLine.intercept)) wSlopePoints.push_back(Eigen::Vector3f(aux(0,0),aux(1,0),point_weight));
            slopePoints.push_back(slopePoint);
            wmap.at("debug", *iterator)=-1;
          }
        }
      }
      // cout << "TOTAL POINTS: " << count_b << endl;

       
      // cout << "MeanZ: " << meanZ << ", slope points size: " << slopePoints.size() << endl;
      // cout << "Weight points size: " << wSlopePoints.size() << endl;
      meanZ = meanZ / slopePoints.size();
      slopePoints = filterPointsByNeighborhood(slopePoints, wmap["elevation"], p_nan_neighbor);
      wSlopePoints = filterPointsByNeighborhood(wSlopePoints, wmap["elevation"], p_nan_neighbor);
      for (const auto& point : slopePoints) {
        debugdata(point.x, point.y) = 1;
      }



      cv::Mat slopes;
      eigen2cv(slopedata, slopes);

      // DETECTAR DITCH - NAO FUNCIONOU BEM
      // std::vector<std::pair<cv::Point, cv::Point>> lines;
      // lines = detectDitch_w(slopes, 0.03);

      // // Output the detected lines
      // if (!lines.empty()) {
      //     for (const auto& line : lines) {
      //         std::cout << "Line: (" << line.first.x << ", " << line.first.y << ") to ("
      //                   << line.second.x << ", " << line.second.y << ")" << std::endl;
      //     }
      // } else {
      //     std::cout << "No lines detected." << std::endl;
      // }

      Line weightedLine;
      if((previousLine.intercept != 0) && !isnan(previousLine.intercept)) {
        weightedLine = weightedLinearRegression(wSlopePoints);
        // cout << "WEIGHTED! Slope: " << weightedLine.intercept << ", Intercept: " << weightedLine.slope << endl;
      }

      // CALCULA A LINHA DE SOLDA E GUARDA EM line_pc
      Line line_pc = calculate_weld_line(slopePoints);

      // ENCONTRA A LARGURA DA LINHA DE SOLDA
      pair<double, double> weld_width_pc = meanWeightedDistances(line_pc.slope, line_pc.intercept, slopePoints); // REGRESSAO PONDERADA
      
      double correction_pc = 0;
      correction_pc = weld_width_pc.first-weld_width_pc.second;
      if((weld_width_pc.first != 0) && (weld_width_pc.second != 0)){correction_pc = correction_pc/2;}

      pair<double, double> weld_width_pc_aux = meanWeightedDistances(line_pc.slope, line_pc.intercept-correction_pc, slopePoints); // REGRESSAO PONDERADA
      if(p_verb){
        cout << "WELD WIDTH REGRESSION >> LEFT: " << weld_width_pc.first*p_map_resolution << ", RIGHT: " << weld_width_pc.second*p_map_resolution << endl;
        cout << "WELD WIDTH FIXED REGRESSION >> LEFT: " << weld_width_pc_aux.first*p_map_resolution << ", RIGHT: " << weld_width_pc_aux.second*p_map_resolution << endl;
      }
      double correct_pc = 0;
      correct_pc = weld_width_pc_aux.first-weld_width_pc_aux.second;
      if((correction_pc-correct_pc)>0){
        line_pc.intercept=line_pc.intercept-correction_pc;
      }
      double line_width_pc = (weld_width_pc_aux.first + weld_width_pc_aux.second - 1)*p_map_resolution;
      
      // Decide qual metodo de regressao sera utilizado, linear regular ou ponderada
      if((previousLine.intercept != 0) && !isnan(previousLine.intercept) && !(p_method=="LINREG")) {
        line_f_pc.slope = weightedLine.slope;
        line_f_pc.intercept = weightedLine.intercept;
        // cout << "previousLine.intercept diferente de zero! (USOU WEIGHTED LINE)" << endl;
      }else{
        line_f_pc.slope = line_pc.slope;
        line_f_pc.intercept = line_pc.intercept;
        // cout << "previousLine.intercept foi igual a zero! (USOU LINE_PC)" << endl;
      }
      float pc_y_fixed = p_width/2-(line_f_pc.slope*((p_length/2 + 0.06)/p_map_resolution)+line_f_pc.intercept)*p_map_resolution;
      update_array(pc_y, pc_y_fixed);
      update_array(pc_ang, line_f_pc.slope);

      // definindo pontos da linha identificada
      Point2D startPoint_rg, endPoint_rg;

      startPoint_rg.x = (p_length/2); // Assuming line starts from the southern edge of the grid
      startPoint_rg.y = (p_width/2)-line_f_pc.intercept*p_map_resolution;
      // debug(startPoint_rg.x,startPoint_rg.y)=2;

      endPoint_rg.x = (p_length/2)-(slopedata.rows()-1)*p_map_resolution; // Assuming line ends at the northern edge of the grid
      endPoint_rg.y = (p_width/2)-(line_f_pc.slope*(slopedata.rows()-1)+line_f_pc.intercept)*p_map_resolution;
      // debug(endPoint_rg.x,endPoint_rg.y)=2;

      if(p_verb){
        cout << "----------------------- REGRESSION LINE -----------------------" << endl;
        cout << "Start point WEIGHTED: " << startPoint_rg.x <<" x, " << startPoint_rg.y << " y." << endl;
        cout << "End point WEIGHTED: " << endPoint_rg.x <<" x, " << endPoint_rg.y << " y." << endl;
      }
      // PRINT DADOS PC
      cout << "[1 " << startPoint_rg.x << " " << startPoint_rg.y << " " << endPoint_rg.x << " " << endPoint_rg.y << " " << line_width_pc << " " << line_f_pc.slope << " " << line_f_pc.intercept*p_map_resolution <<  "];" << endl;

      visualization_msgs::Marker line_strip_pc;
      line_strip_pc = marker_start_end(startPoint_rg, endPoint_rg, 0, 1, 0);

      pc_marker_pub.publish(line_strip_pc);
      

      // Apply RANSAC to find the two best line models
      // auto [line1, line2] = findTwoBestFitLines(slopePoints, iterations, distance_threshold, min_inliers);

      std::vector<bool> mask(slopePoints.size(), false);  // To mark points already used as inliers
      std::vector<Point2D> inliers_idx1;
      Line line_r = ransac_line(slopePoints, mask, p_ransac_iterations, p_inlier_dist_thrs, p_ransac_min_inliers, inliers_idx1);

      // definindo pontos da linha identificada
      Point2D startPoint_rs, endPoint_rs;

      startPoint_rs.x = p_length/2; // Assuming line starts from the southern edge of the grid
      startPoint_rs.y = p_width/2-line_r.intercept*p_map_resolution;
      // debug(startPoint_rs.x,startPoint_rs.y)=2;

      endPoint_rs.x = p_length/2-(slopedata.rows()-1)*p_map_resolution; // Assuming line ends at the northern edge of the grid
      endPoint_rs.y = p_width/2-(line_r.slope*(slopedata.rows()-1)+line_r.intercept)*p_map_resolution;
      // debug(endPoint_rs.x,endPoint_rs.y)=2;

      float pc_y_r_fixed = p_width/2-(line_r.slope*((p_length/2 + 0.06)/p_map_resolution)+line_r.intercept)*p_map_resolution;
      // cout << "-0.06/p_map_resolution: " << (p_length/2 + 0.06)/p_map_resolution << "; line_r.slope: " << line_r.slope << endl;
      // cout << "line_r.slope*((p_length/2 + 0.06)/p_map_resolution): " << line_r.slope*((p_length/2 + 0.06)/p_map_resolution) << "; (line_r.slope*((p_length/2 + 0.06)/p_map_resolution)+line_r.intercept): " << (line_r.slope*(-0.06/p_map_resolution)+line_r.intercept) << endl;
      // cout << "(line_r.slope*((p_length/2 + 0.06)/p_map_resolution)+line_r.intercept)*p_map_resolution: " << (line_r.slope*((p_length/2 + 0.06)/p_map_resolution)+line_r.intercept)*p_map_resolution << "; pc_r_fixed: " << pc_y_r_fixed << endl;
      update_array(pc_y_r, pc_y_r_fixed);
      update_array(pc_ang_r, line_r.slope);


      if(p_verb){
        cout << "Alfa e Beta, Ransac: " << line_r.intercept << ", " << line_r.slope << endl;
        cout << "----------------------- RANSAC LINE -----------------------" << endl;
        cout << "Start point RANSAC: " << startPoint_rs.x <<" x, " << startPoint_rs.y << " y." << endl;
        cout << "End point RANSAC: " << endPoint_rs.x <<" x, " << endPoint_rs.y << " y." << endl;
      }

      visualization_msgs::Marker line_strip_ransac;
      line_strip_ransac = marker_start_end(startPoint_rs, endPoint_rs, 1, 0, 0);
      ransac_marker_pub.publish(line_strip_ransac);

      // ENCONTRA A LARGURA DA LINHA DE SOLDA RANSAC
      pair<double, double> weld_width_r = meanWeightedDistances(line_r.slope, line_r.intercept, slopePoints); // RANSAC
      
      double correction_ransac = 0;
      correction_ransac = weld_width_r.first-weld_width_r.second;
      if((weld_width_r.first != 0) && (weld_width_r.second != 0)){correction_ransac = correction_ransac/2;}

      pair<double, double> weld_width_r_aux = meanWeightedDistances(line_r.slope, line_r.intercept-correction_ransac, slopePoints); // RANSAC

      double correct_ransac = 0;
      correct_ransac = weld_width_r_aux.first-weld_width_r_aux.second;
      if((correction_ransac-correct_ransac)>0){
        line_r.intercept=line_r.intercept-correction_ransac;
      }
      double line_width_ransac = (weld_width_r_aux.first + weld_width_r_aux.second - 1)*p_map_resolution;

      // PRINT DADOS RANSAC
      cout << "[-1 " << startPoint_rs.x << " " << startPoint_rs.y << " " << endPoint_rs.x << " " << endPoint_rs.y << " " << line_width_ransac << " " << line_r.slope << " " << line_r.intercept*p_map_resolution <<  "];" << endl;

      // Avalia o RANSAC com relacao a regresssao linear baseado no desvio padrao dos vetores de ambos (CALCULO OBSOLETO, SUBSTITUIDO PELA FUNCAO DE SCORE)
      // float ransac_score = ((stdev(pc_y_r)/stdev(pc_y)) + (0.8*stdev(pc_ang_r)/stdev(pc_ang)))/2;


      // cout << "LINHAS [slp, int] -- PC: [" << line_f_pc.slope <<  ", " << line_f_pc.intercept << "], RS: [" << line_r.slope << ", " << line_r.intercept << "]" << endl;
      std::pair<double, double> line_consistencies = compareTwoLinesWithConsistency(slopePoints, line_f_pc, line_r, p_inlier_dist_thrs, 
                                                                              curInliers_pc, curInliers_r, prevInliers_pc, prevInliers_r, 0.8);


      // Atualiza historico de pontos pertencentes e calcula o score de cada metodo
      prevInliers_pc = curInliers_pc;
      prevInliers_r = curInliers_r;

      float score_r = computeLineModelScore(line_consistencies.second, curInliers_r.size(), slopePoints.size(), stdev(pc_ang_r), stdev(pc_y_r));
      float score_pc = computeLineModelScore(line_consistencies.first, curInliers_pc.size(), slopePoints.size(), stdev(pc_ang), stdev(pc_y));

      if(p_verb){
        cout << "[Consist_r: " << line_consistencies.second << ", Inliers_r: " << curInliers_r.size() << ", Std_slope_r: " << stdev(pc_ang_r) << ", Std_intercept_r: " << stdev(pc_y_r) << endl;
        cout << "Consist_pc: " << line_consistencies.first << ", Inliers_pc: " << curInliers_pc.size() << ", Std_slope_pc: " << stdev(pc_ang) << ", Std_intercept_pc: " << stdev(pc_y) << "]" << endl;
        cout << "[Score_pc: " << score_pc << ", Score_r: " << score_r << "]" << endl;
      }

      if(p_verb){
        cout << "WELD WIDTH RANSAC >> LEFT: " << weld_width_r.first*p_map_resolution << ", RIGHT: " << weld_width_r.second*p_map_resolution << endl;
        cout << "WELD WIDTH FIXED RANSAC >> LEFT: " << weld_width_r_aux.first*p_map_resolution << ", RIGHT: " << weld_width_r_aux.second*p_map_resolution << endl;
        // cout << "RANSAC SCORE: " << ransac_score << endl;
      }

      // Decide qual metodo sera utilizado, ransac ou regressao
      bool use_ransac = false;
      if(score_r>score_pc || p_method=="RANSAC"){use_ransac = true;}
      if(p_method=="LINREG" || p_method=="WEIGHTED"){use_ransac = false;}
      // cout << "Usar RANSAC: " << use_ransac << endl;

      if(use_ransac){
        update_array(pc_w,(weld_width_r_aux.first + weld_width_r_aux.second - 1)*p_map_resolution);
      }else{
        update_array(pc_w,(weld_width_pc_aux.first + weld_width_pc_aux.second - 1)*p_map_resolution);
      }

      // Atualiza arrays de desvio padrao para cada variavel
      update_array(sd_pc_y, stdev(pc_y));
      update_array(sd_pc_y_r, stdev(pc_y_r));
      update_array(sd_lrs_y, stdev(lrs_y));
      update_array(sd_pc_ang, stdev(pc_ang));
      update_array(sd_pc_ang_r, stdev(pc_ang_r));
      update_array(sd_lrs_ang, stdev(lrs_ang));
      update_array(sd_pc_w, stdev(pc_w));
      update_array(sd_lrs_w, stdev(lrs_w));
      // cout << "Centro y reg: " << pc_y(0) << ", Centro y ransac: " << pc_y_r(0) <<  endl;

      // Aplica fuzzy sobre o LRS e o identificado da point cloud
      fuzzy_data = weld_fuzzy(use_ransac);

      double weight_c = fuzzy_data(0);
      double weight_ang = fuzzy_data(1);
      double weight_w = fuzzy_data(2);

      // weight_c = 1;
      if(abs(lrs_ang(0)<=0.01)){weight_ang = 1;}
      
      // if(p_verb){
      //   cout << "FUZZY REPORT: [" << weight_c << ", " << weight_ang << "]" << endl;
      //   if(use_ransac){
      //     cout << "ANG PC RANSAC: " << pc_ang_r.tail(3).mean() << ", ANG LRS: " << lrs_ang(0) << endl;
      //     cout << "Y PC RANSAC: " << pc_y_r.tail(3).mean() << ", Y LRS: " << lrs_y(0) << endl;
      //   }else{
      //     cout << "ANG PC: " << pc_ang.tail(3).mean() << ", ANG LRS: " << lrs_ang(0) << endl;
      //     cout << "Y PC: " << pc_y.tail(3).mean() << ", Y LRS: " << lrs_y(0) << endl;
      //   }
      // }

      if(use_ransac){
        final_ang = pc_ang_r.tail(3).mean()*weight_ang+lrs_ang(0)*(1-weight_ang);
        final_y = pc_y_r.tail(3).mean()*weight_c+lrs_y(0)*(1-weight_c);
        final_x = -0.06;
        final_w = pc_w.tail(3).mean()*weight_w+lrs_w(0)*(1-weight_w);
      }else{
        final_ang = pc_ang.tail(3).mean()*weight_ang+lrs_ang(0)*(1-weight_ang);
        final_y = pc_y.tail(3).mean()*weight_c+lrs_y(0)*(1-weight_c);
        final_x = -0.06;
        final_w = pc_w.tail(3).mean()*weight_w+lrs_w(0)*(1-weight_w);
      }
      time3 = ros::Time::now();
      
      // pc_y_r_fixed = p_width/2-(line_r.slope*0.06+line_r.intercept)*p_map_resolution;
      // pc_y_fixed = (p_width/2) - meanY*p_map_resolution - beta*((p_length/2) - meanX*p_map_resolution + 0.06);
      
      // float alfa_f = final_y - final_ang * final_x;

      Line line_f;
      line_f.slope = final_ang;
      line_f.intercept = final_y - final_ang * final_x;
      if(p_smooth_fuzzy)
      {
        smoother.update(line_f, ros::Time::now());
        line_f = smoother.getLinearSmoothedLine(0.35);
      }

      // definindo pontos da linha identificada
      Point2D startPoint_fz, endPoint_fz;

      startPoint_fz.x = p_length/2; // Assuming line starts from the southern edge of the grid
      startPoint_fz.y = line_f.intercept + line_f.slope * startPoint_fz.x;

      endPoint_fz.x = -p_length/2; // Assuming line ends at the northern edge of the grid
      endPoint_fz.y = line_f.intercept + line_f.slope * endPoint_fz.x;

      // if(p_verb){
        // cout << "Fuzzy inputs" << endl << "Ang - LRS: " << lrs_ang(0) << ", PC: " << pc_ang.tail(3).mean() << endl << "Center - LRS:" << lrs_y(0) << ", PC: " << pc_y.tail(3).mean() << endl << "Width - LRS: " << lrs_w(0) << ", PC: " << pc_w.tail(3).mean() << endl;
        // cout << "Fuzzy data - ang: " << final_ang << ", y: " << final_y << ", x: " << final_x << ", w: " << final_w << endl;

        // cout << "----------------------- FUZZY LINE -----------------------" << endl;
        // cout << "Start point FUZZY: " << startPoint_fz.x <<" x, " << startPoint_fz.y << " y." << endl;
        // cout << "End point FUZZY: " << endPoint_fz.x <<" x, " << endPoint_fz.y << " y." << endl;
      // }

      // PRINT DADOS FUZZY -- 0
      cout << "[0 " << startPoint_fz.x << " " << startPoint_fz.y << " " << endPoint_fz.x << " " << endPoint_fz.y << " " << final_w << " " << line_f.slope << " " << line_f.intercept <<  "];" << endl;
        
      visualization_msgs::Marker line_strip_fuzzy;
      line_strip_fuzzy = marker_start_end(startPoint_fz, endPoint_fz, 0, 0, 1);
      fuzzy_marker_pub.publish(line_strip_fuzzy);

      // EXTRA FUZZY PARA TESTE (PODE COMENTAR PARA USO FINAL)

      Vector3f fuzzy_data_rg = weld_fuzzy(false);
      Vector3f fuzzy_data_rs = weld_fuzzy(true);
      if(abs(lrs_ang(0)<=0.01)){fuzzy_data_rg(1) = 1; fuzzy_data_rs(1) = 1;}


      float final_ang_rg = pc_ang.tail(3).mean()*fuzzy_data_rg(1)+lrs_ang(0)*(1-fuzzy_data_rg(1));
      float final_y_rg = pc_y.tail(3).mean()*fuzzy_data_rg(0)+lrs_y(0)*(1-fuzzy_data_rg(0));
      float final_x_rg = -0.06;
      float final_w_rg = pc_w.tail(3).mean()*fuzzy_data_rg(2)+lrs_w(0)*(1-fuzzy_data_rg(2));

      float final_ang_rs = pc_ang_r.tail(3).mean()*fuzzy_data_rs(1)+lrs_ang(0)*(1-fuzzy_data_rs(1));
      float final_y_rs = pc_y_r.tail(3).mean()*fuzzy_data_rs(0)+lrs_y(0)*(1-fuzzy_data_rs(0));
      float final_x_rs = -0.06;
      float final_w_rs = pc_w.tail(3).mean()*fuzzy_data_rs(2)+lrs_w(0)*(1-fuzzy_data_rs(2));

      Line line_f_rg;
      line_f_rg.slope = final_ang_rg;
      line_f_rg.intercept = final_y_rg - final_ang_rg * final_x_rg;

      Line line_f_rs;
      line_f_rs.slope = final_ang_rs;
      line_f_rs.intercept = final_y_rs - final_ang_rs * final_x_rs;

      // definindo pontos da linha identificada
      Point2D startPoint_fzrg, endPoint_fzrg;
      Point2D startPoint_fzrs, endPoint_fzrs;

      //// PRINT DADOS FUZZY RG -- 8

      startPoint_fzrg.x = p_length/2; // Assuming line starts from the southern edge of the grid  
      startPoint_fzrg.y = line_f_rg.intercept + line_f_rg.slope * startPoint_fzrg.x;
      endPoint_fzrg.x = -p_length/2; // Assuming line ends at the northern edge of the grid
      endPoint_fzrg.y = line_f_rg.intercept + line_f_rg.slope * endPoint_fzrg.x;

      cout << "[8 " << startPoint_fzrg.x << " " << startPoint_fzrg.y << " " << endPoint_fzrg.x << " " << endPoint_fzrg.y << " " << final_w_rg << " " << line_f_rg.slope << " " << line_f_rg.intercept <<  "];" << endl;

      //// PRINT DADOS FUZZY RS -- 9

      startPoint_fzrs.x = p_length/2; // Assuming line starts from the southern edge of the grid  
      startPoint_fzrs.y = line_f_rs.intercept + line_f_rs.slope * startPoint_fzrs.x;
      endPoint_fzrs.x = -p_length/2; // Assuming line ends at the northern edge of the grid
      endPoint_fzrs.y = line_f_rs.intercept + line_f_rs.slope * endPoint_fzrs.x;
      
      cout << "[9 " << startPoint_fzrs.x << " " << startPoint_fzrs.y << " " << endPoint_fzrs.x << " " << endPoint_fzrs.y << " " << final_w_rs << " " << line_f_rs.slope << " " << line_f_rs.intercept <<  "];" << endl;

      // MARKERS PARA OS DOIS FUZZY
      visualization_msgs::Marker line_strip_fzrg, line_strip_fzrs;
      line_strip_fzrg = marker_start_end(startPoint_fzrg, endPoint_fzrg, 0, 1, 1);
      line_strip_fzrs = marker_start_end(startPoint_fzrs, endPoint_fzrs, 1, 0, 1);
      marker_fzrg_pub.publish(line_strip_fzrg);
      marker_fzrs_pub.publish(line_strip_fzrs);


      // MARKER TESTE --- LIGA CENTRO PC E LRS
      // definindo pontos da linha
      Point2D startPoint_t, endPoint_t;
      // startPoint_t.x = (p_length/2); startPoint_t.y = -(p_width/2)+0.05*(p_width/2);
      startPoint_t.x = -0.06; startPoint_t.y = lrs_y(0);
      if(p_verb)cout << "CENTRO LRS: " << lrs_y(0) << "; CENTRO PC: " << pc_y(0) << endl;
      // endPoint_t.x = (p_length/2); endPoint_t.y = (p_width/2);
      endPoint_t.x = -0.06; endPoint_t.y = pc_y(0);
      visualization_msgs::Marker line_strip_teste;
      line_strip_teste = marker_start_end(startPoint_t, endPoint_t, 1, 0.5, 0);
      teste_marker_pub.publish(line_strip_teste);

      // debug(1,int(p_width/(2*p_map_resolution)))=1; - lateral <-->
      // debug(int(p_length/(2*p_map_resolution)),1)=1; - longitudinal V--/\ 
      // debug(2,10)=3;
      // debug(startPoint_t.x,startPoint_t.y)=3;
      // debug(endPoint_t.x,endPoint_t.y)=3; 

      // DEBUG PONTOS EXTREMOS DO LEUZE

      // debug(int(0.5+((p_length/2)+0.06)/p_map_resolution),int(0.5+((p_width/2)-0.128)/p_map_resolution))=3;
      // debug(int(0.5+((p_length/2)+0.06)/p_map_resolution),int(0.5+((p_width/2)+0.1292)/p_map_resolution))=3;
      // if(p_verb){
        // cout << "Bordas do Leuze no grid: (" << int(0.5+((p_length/2)+0.06)/p_map_resolution) << " x, " << int(0.5+((p_width/2)-0.128)/p_map_resolution) << " y); (";
        // cout << int(0.5+((p_length/2)+0.06)/p_map_resolution) << " x, " << int(0.5+((p_width/2)+0.1292)/p_map_resolution) << " y)" << endl;
        // cout << "Bordas do Leuze 3d: (" << ((p_length/2)+0.06) << " x, " << ((p_width/2)-0.128) << " y); (";
        // cout << ((p_length/2)+0.06) << " x, " << ((p_width/2)+0.1292) << " y)" << endl;
      // }


      if(p_verb) ROS_INFO_STREAM("TEMPOS >> FILTRO: " << double((time2-time1).toNSec()*1e-6) << "ms, ASSINALAR: " << double((time3-time2).toNSec()*1e-6) << "ms, LOOP: " << double((time3-time1).toNSec()*1e-6) << "ms.");

      return;
    }



    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// CALCULA EQUACAO DA LINHA ////////////////////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    Line calculate_weld_line(std::vector<Point2D> sPoints){

      // Minimos quadrados para os pontos validos de slope coletados
      int n = sPoints.size();
      float sumX = 0, sumY = 0, sumXY = 0, sumX2 = 0;

      for (const auto& point : sPoints) {
        sumX += point.x;
        sumY += point.y;
        sumXY += point.x * point.y;
        sumX2 += point.x * point.x;
      }
      
      float meanX = sumX / n;
      float meanY = sumY / n;

      // y = alfa + beta*x
      float beta = (n * sumXY - sumX * sumY) / (n * sumX2 - sumX * sumX);
      float alfa = meanY - beta * meanX;


      if(p_verb){
        // cout << "Centro do mapa: " << (p_length/2) << ", " << (p_width/2) << endl;
        // cout << "Calculating " << n << " slope points." << endl;
        // cout << "Media X e Y, Linear, Grid: " << meanX << ", " << meanY << endl;
        // cout << "Media X e Y, Linear, 3d: " << -(p_length/2)+meanX*p_map_resolution << ", " << -(p_width/2)+meanY*p_map_resolution << endl;
        cout << "Alfa e Beta, Linear: " << alfa << ", " << beta << endl;
      }

      geometry_msgs::Vector3 weld_data;
      float pc_y_fixed = 0;

      // cout << "pc_y_fixed = (p_width/2) - meanY*p_map_resolution - beta*((p_length/2) - meanX*p_map_resolution + 0.06)" << endl;
      // cout << "pc_y_fixed = " << p_width/2 << " - " << meanY << "*" << p_map_resolution << " - " << beta << "*(" << p_length/2 << " - " << meanX << "*" << p_map_resolution << " + 0.06)" << endl;
      pc_y_fixed = (p_width/2) - meanY*p_map_resolution - beta*((p_length/2) - meanX*p_map_resolution + 0.06); // CERTISSIMO
      // cout << "pc_y_fixed = " << pc_y_fixed << endl;
      // cout << "pc_y_fixed = ((p_width/2)-alfa*p_map_resolution) + beta*0.06 = " << ((p_width/2)-alfa*p_map_resolution) + beta*0.06 << endl;
      // pc_y_fixed = ((p_width/2)-alfa*p_map_resolution) + beta*0.06; // ERRADO

      

      // cout << "ARRAYS ANTES - Y:" << pc_y << ";; ANG: " << pc_ang << ";;" << endl;

      // cout << "ARRAYS DEPOIS - Y:" << pc_y << ";; ANG: " << pc_ang << ";;" << endl;

      weld_data.x = -0.06;
      weld_data.y = pc_y_fixed;
      weld_data.z = beta;
      weld_data_pub.publish(weld_data);

      Line return_line;
      return_line.slope = beta;
      return_line.intercept = alfa;

      return return_line;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// MEDIA COM NAN ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    Eigen::MatrixXf meanIgnoringNaN(
        const Eigen::MatrixXf& A,
        const Eigen::MatrixXf& B,
        const Eigen::MatrixXf& C)
    {
        assert(A.rows() == B.rows() && B.rows() == C.rows());
        assert(A.cols() == B.cols() && B.cols() == C.cols());

        Eigen::MatrixXf result = Eigen::MatrixXf::Zero(A.rows(), A.cols());

        for (int i = 0; i < A.rows(); ++i) {
            for (int j = 0; j < A.cols(); ++j) {

                if (std::isnan(A(i, j))) {
                    // Keep original NaN from A
                    result(i, j) = std::numeric_limits<float>::quiet_NaN();
                    continue;
                }

                float sum = 0.0f;
                int count = 0;

                float values[3] = { A(i, j), B(i, j), C(i, j) };
                for (int k = 0; k < 3; ++k) {
                    if (!std::isnan(values[k])) {
                        sum += values[k];
                        ++count;
                    }
                }

                if (count > 0) {
                    float mean = sum / count;
                    if (std::isinf(mean)) {
                        result(i, j) = std::numeric_limits<float>::quiet_NaN();
                    } else {
                        result(i, j) = mean;
                    }
                } else {
                    result(i, j) = std::numeric_limits<float>::quiet_NaN();
                }
            }
        }

        return result;
    }


    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// EIGEN TO OPENCV ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    // Convert Eigen::MatrixXf to OpenCV Mat with special value tracking
    void eigenToCvSpecial(const Eigen::MatrixXf& eigenMat,
                        cv::Mat& cvOut,          // Output: normalized [0,255] (CV_8UC1)
                        cv::Mat& specialMask,    // Output: 0=normal, 1=INF, 2=NaN (CV_8UC1)
                        float threshold = 0.5f) {
        cvOut.create(eigenMat.rows(), eigenMat.cols(), CV_8UC1);
        specialMask.create(eigenMat.rows(), eigenMat.cols(), CV_8UC1);

        for (int i = 0; i < eigenMat.rows(); ++i) {
            for (int j = 0; j < eigenMat.cols(); ++j) {
                float val = eigenMat(i, j);
                if (std::isinf(val)) {
                    cvOut.at<uchar>(i, j) = 0;
                    specialMask.at<uchar>(i, j) = 1;  // Mark INF
                } else if (std::isnan(val)) {
                    cvOut.at<uchar>(i, j) = 0;
                    specialMask.at<uchar>(i, j) = 2;  // Mark NaN
                } else {
                    cvOut.at<uchar>(i, j) = static_cast<uchar>(val * 255);
                    specialMask.at<uchar>(i, j) = 0;  // Normal value
                }
            }
        }
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// OPENCV TO EIGEN ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    // Convert back to Eigen with special values restored
    Eigen::MatrixXf cvToEigenSpecial(const cv::Mat& cvMat,
                                    const cv::Mat& specialMask) {
        Eigen::MatrixXf eigenMat(cvMat.rows, cvMat.cols);
        
        for (int i = 0; i < cvMat.rows; ++i) {
            for (int j = 0; j < cvMat.cols; ++j) {
                uchar maskVal = specialMask.at<uchar>(i, j);
                if (maskVal == 1) {
                    eigenMat(i, j) = std::numeric_limits<float>::infinity();
                } else if (maskVal == 2) {
                    eigenMat(i, j) = std::numeric_limits<float>::quiet_NaN();
                } else {
                    eigenMat(i, j) = cvMat.at<uchar>(i, j) / 255.0f;
                }
            }
        }
        return eigenMat;
    }


    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// COMPARA INLIER E SCORE DE DUAS LINHAS ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    std::pair<double, double> compareTwoLinesWithConsistency(
        const std::vector<Point2D>& points,
        const Line& line1,
        const Line& line2,
        double threshold,
        std::vector<Point2D>& currentInliers1,
        std::vector<Point2D>& currentInliers2,
        const std::vector<Point2D>& prevInliers1,
        const std::vector<Point2D>& prevInliers2,
        double weight = 0.7 // importance of inlier count vs consistency
    ) {
        // currentInliers1.clear();
        // currentInliers2.clear();

        // cout << "POINTS: ";
        // for(const auto& point : points){
        //     cout << "[" << point.x << ", " << point.y << "], ";
        // }

        // // Count current inliers using the existing function
        // int inliers1 = countInliers(points, line1.intercept, line1.slope, threshold, currentInliers1, mask);
        // int inliers2 = countInliers(points, line2.intercept, line2.slope, threshold, currentInliers2, mask);
        // cout << endl << "INL1: ";
        // for(const auto& it : currentInliers1){
        //     cout << it << " ";
        // } 
        // cout << endl << "INL2: ";
        // for(const auto& it : currentInliers2){
        //     cout << it << " ";
        // } 
        // cout << endl;

        // // Count valid (non-masked) points
        // int totalPoints = 0;
        // if (mask.empty()) {
        //     totalPoints = points.size();
        // } else {
        //     for (bool m : mask) {
        //         if (!m) totalPoints++;
        //     }
        // }
        // if (totalPoints == 0) totalPoints = 1;

        // // Consistency: check how many previous inliers are still inliers
        // int matchedPrev1 = 0;
        // for (int idx : prevInliers1) {
        //     if (std::find(currentInliers1.begin(), currentInliers1.end(), idx) != currentInliers1.end()) {
        //         matchedPrev1++;
        //     }
        // }
        // double consistency1 = prevInliers1.empty() ? 0.0 : static_cast<double>(matchedPrev1) / prevInliers1.size();

        // int matchedPrev2 = 0;
        // for (int idx : prevInliers2) {
        //     if (std::find(currentInliers2.begin(), currentInliers2.end(), idx) != currentInliers2.end()) {
        //         matchedPrev2++;
        //     }
        // }
        // double consistency2 = prevInliers2.empty() ? 0.0 : static_cast<double>(matchedPrev2) / prevInliers2.size();

        // // Inlier ratios
        // double inlierRatio1 = static_cast<double>(inliers1) / totalPoints;
        // double inlierRatio2 = static_cast<double>(inliers2) / totalPoints;

        // // Final scores
        // double score1 = weight * inlierRatio1 + (1.0 - weight) * consistency1;
        // double score2 = weight * inlierRatio2 + (1.0 - weight) * consistency2;

        // return {score1, score2};
        currentInliers1.clear();
        currentInliers2.clear();

        // Current inliers for each line
        int inliers1 = countInliers(points, line1.intercept, line1.slope, threshold, currentInliers1);
        int inliers2 = countInliers(points, line2.intercept, line2.slope, threshold, currentInliers2);

        // Total valid (unmasked) points
        int totalPoints = points.size();
        
        if (totalPoints == 0) totalPoints = 1;

        // Consistency: check how many of the previous inliers are still inliers under the current line
        std::vector<Point2D> consistencyInliers1;
        std::vector<Point2D> consistencyInliers2;

        int consistent1 = countInliers(prevInliers1, line1.intercept, line1.slope, threshold, consistencyInliers1);
        int consistent2 = countInliers(prevInliers2, line2.intercept, line2.slope, threshold, consistencyInliers2);

        double consistencyScore1 = prevInliers1.empty() ? 0.0 : static_cast<double>(consistent1) / prevInliers1.size();
        double consistencyScore2 = prevInliers2.empty() ? 0.0 : static_cast<double>(consistent2) / prevInliers2.size();

        // // Inlier ratio (current fit quality)
        // double inlierRatio1 = static_cast<double>(inliers1) / totalPoints;
        // double inlierRatio2 = static_cast<double>(inliers2) / totalPoints;

        // // Combined score
        // double score1 = weight * inlierRatio1 + (1.0 - weight) * consistencyScore1;
        // double score2 = weight * inlierRatio2 + (1.0 - weight) * consistencyScore2;

        // return {score1, score2};
        return {consistencyScore1, consistencyScore2};
    }



    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// ENCONTRAR UM SCORE PARA A LINHA ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    double computeLineModelScore(double consistency, int numInliers, int totalPoints, double stdSlope, double stdIntercept, const std::vector<double>& weights = {0.2, 0.7, 0.08, 0.02}) 
    {
        // Normalize metrics
        double normConsistency = consistency; // Already in [0,1]
        double normInliers = static_cast<double>(numInliers) / totalPoints; // [0,1]
        double normStdSlope = 1.0 / (1.0 + 10*stdSlope); // Invert (lower std = better)
        double normStdIntercept = 1.0 / (1.0 + 10*stdIntercept);

        // Apply weights
        double score = 
            weights[0] * normConsistency +
            weights[1] * normInliers +
            weights[2] * normStdSlope +
            weights[3] * normStdIntercept;

        return score;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// FILTRAR CURVAS E DESTACAR LINHAS ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    // Main function: Remove circles and enhance lines while preserving INF values
    // Eigen::MatrixXf removeCirclesAndEnhanceLines(const Eigen::MatrixXf& inputMatrix) {
    //     // Step 1: Convert to OpenCV format + INF mask
    //     cv::Mat binaryImage, infMask;
    //     eigenToCvWithInfMask(inputMatrix, binaryImage, infMask);

    //     // Step 2: Detect and remove circles using Hough Transform
    //     cv::Mat noCircles = binaryImage.clone();
    //     std::vector<cv::Vec3f> circles;
    //     int minRadius = 5;
    //     int maxRadius = std::max(binaryImage.rows, binaryImage.cols) / 4;
    //     cv::HoughCircles(binaryImage, circles, cv::HOUGH_GRADIENT,
    //                     1,              // dp
    //                     10,             // minDist
    //                     100,            // param1 (Canny edge threshold)
    //                     30,             // param2 (circle detection threshold)
    //                     minRadius,      // minRadius
    //                     maxRadius);     // maxRadius

    //     // Draw detected circles in black (remove them)
    //     for (const auto& circle : circles) {
    //         cv::Point center(cvRound(circle[0]), cvRound(circle[1]));
    //         int radius = cvRound(circle[2]);
    //         cv::circle(noCircles, center, radius, cv::Scalar(0), -1); // -1 = fill circle
    //     }

    //     // Step 3: Enhance remaining lines (morphological thinning)
    //     cv::Mat thinned;
    //     cv::ximgproc::thinning(noCircles, thinned, cv::ximgproc::THINNING_ZHANGSUEN);

    //     // Step 4: Restore INF values from the original mask
    //     Eigen::MatrixXf result = cvToEigenWithInfMask(thinned, infMask);

    //     return result;
    // }


    // Enhanced processing function
    // Eigen::MatrixXf processMatrix(const Eigen::MatrixXf& input) {
    //     // Convert to OpenCV with special value tracking
    //     cv::Mat cvMat, specialMask;
    //     eigenToCvSpecial(input, cvMat, specialMask);

    //     // Create working copy (preserve original values where special)
    //     cv::Mat workingMat;
    //     cvMat.copyTo(workingMat);
    //     workingMat.setTo(0, specialMask > 0);  // Set special areas to 0 for processing

    //     // Remove circles
    //     std::vector<cv::Vec3f> circles;
    //     cv::HoughCircles(workingMat, circles, cv::HOUGH_GRADIENT, 1, 10, 100, 30, 5, 50);
    //     for (const auto& circle : circles) {
    //         cv::Point center(cvRound(circle[0]), cvRound(circle[1]));
    //         int radius = cvRound(circle[2]);
    //         cv::circle(workingMat, center, radius, 0, -1);
    //     }

    //     // Line enhancement
    //     cv::Mat thinned;
    //     cv::ximgproc::thinning(workingMat, thinned, cv::ximgproc::THINNING_ZHANGSUEN);

    //     // Restore special values
    //     cvMat.setTo(0, specialMask > 0);  // Clear special areas
    //     thinned.copyTo(cvMat, specialMask == 0);  // Copy processed areas

    //     return cvToEigenSpecial(cvMat, specialMask);
    // }

    Eigen::MatrixXf processMatrix(const Eigen::MatrixXf& input) {
        // Convert Eigen to OpenCV and create NaN mask
        cv::Mat cvMat(input.rows(), input.cols(), CV_32F);
        cv::Mat nanMask(input.rows(), input.cols(), CV_8U);

        for (int r = 0; r < input.rows(); ++r) {
            for (int c = 0; c < input.cols(); ++c) {
                float val = input(r, c);
                if (std::isnan(val)) {
                    cvMat.at<float>(r, c) = 0.0f;  // Replace NaN with 0 for processing
                    nanMask.at<uchar>(r, c) = 1;   // Mark NaN cells
                } else {
                    cvMat.at<float>(r, c) = val;
                    nanMask.at<uchar>(r, c) = 0;
                }
            }
        }

        // Normalize steepness to [0, 255] for circle detection and thinning
        double minVal, maxVal;
        cv::minMaxLoc(cvMat, &minVal, &maxVal, nullptr, nullptr, nanMask == 0);
        cv::Mat normalized;
        cvMat.convertTo(normalized, CV_8U, 255.0 / (M_PI / 2));  // Scale 0..π/4 → 0..255

        // Remove circles
        std::vector<cv::Vec3f> circles;
        cv::HoughCircles(normalized, circles, cv::HOUGH_GRADIENT, 1, 10, 100, 30, 5, 50);
        for (const auto& circle : circles) {
            cv::Point center(cvRound(circle[0]), cvRound(circle[1]));
            int radius = cvRound(circle[2]);
            cv::circle(normalized, center, radius, cv::Scalar(0), -1);
        }

        // Binarize for thinning
        cv::Mat binary;
        cv::threshold(normalized, binary, 10, 255, cv::THRESH_BINARY);

        // Line enhancement: thinning
        cv::Mat thinned;
        cv::ximgproc::thinning(binary, thinned, cv::ximgproc::THINNING_ZHANGSUEN);

        // Convert back to floating point steepness: set thinned lines to mid steepness, 0 elsewhere
        cv::Mat resultFloat(cvMat.size(), CV_32F, cv::Scalar(0));
        resultFloat.setTo((float)(M_PI / 4), thinned);  // Example: mid steepness

        // Restore NaN values
        for (int r = 0; r < resultFloat.rows; ++r) {
            for (int c = 0; c < resultFloat.cols; ++c) {
                if (nanMask.at<uchar>(r, c)) {
                    resultFloat.at<float>(r, c) = std::numeric_limits<float>::quiet_NaN();
                }
            }
        }

        // Convert back to Eigen
        Eigen::MatrixXf output(input.rows(), input.cols());
        for (int r = 0; r < input.rows(); ++r) {
            for (int c = 0; c < input.cols(); ++c) {
                output(r, c) = resultFloat.at<float>(r, c);
            }
        }

        return output;
    }


    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// FILTRAR CELULAS DE BORDA - OVERLOADED ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    std::vector<Point2D> filterPointsByNeighborhood(const std::vector<Point2D>& points, const Eigen::MatrixXf& matrix, int distance) 
    {
        std::vector<Point2D> filteredPoints;
        const int rows = matrix.rows();
        const int cols = matrix.cols();

        for (const auto& point : points) {
            // Convert float coordinates to integer indices
            const int x = static_cast<int>(point.x);
            const int y = static_cast<int>(point.y);

            // Skip if point is outside matrix bounds
            if (x < 0 || x >= rows || y < 0 || y >= cols) {
                continue;
            }

            bool hasInvalidNeighbor = false;

            // Check neighborhood
            for (int i = -distance; i <= distance && !hasInvalidNeighbor; ++i) {
                for (int j = -distance; j <= distance && !hasInvalidNeighbor; ++j) {
                    const int nx = x + i;
                    const int ny = y + j;

                    // Check bounds
                    if (nx >= 0 && nx < rows && ny >= 0 && ny < cols) {
                        const float val = matrix(nx, ny);
                        if (std::isnan(val) || std::isinf(val)) {
                            hasInvalidNeighbor = true;
                        }
                    }
                }
            }

            // Keep point only if neighborhood is valid
            if (!hasInvalidNeighbor) {
                filteredPoints.push_back(point);
            }
        }

        return filteredPoints;
    }

    // OVERLOAD
    std::vector<Eigen::Vector3f> filterPointsByNeighborhood(const std::vector<Eigen::Vector3f>& points, const Eigen::MatrixXf& matrix, int distance) 
    {
        std::vector<Eigen::Vector3f> filteredPoints;
        const int rows = matrix.rows();
        const int cols = matrix.cols();

        for (const auto& point : points) {
            const int x = static_cast<int>(point.x());
            const int y = static_cast<int>(point.y());

            if (x < 0 || x >= rows || y < 0 || y >= cols) {
                continue;
            }

            bool hasInvalidNeighbor = false;

            for (int i = -distance; i <= distance && !hasInvalidNeighbor; ++i) {
                for (int j = -distance; j <= distance && !hasInvalidNeighbor; ++j) {
                    const int nx = x + i;
                    const int ny = y + j;

                    if (nx >= 0 && nx < rows && ny >= 0 && ny < cols) {
                        const float val = matrix(nx, ny);
                        if (std::isnan(val) || std::isinf(val)) {
                            hasInvalidNeighbor = true;
                        }
                    }
                }
            }

            if (!hasInvalidNeighbor) {
                filteredPoints.push_back(point);  // Preserves all three coordinates
            }
        }

        return filteredPoints;
    }


    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// INICIALIZA MARKER DE LINHA ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    visualization_msgs::Marker marker_start_end(Point2D startPoint, Point2D endPoint, float r, float g, float b){
      

      visualization_msgs::Marker ls;
      geometry_msgs::Point p;

      ls.header.frame_id = "/weld_map";
      ls.header.stamp = ros::Time::now();
      ls.action = visualization_msgs::Marker::ADD;
      ls.pose.orientation.w = 1.0;
      ls.id = 0;
      ls.type = visualization_msgs::Marker::LINE_STRIP;
      ls.scale.x = 0.01;
      ls.color.a = 1.0; 
      ls.color.r = r;
      ls.color.g = g;
      ls.color.b = b;

      p.z = meanZ+0.005;
      p.x = startPoint.x;
      p.y = startPoint.y;
      ls.points.push_back(p);
      p.x = endPoint.x;
      p.y = endPoint.y;
      ls.points.push_back(p);

      return ls;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// INICIALIZA MARKER ESFERA ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    visualization_msgs::Marker marker_sphere(Point2D point, float r, float g, float b)
    {
      visualization_msgs::Marker sphere;
      
      sphere.header.frame_id = "/weld_map";
      sphere.header.stamp = ros::Time::now();
      sphere.action = visualization_msgs::Marker::ADD;
      sphere.pose.orientation.w = 1.0;
      sphere.id = 0;
      sphere.type = visualization_msgs::Marker::SPHERE;
      
      sphere.scale.x = 0.015; // sphere diameter in X
      sphere.scale.y = 0.015; // sphere diameter in Y
      sphere.scale.z = 0.015; // sphere diameter in Z
      
      sphere.color.a = 1.0;
      sphere.color.r = r;
      sphere.color.g = g;
      sphere.color.b = b;

      sphere.pose.position.x = point.x;
      sphere.pose.position.y = point.y;
      sphere.pose.position.z = meanZ + 0.005;

      return sphere;
    }


    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// CHECA SE PARALELO ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    bool areLinesParallel(const cv::Vec2f& line1, const cv::Vec2f& line2, float angleTolerance = 0.01) {
      return std::abs(line1[1] - line2[1]) < angleTolerance;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// CHECA DISTANCIA ENTRE LINHAS ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    float distanceBetweenParallelLines(const cv::Vec2f& line1, const cv::Vec2f& line2) {
      return std::abs(line1[0] - line2[0]);
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// DISTANCIA ENTRE DOIS PONTOS ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    double distance(const Point2D& p1, const Point2D& p2) {
        return sqrt(pow(p1.x - p2.x, 2) + pow(p1.y - p2.y, 2));
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// ALFA E BETA A PARTIR DE DOIS PONTOS ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    pair<double, double> fitLine(const Point2D& p1, const Point2D& p2) {
        double beta = (p2.y - p1.y) / (p2.x - p1.x);
        double alpha = p1.y - beta * p1.x;
        return {alpha, beta};
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// CONTAR INLIERS DE POTENCIAL LINHA ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    int countInliers(const std::vector<Point2D>& points, double alpha, double beta, double threshold, std::vector<Point2D>& inliers, const std::vector<bool>& mask = {}) {
    //     int inliers = 0;
    //     bool use_mask = false;
    //     // if(p_verb) cout << "Points size inliers: " << points.size() << endl;
    //     if (mask.size() > 1) use_mask = true;
    //     for (int i = 0; i < points.size(); ++i) {
    //          if (use_mask) {if (mask[i]) continue;} // Skip already masked points

    //         double y_est = alpha + beta * points[i].x;
    //         if (abs(points[i].y - y_est) <= threshold/p_map_resolution) { // O limiar de distância da linha identificada por RANSAC e pego em relação ao grid, e nao cartesiano
    //             inliers++;
    //             inliersIdx.push_back(i); // Store the index of inliers
    //         }
    //     }
    //     return inliers;
    // }
    
        int count = 0;
        bool use_mask = (mask.size() > 1);

        for (size_t i = 0; i < points.size(); ++i) {
            if (use_mask && mask[i]) continue; // Skip masked points

            double y_est = alpha + beta * points[i].x;
            if (std::abs(points[i].y - y_est) <= threshold / p_map_resolution) {
                inliers.push_back(points[i]);
                count++;
            }
        }

        return count;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// RANSAC ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    Line ransac_line(std::vector<Point2D> points, std::vector<bool>& mask, int iterations, double threshold, int min_inliers, std::vector<Point2D>& best_inliers_idx) {
        int n = points.size();
        int best_inliers = 0;
        pair<double, double> best_model = {0, 0};

        if(n>1){        // Check if there's at least two points
          srand(time(0));  // Seed for random number generation

          for (int i = 0; i < iterations; ++i) {
              // Randomly select two distinct points
              int idx1 = rand() % n;

              int idx2;
              do {
                  idx2 = rand() % n;
              } while (idx1 == idx2 || mask[idx1] || mask[idx2]); // Skip already masked points
              // cout << "TWO POINTS SELECTED: " << idx1 << ", " << idx2 << endl;

              // Fit a line using these two points
              pair<double, double> auxab = fitLine(points[idx1], points[idx2]);
              float alpha = auxab.first;
              float beta = auxab.second;

              // Count how many points are inliers to this model
              std::vector<Point2D> inliersIdx;  // Temporary storage for inliers
              int inliers = countInliers(points, alpha, beta, threshold, inliersIdx, mask);

              // Update the best model if we found a better one
              if (inliers > best_inliers && inliers >= min_inliers) {
                  best_inliers = inliers;
                  best_model = {alpha, beta};
                  best_inliers_idx = inliersIdx; // Save the best inliers
              }
              // cout << i << ", ";
          }
          // if(p_verb){
            // cout << "Best RANSAC line inliers: " << best_inliers << endl;
            // cout << "Best RANSAC line alfa and beta: " << best_model.first << ", " << best_model.second << endl;
          // }
          int which = 0;
          int bestest_inliers = best_inliers;
          std::vector<Point2D> inliersIdx_pos;  // Temporary storage for inliers
          std::vector<Point2D> inliersIdx_neg;  // Temporary storage for inliers
          std::vector<Point2D> inliersIdx_xp;  // Temporary storage for inliers
          std::vector<Point2D> inliersIdx_xn;  // Temporary storage for inliers
          int inliers_pos = countInliers(points, best_model.first+threshold/p_map_resolution, best_model.second, 1.5*threshold, inliersIdx_pos);
          if(bestest_inliers<=inliers_pos) {which = 1; best_inliers = inliers_pos;}
          int inliers_neg = countInliers(points, best_model.first-threshold/p_map_resolution, best_model.second, 1.5*threshold, inliersIdx_neg);
          if(bestest_inliers<=inliers_neg) {which = 2; best_inliers = inliers_neg;}
          int inliers_xp = countInliers(points, best_model.first, best_model.second+2*threshold/p_length, 1.5*threshold, inliersIdx_xp);
          if(bestest_inliers<=inliers_xp) {which = 3; best_inliers = inliers_xp;}
          int inliers_xn = countInliers(points, best_model.first, best_model.second-2*threshold/p_length, 1.5*threshold, inliersIdx_xn);
          if(bestest_inliers<=inliers_xn) {which = 4; best_inliers = inliers_xn;}
          switch(which){
            case 0:
              break;
            case 1:
              best_model.first = best_model.first+threshold/p_map_resolution;
              break;
            case 2:
              best_model.first = best_model.first-threshold/p_map_resolution;
              break;
            case 3:
              best_model.second = best_model.second+2*threshold/p_length;
              break;
            case 4:
              best_model.second = best_model.second-2*threshold/p_length;
              break;
          }
          // if(p_verb) cout << "Best RANSAC line inliers: " << best_inliers << "; Linear +:" << inliers_pos << "; Linear -:" << inliers_neg << ", Ang +: " << inliers_xp << ", Ang -: " << inliers_xn << endl;

          // Mask the inliers so they won't be used in the next round
        //   for (Point2D idx : best_inliers_idx) {
        //       mask[idx] = true;
        //   }
        }

        Line return_line;
        return_line.slope = best_model.second;
        return_line.intercept = best_model.first;
        return return_line;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// BEST FIT RANSAC DE DUAS LINHAS ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    pair<Line, Line> findTwoBestFitLines(std::vector<Point2D> points, int iterations, double distance_threshold, int min_inliers) {
        std::vector<bool> mask(points.size(), false);  // To mark points already used as inliers

        if(p_verb) cout << "ENTREI EM FIND TWO" << endl;

        std::vector<Point2D> inliers_idx1;
        Line line1 = ransac_line(points, mask, iterations, distance_threshold, min_inliers, inliers_idx1);

        if(p_verb) cout << "INDO PRO SEGUNDO RANSAC" << endl;

        std::vector<Point2D> inliers_idx2;
        Line line2 = ransac_line(points, mask, iterations, distance_threshold, min_inliers, inliers_idx2);

        if(p_verb) cout << "ACABARAM OS DOIS RANSAC" << endl;

        return {line1, line2};
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// DISTANCIA ENTRE LINHA E PONTO ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    float calculateDistance(const Point2D& point, const Line& line) {
      // Distance from point to line y = mx + b is |mx - y + b| / sqrt(m^2 + 1)
      // if(p_verb) cout << "CalcDist x,y,slp,ixpt:" << point.x << ", " << point.y << ", " << line.slope << ", " << line.intercept << endl;
      return std::abs(line.slope * point.x - point.y + line.intercept) / std::sqrt(line.slope * line.slope + 1);
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// REGRESSAO LINEAR COM PESO DE DISTANCIA EM RELACAO A ULTIMA LINHA ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    Line weightedLinearRegression(const std::vector<Vector3f> points) {
        float sumW = 0, sumWX = 0, sumWY = 0, sumWXY = 0, sumWX2 = 0;

        for (const auto& p : points) {
            float weight = p.z();
            float x = p.x();
            float y = p.y();

            sumW += weight;
            sumWX += weight * x;
            sumWY += weight * y;
            sumWXY += weight * x * y;
            sumWX2 += weight * x * x;
        }

        float slope = (sumW * sumWXY - sumWX * sumWY) / (sumW * sumWX2 - sumWX * sumWX);
        float intercept = (sumWY - slope * sumWX) / sumW;
        // if(p_verb){
          // cout << "CONTA DO SLOPE WEIGHTED:" << endl << "(" << sumW << "*" << sumWXY << " - " << sumWX << "*" << sumWY << ") / (" << sumW << "*" << sumWX2 << " - " << sumWX << "*" << sumWX << ")" << endl;
          // cout << "CONTA DO INTERCEPT WEIGHTED:" << endl << "(" << sumWY << " - " << slope << "*" << sumWX << ") / (" << sumW << ")" << endl;
        // }
        return {slope, intercept};
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// CONTAR PONTOS COM PESO DE DISTANCIA EM RELACAO A ULTIMA LINHA ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    Line updateRegression(const Eigen::MatrixXf& matrix, const Line& previousLine, float deadZone) {
        std::vector<Eigen::Vector3f> points;
        int rows = matrix.rows();
        int cols = matrix.cols();

        // Identify '1' cells and calculate weights based on distance to previous line
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                if (matrix(i, j) == 1.0f) { // Only consider cells with value '1'
                    Point2D point;
                    point.x = j;
                    point.y = i; // (x, y) coordinates
                    float distance = calculateDistance(point, previousLine);
                    float weight = (distance > deadZone)
                                   ? 1.0f / (1.0f + (distance - deadZone)) // Diminished weight for distant points
                                   : 1.0f;                                   // Constant weight inside dead zone

                    // float weight = 1.0f / (1.0f + distance);  // Higher weight for closer points
                    points.push_back(Eigen::Vector3f(j, i, weight)); // Store (x, y, weight)
                }
            }
        }

        // Perform weighted linear regression with updated weights
        return weightedLinearRegression(points);
    }


    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// DISTANCIA MEDIA DE PONTOS PARA CADA LADO DA LINHA ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    std::pair<double, double> meanWeightedDistances(double slope, double intercept, const std::vector<Point2D>& points) {
        double leftSum = 0.0, rightSum = 0.0;
        double leftWeightSum = 0.0, rightWeightSum = 0.0;
        
        for (const auto& p : points) {
            double dist = std::abs(slope * p.x - p.y + intercept) / std::sqrt(slope * slope + 1);
            if(dist<3*p_weld_width_expected/p_map_resolution){
                double weight = std::exp(-dist / (p_weld_width_expected/p_map_resolution)); // Weight decreases with distance
                
                // Determine which side of the line the point is on
                double side = p.y - (slope * p.x + intercept);
                
                if (side < 0) { // Left side
                    leftSum += dist * weight;
                    leftWeightSum += weight;
                } else { // Right side
                    rightSum += dist * weight;
                    rightWeightSum += weight;
                }
            }
        }

        double leftMean = (leftWeightSum > 0) ? leftSum / leftWeightSum : 0.0;
        double rightMean = (rightWeightSum > 0) ? rightSum / rightWeightSum : 0.0;
        
        return {leftMean, rightMean};
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// DETECTA VALES (DITCH) ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    // std::vector<std::pair<cv::Point, cv::Point>> detectDitch_w(const cv::Mat& matrix, float expectedWidth, float widthTolerance = 0.01) {

    //   // Ensure the matrix is in the correct format (CV_8UC1)
    //   cv::Mat binaryImage;
    //   matrix.convertTo(binaryImage, CV_8UC1, 255);

    //   // Use the Hough Line Transform to detect lines
    //   std::vector<cv::Vec2f> lines;
    //   cv::HoughLines(binaryImage, lines, 1, CV_PI / 180, 50);

    //   // Container for the detected line segments
    //   std::vector<std::pair<cv::Point, cv::Point>> ditchLines;

    //   // Identify parallel lines with the expected distance
    //   for (size_t i = 0; i < lines.size(); ++i) {
    //       for (size_t j = i + 1; j < lines.size(); ++j) {
    //           if (areLinesParallel(lines[i], lines[j])) {
    //               float l_distance = distanceBetweenParallelLines(lines[i], lines[j]);
    //               if (std::abs(l_distance - expectedWidth) <= widthTolerance) {
    //                   // Convert from polar to Cartesian coordinates
    //                   float rho1 = lines[i][0], theta1 = lines[i][1];
    //                   float rho2 = lines[j][0], theta2 = lines[j][1];

    //                   cv::Point pt1a, pt1b, pt2a, pt2b;
    //                   pt1a.x = cvRound(rho1 * cos(theta1) - 1000 * sin(theta1));
    //                   pt1a.y = cvRound(rho1 * sin(theta1) + 1000 * cos(theta1));
    //                   pt1b.x = cvRound(rho1 * cos(theta1) + 1000 * sin(theta1));
    //                   pt1b.y = cvRound(rho1 * sin(theta1) - 1000 * cos(theta1));

    //                   pt2a.x = cvRound(rho2 * cos(theta2) - 1000 * sin(theta2));
    //                   pt2a.y = cvRound(rho2 * sin(theta2) + 1000 * cos(theta2));
    //                   pt2b.x = cvRound(rho2 * cos(theta2) + 1000 * sin(theta2));
    //                   pt2b.y = cvRound(rho2 * sin(theta2) - 1000 * cos(theta2));

    //                   ditchLines.push_back(std::make_pair(pt1a, pt1b));
    //                   ditchLines.push_back(std::make_pair(pt2a, pt2b));
    //               }
    //           }
    //       }
    //   }

    //   return ditchLines;
    // }




    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// DEPTH IMAGE CALLBACK ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    void imageCb(const sensor_msgs::ImageConstPtr& msg)
    {
      if (detectBagLoop(msg->header.stamp)) {
        ROS_WARN("Bag loop! Current time: %f, Previous time: %f", msg->header.stamp.toSec(), last_msg_stamp.toSec());
      }
      sensor_msgs::Image aux;
      // interpretar layers do mapa como matriz
      MatrixXf& wmapdata = wmap["elevation"];

      aux = sensor_msgs::Image(*msg);
      aux.encoding = "mono16";

      cv_bridge::CvImagePtr cv_ptr0, cv_ptr1, cv_ptr2;
      cv::Mat grid_img;
      // cv::Rect imgROI;
      try
      {
        // cv_ptr0 = cv_bridge::toCvCopy(aux, sensor_msgs::image_encodings::MONO16);
        cv_ptr1 = cv_bridge::toCvCopy(aux, sensor_msgs::image_encodings::TYPE_16UC1);
        // cv_ptr2 = cv_bridge::toCvCopy(aux, sensor_msgs::image_encodings::TYPE_32FC1);

        // if(p_verb) cout << "Image encoding: " << cv_ptr1->encoding << endl;
      }
      catch (cv_bridge::Exception& e)
      {
        ROS_ERROR("cv_bridge exception: %s", e.what());
        return;
      }

      if(p_cv_window){
        // cv::imshow(OPENCV_WINDOW_1, cv_ptr0->image);
        cv::imshow(OPENCV_WINDOW_2, cv_ptr1->image);
        // cv::imshow(OPENCV_WINDOW_3, cv_ptr2->image);
        cv::waitKey(3);
      }

      cv::Mat d_img =  cv_ptr1->image;
      double min = 0;
      double max = 1000;
      cv::Mat img_8u;
      
      cv::Mat(cv_ptr1->image-min).convertTo(img_8u, CV_8UC1, 255. / (max - min));
      cv::cvtColor(img_8u, d_img, CV_GRAY2RGB);
      // if(p_verb) cout << "Encodings: " << type2str(d_img.type()) << " and " << type2str(img_8u.type()) << endl; 

      // Update GUI Window
      if(p_cv_window){
        cv::imshow(OPENCV_WINDOW_5, d_img);
        // cv::imshow(OPENCV_WINDOW_6, img_8u);
        cv::waitKey(3);
      }

      // // OTSU
      // cv::Mat img_otsu;
      // if(counter>900){counter = 0;}
      // cout << "Counter: " << counter << endl;
      // cv::threshold(img_8u, img_otsu, counter, 1000, CV_THRESH_BINARY | CV_THRESH_OTSU);
      // counter = counter + 2;

      // // OTSU E DEPOIS CANNY EDGE?

      // // // Update GUI Window
      // if(p_cv_window){
      //   cv::imshow(OPENCV_WINDOW_7, img_otsu);
      //   cv::waitKey(3);
      // }

      cv::Mat agt;
      // if(counter > 15 || counter < 3){counter = 3;}
      // if(counter > 45){counter = -45;}
      // cout << "Counter: " << counter << endl;
      cv::adaptiveThreshold(img_8u, agt, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY, 7, 2);
      // counter = counter + 1;
      if(p_cv_window){
        cv::imshow(OPENCV_WINDOW_8, agt);
        cv::waitKey(3);
      }

      

      // ARMAZENA IMAGEM NOVA NO VETOR DE ULTIMAS IMAGENS
      imgs.push_back(img_8u);
      // MEDIAN TA DANDO ERRO DE OBJETO NAO REFERENCIADO
      // cv::Mat res = median_imgs();
      // cout << "Cols: " << res.cols << ", Size: " << res.size() << endl;
      // cout << "Cols original: " << img_8u.cols << ", Size: " << img_8u.size() << endl;
      // if(p_cv_window){
        // cv::imshow(OPENCV_WINDOW_9, res);
        // cv::waitKey(3);
      // }


      //TRABALHA NA IMAGEM E JOGA NO GRID_MAP
      // cout << "img - x: " << cv_ptr0->image.cols << ", y: " << cv_ptr0->image.rows << endl;
      // cout << "grid - x: " << wmapdata.cols() << ", y: " << wmapdata.rows() << endl;

      // TESTE
      // wmapdata(1,3)=1;      

      // GridMapRosConverter::addLayerFromImage(aux, "elevation", wmap);

      // cout << "map min: " << wmapdata.minCoeff() << ", map max:" << wmapdata.maxCoeff() << endl;
      // wmapdata.block(200,200,400,400).setConstant(100);


      // TENTATIVA DE EXTRAIR DADO DE DISTANCIA, CONVERTE PRA EIGEN
      // cv::Mat convertedDepthImg(cv_ptr1->image.size(), CV_16UC1);
      // #pragma omp parallel for
      // for (int v = 0; v < cv_ptr1->image.size().height; ++v)
      // {
      //     for (int u = 0; u < cv_ptr1->image.size().width; ++u)
      //     {
      //         convertedDepthImg.at<uint16_t>(v, u) = depth_image_proc::DepthTraits<uint16_t>::fromMeters(cv_ptr1->image.at<float>(v, u));
      //     }
      // }
      // Eigen::MatrixXf depth;
      // cv::cv2eigen(convertedDepthImg, depth);
      // cout << "EIGEN DEPTH: " << depth << endl;

      sensor_msgs::ImagePtr dnorm_msg = cv_bridge::CvImage(std_msgs::Header(), "mono8", img_8u).toImageMsg();
      sensor_msgs::ImagePtr dgauss_msg = cv_bridge::CvImage(std_msgs::Header(), "mono8", agt).toImageMsg();
      dnorm_pub_.publish(dnorm_msg);
      dgauss_pub_.publish(dgauss_msg);


    }


    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// INICIALIZA MAPAS ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    bool init_map()
    {
      // frame de referencia do mapa
      wmap.setFrameId("weld_map");
      // define tamanho do mapa
      wmap.setGeometry(Length(p_length, p_width), p_map_resolution, Position(0.0, 0.0));
      ROS_INFO("Created weld map with size %f x %f m (%i x %i cells).", wmap.getLength().x(), wmap.getLength().y(), wmap.getSize()(0), wmap.getSize()(1));
      // inicializa mapa
      wmap["elevation"].setConstant(0.0);
      return true;
    }


    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// CHECAR SE A BAG REINICIOU ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    bool detectBagLoop(const ros::Time& current_stamp) {
        if (!first_message) {
            last_msg_stamp = current_stamp;
            first_message = true;
            return false;
        }
        
        // Detect significant time reversal (500ms threshold)
        if ((current_stamp - last_msg_stamp).toSec() < -0.5) {
            last_msg_stamp = current_stamp;
            return true;
        }
        
        last_msg_stamp = current_stamp;
        return false;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// LOOP PRINCIPAL ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    void loop()
    {
      // LOOP PRINCIPAL

      // cv::Mat grid_img;
      // tf::StampedTransform transform;
      // sensor_msgs::ImagePtr AUXimg;
      // grid_map::GridMap outputMap;

      // Apply filter chain.
      if (!filterChain_.update(wmap, wmap)) {
        ROS_ERROR("Could not update the grid map filter chain!");
        return;
      }


      // define tempo do loop (pra timestamp de mensagens)
      ros::Time msg_time = ros::Time::now();
      wmap.setTimestamp(msg_time.toNSec());

      grid_map_msgs::GridMap wmap_message;
      GridMapRosConverter::toMessage(wmap, wmap_message);
      wmap_publisher.publish(wmap_message);
      if(p_verb) ROS_INFO_THROTTLE(1.0, "Weld grid map (timestamp %f) published.", wmap_message.info.header.stamp.toSec());

      // // Publish filtered output grid map.
      // grid_map_msgs::GridMap outputMessage;
      // GridMapRosConverter::toMessage(outputMap, outputMessage);
      // filter_publisher.publish(outputMessage);

      return;
    }

  private:

    MatrixXf wmapdata_1;
    MatrixXf wmapdata_2;


    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// FILTRO DE VIZINHANCA ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    MatrixXf neighboringFilter(const grid_map::GridMap& inputMap, const std::string& layer, 
                         int kernel_size, int neighbors) {
      // Get size information from input map
      const Size size = inputMap.getSize();
      const grid_map::Index startIndex = inputMap.getStartIndex();
      
      // Create output matrix initialized with NaN
      MatrixXf outputMatrix = MatrixXf::Constant(size(0), size(1), NAN);

      if ((kernel_size != 3) && (kernel_size != 5)) {
        ROS_ERROR("Invalid neighborhood kernel size chosen! Only 3 or 5 supported.");
        return outputMatrix;
      }

      // Define kernel
      MatrixXf kernel(kernel_size, kernel_size);
      const int step = kernel_size / 2;  // Radius around center
      
      if (kernel_size == 3) {
        kernel << 1, 1, 1,
                  1, 0, 1,
                  1, 1, 1;
      } else {
        kernel << 1, 1, 1, 1, 1,
                  1, 1, 1, 1, 1,
                  1, 1, 0, 1, 1,
                  1, 1, 1, 1, 1,
                  1, 1, 1, 1, 1;
      }

      int count = 0;
      
      // Iterate through all cells in the map
      for (grid_map::GridMapIterator it(inputMap); !it.isPastEnd(); ++it) {
        const grid_map::Index index(*it);
        const float value = inputMap.at(layer, index);
        
        // Skip NaN values and only process non-zero, finite cells
        if (value == 0.0 || std::isnan(value)) {
          outputMatrix(index(0) - startIndex(0), index(1) - startIndex(1)) = value;
          continue;
        }
        
        float sum = 0.0;
        int valid_neighbor_count = 0;
        
        // Check neighborhood
        for (int i = -step; i <= step; ++i) {
          for (int j = -step; j <= step; ++j) {
            // Skip center cell
            if (i == 0 && j == 0) continue;
            
            grid_map::Index neighbor_index(index(0) + i, index(1) + j);
            
            // Check if neighbor is inside map and not NaN
            if (inputMap.isValid(neighbor_index, layer)) {
              const float neighbor_value = inputMap.at(layer, neighbor_index);
              if (!std::isnan(neighbor_value)) {
                sum += neighbor_value * kernel(i + step, j + step);
                valid_neighbor_count++;
              }
            }
          }
        }
        
        // Calculate matrix position accounting for start index
        const int matrix_i = index(0) - startIndex(0);
        const int matrix_j = index(1) - startIndex(1);
        
        // Only zero out if we had enough valid neighbors and sum is below threshold
        int required_valid_neighbors = kernel_size * kernel_size - 1; // -1 for center
        if (valid_neighbor_count >= required_valid_neighbors && sum < neighbors) {
          outputMatrix(matrix_i, matrix_j) = 0.0;
          count++;
        } else {
          outputMatrix(matrix_i, matrix_j) = value;
        }
      }

      // ROS_INFO_STREAM("Filter zeroed out " << count << " cells");
      return outputMatrix;
    }
    // MatrixXf neighboringFilter(const MatrixXf& inputMatrix, int kernel_size, int neighbors) {
    //   int rows = inputMatrix.rows();
    //   int cols = inputMatrix.cols();
    //   int count = 0;
      
    //   MatrixXf outputMatrix(rows, cols);

    //   if((kernel_size!=3) && (kernel_size!=5)){cout<<"Invalid kernel size chosen!" << endl; return outputMatrix;}
      
    //   // Define the kernel matrix for checking neighbors
    //   MatrixXf kernel(kernel_size, kernel_size);
    //   int step;
    //   if(kernel_size==3){
    //     step=1;
    //     kernel << 1, 1, 1,
    //               1, 0, 1,
    //               1, 1, 1;}
    //   if(kernel_size==5){
    //     step=2;
    //     kernel << 1, 1, 1, 1, 1,
    //               1, 1, 1, 1, 1,
    //               1, 1, 0, 1, 1,
    //               1, 1, 1, 1, 1,
    //               1, 1, 1, 1, 1;}
      
    //   // cout << "RESULTS: ";
    //   // Iterate through each element of the matrix
    //   for (int i = 0; i < rows; ++i) {
    //     for (int j = 0; j < cols; ++j) {
    //       cout << inputMatrix(i,j) << " ";
    //       if(inputMatrix(i,j) != 0) {
    //         // Apply the kernel matrix to the neighborhood around the current element
    //         MatrixXf neighborhood = inputMatrix.block(std::max(0, i - step), std::max(0, j - step), kernel_size, kernel_size);
    //         MatrixXf result = neighborhood.cwiseProduct(kernel);
    //         // cout << " " << result;
            
    //         if (result.sum() < neighbors) {
    //             outputMatrix(i, j) = 0;
    //             count++;
    //         } else {
    //             outputMatrix(i, j) = inputMatrix(i, j);
    //         }
    //       }
    //     }
    //     cout << "; ";
    //   }
    //   cout << endl << "COUNT: " << count << endl;
      
    //   return outputMatrix;
    // }




    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// ACHAR DETERMINANTE ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    float det(MatrixXf A){
      unsigned int n = A.rows();
      float result = 0;
      if(n>2){
        for(int i = 0; i<n; i++){
          result = result + (2*(i & 1)-1)*A(0,i)*det(supr(A,0,i));
        }
      }else{if(n>1){result = A(0,0)*A(1,1)-A(1,0)*A(0,1);}else{result = A(0,0);}}
      return result;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// ACHAR MATRIZ SUPRIMIDA ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    Eigen::MatrixXf supr(const Eigen::MatrixXf inputmatrix, unsigned int rowToRemove, unsigned int colToRemove)
    {
      Eigen::MatrixXf M = inputmatrix;
      unsigned int numRows = M.rows()-1;
      unsigned int numCols = M.cols()-1;

      if( rowToRemove < numRows )
          M.block(rowToRemove,0,numRows-rowToRemove,numCols) = M.bottomRows(numRows-rowToRemove);
      if( colToRemove < numCols )
          M.block(0,colToRemove,numRows,numCols-colToRemove) = M.rightCols(numCols-colToRemove);

      M.conservativeResize(numRows,numCols);
      return M;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// RESOLVER SISTEMA LINEAR POR CRAMER ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    Eigen::MatrixXf cramer(const Eigen::MatrixXf btb, const Eigen::MatrixXf f)
    {
      Eigen::MatrixXf res, aux;
      res = MatrixXf::Zero(6,1);

      if((btb.rows() == btb.cols()) && (btb.rows() == f.rows())){
        for(int i = 0; i<btb.cols(); i++){
          aux = btb;
          aux.col(i) = f;
          res(i,0) = det(aux)/det(btb);
        }
      }else{cout << "Matrix size mismatch! B: " << btb.rows() << " rows, F: " << f.rows() << " rows." << endl;}
      // cout << "Det(BtB): " << det(btb) << endl;
      return res;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// CONVERSAO DE FORMATOS DE IMAGEM OPENCV PRA STRING ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    string type2str(int type) 
    {
      string r;

      uchar depth = type & CV_MAT_DEPTH_MASK;
      uchar chans = 1 + (type >> CV_CN_SHIFT);

      switch ( depth ) {
        case CV_8U:  r = "8U"; break;
        case CV_8S:  r = "8S"; break;
        case CV_16U: r = "16U"; break;
        case CV_16S: r = "16S"; break;
        case CV_32S: r = "32S"; break;
        case CV_32F: r = "32F"; break;
        case CV_64F: r = "64F"; break;
        default:     r = "User"; break;
      }

      r += "C";
      r += (chans+'0');

      return r;
    }


    ///////////////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////// MEDIAS DE IMAGENS GRAYSCALE ///////////
    ///////////////////////////////////////////////////////////////////////////////////////////////////
    cv::Mat median_imgs()
    {
      if(imgs.size()>1){
        // cv::Mat aux;
        // cv::Mat aux(imgs.at(0).size(),type2str(imgs.at(0).type()),cv::Scalar(0));
        cv::Mat aux(imgs.at(0).size(), imgs.at(0).type(), cv::Scalar(0));
        for(int i = 0; i < imgs.size(); i++)
        {
          cv::add(aux,imgs.at(i),aux);
          // aux = aux + imgs.at(i);
        }
        // divide(imgs.size(),aux,aux);
        aux = aux/imgs.size();
        return aux;
      }
    }

};

///////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////// FUNCAO MAIN ///////////
///////////////////////////////////////////////////////////////////////////////////////////////////
int main(int argc, char** argv)
{
  ros::init(argc, argv, "weld_finder");
  ros::NodeHandle nodeHandle("~");
  weld_depth WD(nodeHandle);
  // frequencia do loop caso execute mais rapido (em hertz)
  ros::Rate rate(30.0);

  while(ros::ok()){
    WD.loop();
    ros::spinOnce();
    rate.sleep();
  }
  return 0;
}