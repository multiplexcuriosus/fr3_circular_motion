#include <chrono>
#include <memory>
#include <string>
#include <vector>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include <Eigen/Geometry>
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"
#include "visualization_msgs/msg/marker.hpp"
#include "geometry_msgs/msg/point.hpp"
#include "std_srvs/srv/trigger.hpp"

// Pinocchio
#include "pinocchio/parsers/urdf.hpp"
#include "pinocchio/algorithm/kinematics.hpp"
#include "pinocchio/algorithm/frames.hpp"
#include "pinocchio/algorithm/jacobian.hpp"
#include "pinocchio/algorithm/joint-configuration.hpp"

using namespace std::chrono_literals;

class PandaCircularIK : public rclcpp::Node
{
public:
  PandaCircularIK() : Node("panda_circular_ik")
  {
    // -----------------------------
    // Parameters
    // -----------------------------
    this->declare_parameter<std::string>("robot_description", "");
    this->declare_parameter<std::string>(
      "command_topic", "/fr3_1/test_effort_controller/joint_target");
    this->declare_parameter<std::string>("joint_state_topic", "/fr3_1/joint_states");
    this->declare_parameter<std::string>("ee_frame", "fr3_hand_tcp");

    // New startup behavior
    this->declare_parameter<std::string>("startup_mode", "current_state");
    this->declare_parameter<std::vector<double>>(
        "presentation_joint_pose",
        std::vector<double>{0.0, -0.4, 0.0, -1.8, 0.0, 1.5, 0.7});
    this->declare_parameter<bool>("start_paused", true);

    this->declare_parameter<double>("radius", 0.03);
    this->declare_parameter<std::vector<double>>("center", {0.45, 0.0, 0.45}); // legacy / ignored
    this->declare_parameter<double>("omega", 0.5);                             // rad/s
    this->declare_parameter<double>("loop_hz", 50.0);

    this->declare_parameter<double>("ik_eps", 1e-4);
    this->declare_parameter<int>("ik_max_iter", 5);
    this->declare_parameter<double>("ik_damping", 1e-3);
    this->declare_parameter<double>("ik_step_scale", 0.5);
    this->declare_parameter<double>("max_delta_q_norm", 0.1);

    const std::string urdf_xml = this->get_parameter("robot_description").as_string();

    if (urdf_xml.empty())
    {
      RCLCPP_FATAL(this->get_logger(), "robot_description parameter is empty");
      throw std::runtime_error("Missing robot_description");
    }

    command_topic_ = this->get_parameter("command_topic").as_string();
    joint_state_topic_ = this->get_parameter("joint_state_topic").as_string();
    ee_frame_name_ = this->get_parameter("ee_frame").as_string();

    startup_mode_ = this->get_parameter("startup_mode").as_string();
    presentation_joint_pose_ =
        this->get_parameter("presentation_joint_pose").as_double_array();
    start_paused_ = this->get_parameter("start_paused").as_bool();

    radius_ = this->get_parameter("radius").as_double();
    omega_ = this->get_parameter("omega").as_double();
    loop_hz_ = this->get_parameter("loop_hz").as_double();

    ik_eps_ = this->get_parameter("ik_eps").as_double();
    ik_max_iter_ = this->get_parameter("ik_max_iter").as_int();
    ik_damping_ = this->get_parameter("ik_damping").as_double();
    ik_step_scale_ = this->get_parameter("ik_step_scale").as_double();
    max_delta_q_norm_ = this->get_parameter("max_delta_q_norm").as_double();

    // Keep for backward compatibility, but no longer used
    auto center_vec = this->get_parameter("center").as_double_array();
    if (center_vec.size() == 3)
    {
      center_ << center_vec[0], center_vec[1], center_vec[2];
    }
    else
    {
      center_.setZero();
    }

    if (startup_mode_ != "presentation" && startup_mode_ != "current_state")
    {
      throw std::runtime_error(
          "Parameter 'startup_mode' must be either 'presentation' or 'current_state'");
    }

    if (startup_mode_ == "presentation" && presentation_joint_pose_.size() != 7)
    {
      throw std::runtime_error("Parameter 'presentation_joint_pose' must have length 7");
    }

    // -----------------------------
    // Load URDF
    // -----------------------------
    try
    {
      RCLCPP_INFO(this->get_logger(), "Loading URDF from robot_description parameter");
      pinocchio::urdf::buildModelFromXML(urdf_xml, model_);
    }
    catch (const std::exception &e)
    {
      RCLCPP_FATAL(this->get_logger(), "Failed to load URDF: %s", e.what());
      throw;
    }

    data_ = pinocchio::Data(model_);
    q_ = pinocchio::neutral(model_);
    q_measured_ = pinocchio::neutral(model_);

    frame_id_ = model_.getFrameId(ee_frame_name_);
    if (frame_id_ == static_cast<pinocchio::FrameIndex>(model_.frames.size()))
    {
      RCLCPP_FATAL(
          this->get_logger(), "Frame '%s' not found in model", ee_frame_name_.c_str());
      throw std::runtime_error("Invalid end-effector frame");
    }

    // -----------------------------
    // ROS interfaces
    // -----------------------------
    joint_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>(command_topic_, 10);
    marker_pub_ = this->create_publisher<visualization_msgs::msg::Marker>(
        "/circle_debug_marker", 10);

    joint_state_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
        joint_state_topic_,
        10,
        std::bind(&PandaCircularIK::joint_state_callback, this, std::placeholders::_1));

    start_circle_service_ = this->create_service<std_srvs::srv::Trigger>(
        "/start_circle",
        std::bind(&PandaCircularIK::start_circle_callback, this, std::placeholders::_1, std::placeholders::_2));

    stop_circle_service_ = this->create_service<std_srvs::srv::Trigger>(
      "/stop_circle",
      std::bind(&PandaCircularIK::stop_circle_callback, this, std::placeholders::_1, std::placeholders::_2));

    // -----------------------------
    // Timer
    // -----------------------------
    const auto period = std::chrono::duration<double>(1.0 / loop_hz_);
    timer_ = this->create_wall_timer(
        std::chrono::duration_cast<std::chrono::milliseconds>(period),
        std::bind(&PandaCircularIK::control_loop, this));

    RCLCPP_INFO(this->get_logger(), "Model nq: %d, nv: %d", model_.nq, model_.nv);
    RCLCPP_INFO(this->get_logger(), "EE frame: %s", ee_frame_name_.c_str());
    RCLCPP_INFO(this->get_logger(), "radius: %.3f, omega: %.3f", radius_, omega_);
    RCLCPP_INFO(this->get_logger(), "startup_mode: %s", startup_mode_.c_str());
    RCLCPP_INFO(this->get_logger(), "start_paused: %s", start_paused_ ? "true" : "false");
    RCLCPP_INFO(this->get_logger(), "Listening for joint states on: %s", joint_state_topic_.c_str());

    if (startup_mode_ == "presentation")
    {
      RCLCPP_INFO(this->get_logger(), "Will initialize from presentation_joint_pose.");
    }
    else
    {
      RCLCPP_INFO(this->get_logger(), "Will initialize from current measured robot state.");
    }

    RCLCPP_INFO(this->get_logger(), "PandaCircularIK started");
  }

private:
  // Pinocchio
  pinocchio::Model model_;
  pinocchio::Data data_;
  pinocchio::FrameIndex frame_id_;
  Eigen::VectorXd q_;
  Eigen::VectorXd q_measured_;

  // circle definition
  Eigen::Vector3d circle_center_;
  Eigen::Vector3d circle_axis_x_;
  Eigen::Vector3d circle_axis_y_;
  Eigen::Vector3d circle_axis_z_;
  Eigen::Matrix3d ee_rotation_des_;
  double radius_;

  // ROS
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr joint_pub_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr marker_pub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr start_circle_service_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr stop_circle_service_;
  rclcpp::TimerBase::SharedPtr timer_;

  // Params
  std::string command_topic_;
  std::string joint_state_topic_;
  std::string ee_frame_name_;
  std::string startup_mode_;
  std::vector<double> presentation_joint_pose_;
  bool start_paused_;

  Eigen::Vector3d center_; // legacy / ignored

  double omega_;
  double loop_hz_;

  double ik_eps_;
  int ik_max_iter_;
  double ik_damping_;
  double ik_step_scale_;
  double max_delta_q_norm_;

  bool initialized_ = false;
  bool got_joint_state_ = false;
  bool motion_enabled_ = false;
  double t0_ = 0.0;

  const std::array<std::string, 7> fr3_joint_names_ = {
      "fr3_joint1", "fr3_joint2", "fr3_joint3", "fr3_joint4",
      "fr3_joint5", "fr3_joint6", "fr3_joint7"};

  void joint_state_callback(const sensor_msgs::msg::JointState::SharedPtr msg)
  {
    if (msg->name.size() != msg->position.size())
    {
      RCLCPP_WARN_THROTTLE(
          this->get_logger(), *this->get_clock(), 2000,
          "Received JointState with mismatched name/position sizes.");
      return;
    }

    Eigen::VectorXd q_new = q_measured_;
    bool all_found = true;

    for (size_t joint_i = 0; joint_i < fr3_joint_names_.size(); ++joint_i)
    {
      const auto &target_name = fr3_joint_names_[joint_i];

      auto it = std::find(msg->name.begin(), msg->name.end(), target_name);
      if (it == msg->name.end())
      {
        all_found = false;
        break;
      }

      const size_t idx = static_cast<size_t>(std::distance(msg->name.begin(), it));
      q_new[joint_i] = msg->position[idx];
    }

    if (!all_found)
    {
      RCLCPP_WARN_THROTTLE(
          this->get_logger(), *this->get_clock(), 2000,
          "Did not find all 7 FR3 joints in JointState message.");
      return;
    }

    q_measured_ = q_new;
    got_joint_state_ = true;
  }

  void start_circle_callback(
      const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
      std::shared_ptr<std_srvs::srv::Trigger::Response> response)
  {
    (void)request; // unused

    if (!initialized_)
    {
      response->success = false;
      response->message = "Circle not yet initialized. Wait for startup.";
      return;
    }

    if (motion_enabled_)
    {
      response->success = false;
      response->message = "Motion already enabled.";
      return;
    }

    motion_enabled_ = true;
    t0_ = this->get_clock()->now().seconds(); // Reset time for phase alignment

    response->success = true;
    response->message = "Circular motion started from current pose.";
    RCLCPP_INFO(this->get_logger(), "Circular motion enabled via service call.");
  }

  void stop_circle_callback(
      const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
      std::shared_ptr<std_srvs::srv::Trigger::Response> response)
  {
    (void)request; // unused

    if (!initialized_)
    {
      response->success = false;
      response->message = "Circle not yet initialized. Nothing to stop.";
      return;
    }

    if (!motion_enabled_)
    {
      response->success = false;
      response->message = "Motion already stopped.";
      return;
    }

    motion_enabled_ = false;
    response->success = true;
    response->message = "Circular motion stopped. Holding current pose.";
    RCLCPP_INFO(this->get_logger(), "Circular motion disabled via service call.");
  }

  bool initialize_from_q(const Eigen::VectorXd &q0)
  {
    if (q0.size() < 7)
    {
      RCLCPP_ERROR(this->get_logger(), "Initialization joint vector has invalid size.");
      return false;
    }

    q_ = q0;

    pinocchio::forwardKinematics(model_, data_, q_);
    pinocchio::updateFramePlacements(model_, data_);

    const auto &oMf0 = data_.oMf[frame_id_];

    Eigen::Vector3d ee_start_pos = oMf0.translation();

    Eigen::Matrix3d R = oMf0.rotation();

    // Lock this orientation for the whole motion
    ee_rotation_des_ = R;

    // Circle normal = initial EE z-axis
    circle_axis_z_ = R.col(2).normalized();

    // Build a stable circle basis perpendicular to circle normal
    Eigen::Vector3d helper = Eigen::Vector3d::UnitX();
    if (std::abs(circle_axis_z_.dot(helper)) > 0.95)
    {
      helper = Eigen::Vector3d::UnitY();
    }

    circle_axis_x_ =
        (helper - helper.dot(circle_axis_z_) * circle_axis_z_).normalized();
    circle_axis_y_ = circle_axis_z_.cross(circle_axis_x_).normalized();

    // EE starts on the circle at angle 0 (along +circle_axis_x_ from center)
    // So: ee_start_pos = circle_center + radius * circle_axis_x_
    // Therefore: circle_center = ee_start_pos - radius * circle_axis_x_
    circle_center_ = ee_start_pos - radius_ * circle_axis_x_;

    t0_ = this->get_clock()->now().seconds();
    initialized_ = true;

    RCLCPP_INFO(
        this->get_logger(),
        "Circle initialized from EE pose: center = [%.3f %.3f %.3f]",
        circle_center_.x(), circle_center_.y(), circle_center_.z());

    RCLCPP_INFO(
        this->get_logger(),
        "Circle plane axes:"
        " x=[%.3f %.3f %.3f],"
        " y=[%.3f %.3f %.3f],"
        " z=[%.3f %.3f %.3f]",
        circle_axis_x_.x(), circle_axis_x_.y(), circle_axis_x_.z(),
        circle_axis_y_.x(), circle_axis_y_.y(), circle_axis_y_.z(),
        circle_axis_z_.x(), circle_axis_z_.y(), circle_axis_z_.z());

    return true;
  }

  bool try_initialize()
  {
    if (initialized_)
    {
      return true;
    }

    if (startup_mode_ == "presentation")
    {
      Eigen::VectorXd q0 = pinocchio::neutral(model_);
      for (size_t i = 0; i < 7; ++i)
      {
        q0[static_cast<Eigen::Index>(i)] = presentation_joint_pose_[i];
      }

      // In presentation mode, use presentation pose as the measured/hold seed
      // so paused mode commands and initial IK seeding are consistent.
      q_measured_ = q0;
      got_joint_state_ = true;

      RCLCPP_INFO_ONCE(
          this->get_logger(),
          "Initializing circle from presentation_joint_pose.");
      if (initialize_from_q(q0))
      {
        motion_enabled_ = !start_paused_;
        return true;
      }
      return false;
    }

    if (startup_mode_ == "current_state")
    {
      if (!got_joint_state_)
      {
        RCLCPP_INFO_THROTTLE(
            this->get_logger(), *this->get_clock(), 2000,
            "Waiting for current FR3 joint state before initializing circle.");
        return false;
      }

      RCLCPP_INFO_ONCE(
          this->get_logger(),
          "Initializing circle from current measured robot state.");
      if (initialize_from_q(q_measured_))
      {
        motion_enabled_ = !start_paused_;
        return true;
      }
      return false;
    }

    RCLCPP_ERROR(this->get_logger(), "Unknown startup_mode: %s", startup_mode_.c_str());
    return false;
  }

  void control_loop()
  {
    if (!try_initialize())
    {
      return;
    }

    if (!motion_enabled_)
    {
      // Paused mode: hold position and publish markers
      // Target marker shows where motion will start (current EE position, on the circle)
      pinocchio::forwardKinematics(model_, data_, q_measured_);
      pinocchio::updateFramePlacements(model_, data_);
      const auto &oMf_current = data_.oMf[frame_id_];
      publish_markers(oMf_current.translation());
      publish_joint_command(q_measured_);
      return;
    }

    // Running mode: perform circular motion
    const double t = this->get_clock()->now().seconds() - t0_;

    // Perfect circle: EE traces a circle of radius r centered at circle_center_
    // At t=0, position is at circle_center_ + radius * circle_axis_x_ (the start point on the circle)
    Eigen::Vector3d target_pos =
        circle_center_ + radius_ * std::cos(omega_ * t) * circle_axis_x_ + radius_ * std::sin(omega_ * t) * circle_axis_y_;

    publish_markers(target_pos);

    // Seed IK from latest measured state to reduce drift
    double hold_fraction = 0.9;
    q_ = hold_fraction * q_ + (1.0 - hold_fraction) * q_measured_;

    // Iterative 6D IK: position + fixed EE orientation
    for (int i = 0; i < ik_max_iter_; ++i)
    {
      pinocchio::forwardKinematics(model_, data_, q_);
      pinocchio::updateFramePlacements(model_, data_);

      const auto &oMf = data_.oMf[frame_id_];

      // Position error
      Eigen::Vector3d pos_err = target_pos - oMf.translation();

      // Orientation error: current -> desired
      Eigen::Matrix3d R_cur = oMf.rotation();
      Eigen::Matrix3d R_err = ee_rotation_des_ * R_cur.transpose();

      Eigen::AngleAxisd aa(R_err);
      Eigen::Vector3d ori_err = Eigen::Vector3d::Zero();

      // Avoid nonsense near zero angle
      if (aa.angle() > 1e-9)
      {
        ori_err = aa.axis() * aa.angle();
      }

      Eigen::Matrix<double, 6, 1> err6;
      err6.head<3>() = pos_err;
      err6.tail<3>() = ori_err;

      if (pos_err.norm() < ik_eps_ && ori_err.norm() < 1e-3)
      {
        break;
      }

      Eigen::MatrixXd J(6, model_.nv);
      J.setZero();
      pinocchio::computeFrameJacobian(
          model_, data_, q_, frame_id_, pinocchio::LOCAL_WORLD_ALIGNED, J);

      Eigen::MatrixXd JJt = J * J.transpose();
      JJt.diagonal().array() += ik_damping_;

      Eigen::VectorXd delta_q = J.transpose() * JJt.ldlt().solve(err6);

      const double dq_norm = delta_q.norm();
      if (dq_norm > max_delta_q_norm_ && dq_norm > 1e-12)
      {
        delta_q *= (max_delta_q_norm_ / dq_norm);
      }

      delta_q = delta_q.cwiseMax(-0.1).cwiseMin(0.1);

      q_ = pinocchio::integrate(model_, q_, ik_step_scale_ * delta_q);
    }

    publish_joint_command(q_);
  }

  void publish_joint_command(const Eigen::VectorXd &q_cmd)
  {
    std_msgs::msg::Float64MultiArray msg;
    msg.data.resize(7);

    for (int i = 0; i < 7; ++i)
    {
      msg.data[i] = q_cmd[i];
    }

    joint_pub_->publish(msg);
  }

  void publish_markers(const Eigen::Vector3d &target_pos)
  {
    auto now = this->get_clock()->now();

    // center marker
    visualization_msgs::msg::Marker center_marker;
    center_marker.header.frame_id = "fr3_link0";
    center_marker.header.stamp = now;
    center_marker.ns = "circle_center";
    center_marker.id = 0;
    center_marker.type = visualization_msgs::msg::Marker::SPHERE;
    center_marker.action = visualization_msgs::msg::Marker::ADD;
    center_marker.pose.position.x = circle_center_.x();
    center_marker.pose.position.y = circle_center_.y();
    center_marker.pose.position.z = circle_center_.z();
    center_marker.scale.x = 0.03;
    center_marker.scale.y = 0.03;
    center_marker.scale.z = 0.03;
    center_marker.color.r = 1.0;
    center_marker.color.g = 0.0;
    center_marker.color.b = 0.0;
    center_marker.color.a = 1.0;
    marker_pub_->publish(center_marker);

    // target marker
    visualization_msgs::msg::Marker target_marker;
    target_marker.header.frame_id = "fr3_link0";
    target_marker.header.stamp = now;
    target_marker.ns = "circle_target";
    target_marker.id = 1;
    target_marker.type = visualization_msgs::msg::Marker::SPHERE;
    target_marker.action = visualization_msgs::msg::Marker::ADD;
    target_marker.pose.position.x = target_pos.x();
    target_marker.pose.position.y = target_pos.y();
    target_marker.pose.position.z = target_pos.z();
    target_marker.scale.x = 0.02;
    target_marker.scale.y = 0.02;
    target_marker.scale.z = 0.02;
    target_marker.color.r = 0.0;
    target_marker.color.g = 1.0;
    target_marker.color.b = 0.0;
    target_marker.color.a = 1.0;
    marker_pub_->publish(target_marker);

    // circle path marker
    visualization_msgs::msg::Marker circle_marker;
    circle_marker.header.frame_id = "fr3_link0";
    circle_marker.header.stamp = now;
    circle_marker.ns = "circle_path";
    circle_marker.id = 2;
    circle_marker.type = visualization_msgs::msg::Marker::LINE_STRIP;
    circle_marker.action = visualization_msgs::msg::Marker::ADD;
    circle_marker.scale.x = 0.005;
    circle_marker.color.r = 0.0;
    circle_marker.color.g = 0.6;
    circle_marker.color.b = 1.0;
    circle_marker.color.a = 1.0;

    const int N = 100;
    for (int i = 0; i <= N; ++i)
    {
      const double theta = 2.0 * M_PI * static_cast<double>(i) / static_cast<double>(N);

      Eigen::Vector3d p =
          circle_center_ + radius_ * std::cos(theta) * circle_axis_x_ + radius_ * std::sin(theta) * circle_axis_y_;

      geometry_msgs::msg::Point pt;
      pt.x = p.x();
      pt.y = p.y();
      pt.z = p.z();
      circle_marker.points.push_back(pt);
    }

    marker_pub_->publish(circle_marker);
  }
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<PandaCircularIK>());
  rclcpp::shutdown();
  return 0;
}