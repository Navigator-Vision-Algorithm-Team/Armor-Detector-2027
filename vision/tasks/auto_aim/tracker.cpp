#include "tracker.hpp"

#include <yaml-cpp/yaml.h>

#include <tuple>
#include <numeric>
#include <stdexcept>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
namespace
{
// Normalized, full-frame coordinates work for 720p, cropped and multi-camera inputs.
void prepare(std::list<Armor> & armors, Color enemy, bool filter_color)
{
  armors.remove_if([&](const Armor & a) {
    return (filter_color && a.color != enemy) || a.name == not_armor ||
           a.color == extinguish || a.color == purple;
  });
  armors.sort([](const Armor & a, const Armor & b) {
    if (a.priority != b.priority) return a.priority < b.priority;
    const auto da = a.center_norm - cv::Point2f(0.5f, 0.5f);
    const auto db = b.center_norm - cv::Point2f(0.5f, 0.5f);
    return da.dot(da) < db.dot(db);
  });
}
}  // namespace

Tracker::Tracker(const std::string & config_path, Solver & solver)
: solver_{solver},
  detect_count_(0),
  temp_lost_count_(0),
  state_{"lost"},
  pre_state_{"lost"},
  last_timestamp_(std::chrono::steady_clock::now()),
  omni_target_priority_{ArmorPriority::fifth}
{
  auto yaml = YAML::LoadFile(config_path);
  if (yaml["armor_2027"]) radius_ = yaml["armor_2027"]["chassis_radius_m"].as<double>(0.2);
  if (!(radius_ > 0.05 && radius_ < 0.5))
    throw std::invalid_argument("Invalid armor_2027.chassis_radius_m");
  enemy_color_ = (yaml["enemy_color"].as<std::string>() == "red") ? Color::red : Color::blue;
  min_detect_count_ = yaml["min_detect_count"].as<int>();
  max_temp_lost_count_ = yaml["max_temp_lost_count"].as<int>();
  outpost_max_temp_lost_count_ = yaml["outpost_max_temp_lost_count"].as<int>();
  normal_temp_lost_count_ = max_temp_lost_count_;
}

std::string Tracker::state() const { return state_; }

void Tracker::reset()
{
  state_ = "lost";
  pre_state_ = "lost";
  detect_count_ = 0;
  temp_lost_count_ = 0;
  max_temp_lost_count_ = normal_temp_lost_count_;
  tools::logger()->info("[Tracker] Reset by MCU signal.");
}

std::list<Target> Tracker::track(
  std::list<Armor> & armors, std::chrono::steady_clock::time_point t, bool use_enemy_color)
{
  auto dt = tools::delta_time(t, last_timestamp_);
  last_timestamp_ = t;

  // 时间间隔过长，说明可能发生了相机离线
  if (state_ != "lost" && dt > 0.1) {
    tools::logger()->warn("[Tracker] Large dt: {:.3f}s", dt);
    state_ = "lost";
  }
  prepare(armors, enemy_color_, use_enemy_color);

  bool found;
  if (state_ == "lost") {
    found = set_target(armors, t);
  }

  else {
    found = update_target(armors, t);
  }

  state_machine(found);

  // 发散检测
  if (state_ != "lost" && target_.diverged()) {
    // tools::logger()->debug("[Tracker] Target diverged!");
    state_ = "lost";
    return {};
  }

  // 收敛效果检测：
  if (state_ != "lost" &&
    std::accumulate(
      target_.ekf().recent_nis_failures.begin(), target_.ekf().recent_nis_failures.end(), 0) >=
    (0.4 * target_.ekf().window_size)) {
    // tools::logger()->debug("[Target] Bad Converge Found!");
    state_ = "lost";
    return {};
  }

  if (state_ == "lost") return {};

  std::list<Target> targets = {target_};
  return targets;

  // 预测的位置和速度：(x, vx, y, vy, z, vz)
  // 预测的角度和角速度：(a, w)
  // 几何参数：半径 r、长短轴差 l、高度差 h
  // 目标类型信息：机器人名称、装甲板类型、优先级等
  // 卡尔曼滤波器状态：完整的 EKF 状态向量和协方差矩阵
  // 收敛状态：是否已经稳定跟踪
  // ````
}

/*
  这个方法用来挑选最应该攻击的装甲板，并且得出结算
*/
std::tuple<omniperception::DetectionResult, std::list<Target>> Tracker::track(
  const std::vector<omniperception::DetectionResult> & detection_queue, std::list<Armor> & armors,
  std::chrono::steady_clock::time_point t, bool use_enemy_color)
{
  omniperception::DetectionResult switch_target{std::list<Armor>(), t, 0, 0};
  omniperception::DetectionResult temp_target{std::list<Armor>(), t, 0, 0};
  if (!detection_queue.empty()) {
    // 拿去临时的全向相机中的目标
    temp_target = detection_queue.front();
  }

  //这个时间来自于上一次相机的读取的时间
  auto dt = tools::delta_time(t, last_timestamp_);
  last_timestamp_ = t;

  // 时间间隔过长，说明可能发生了相机离线
  if (state_ != "lost" && dt > 0.1) {
    tools::logger()->warn("[Tracker] Large dt: {:.3f}s", dt);
    state_ = "lost";
  }

  prepare(armors, enemy_color_, use_enemy_color);

  bool found;
  if (state_ == "lost") {
    found = set_target(armors, t);  // 这个armors是已经排好序了的
  }

  // 此时主相机画面中出现了优先级更高的装甲板，切换目标
  else if (state_ == "tracking" && !armors.empty() && armors.front().priority < target_.priority) {
    found = set_target(armors, t);
    // tools::logger()->debug("auto_aim switch target to {}", ARMOR_NAMES[armors.front().name]);
  }

  // 此时全向感知相机画面中出现了优先级更高的装甲板，切换目标
  // 全向感知中的目标优先级排序并不完善似乎。
  // 如果在全向的目标会比主相机找到的更佳的好，并不是直接替换目标，而是吧这个全向中的目标标记称为switch_target，进入switching状态，等待主相机的目标切换
  else if (
    state_ == "tracking" && !temp_target.armors.empty() &&
    temp_target.armors.front().priority < target_.priority && target_.convergened()) {
    state_ = "switching";
    switch_target = omniperception::DetectionResult{
      temp_target.armors, t, temp_target.delta_yaw, temp_target.delta_pitch};
    omni_target_priority_ = temp_target.armors.front().priority;
    found = false;
    tools::logger()->debug("omniperception find higher priority target");
  }

  else if (state_ == "switching") {
    found = !armors.empty() && armors.front().priority == omni_target_priority_;
  }

  else if (state_ == "detecting" && pre_state_ == "switching") {
    found = set_target(armors, t);
  }

  else {
    found = update_target(armors, t);
  }

  pre_state_ = state_;
  // 更新状态机
  state_machine(found);

  // 发散检测
  if (state_ != "lost" && target_.diverged()) {
    tools::logger()->debug("[Tracker] Target diverged!");
    state_ = "lost";
    return {switch_target, {}};  // 返回switch_target和空的targets
  }

  if (state_ == "lost") return {switch_target, {}};  // 返回switch_target和空的targets

  std::list<Target> targets = {target_};
  return {switch_target, targets};
}

void Tracker::state_machine(bool found)
{
  if (state_ == "lost") {
    if (!found) return;

    state_ = "detecting";
    detect_count_ = 1;
  }

  else if (state_ == "detecting") {
    if (found) {
      detect_count_++;
      if (detect_count_ >= min_detect_count_) state_ = "tracking";
    } else {
      detect_count_ = 0;
      state_ = "lost";
    }
  }

  else if (state_ == "tracking") {
    if (found) return;

    temp_lost_count_ = 1;
    state_ = "temp_lost";
  }

  else if (state_ == "switching") {
    if (found) {
      state_ = "detecting";
    } else {
      temp_lost_count_++;
      if (temp_lost_count_ > 200) state_ = "lost";
    }
  }

  else if (state_ == "temp_lost") {
    if (found) {
      state_ = "tracking";
    } else {
      temp_lost_count_++;
      if (target_.name == ArmorName::outpost)
        //前哨站的temp_lost_count需要设置的大一些
        max_temp_lost_count_ = outpost_max_temp_lost_count_;
      else
        max_temp_lost_count_ = normal_temp_lost_count_;

      if (temp_lost_count_ > max_temp_lost_count_) state_ = "lost";
    }
  }
}

/*
  使用已经排好序的armors来设置目标targe
*/
bool Tracker::set_target(std::list<Armor> & armors, std::chrono::steady_clock::time_point t)
{
  for (auto & a : armors) {
    if (!solver_.solve(a)) continue;
    const int count = a.name == outpost ? 3 : a.name == base ? 6 : 4;
    target_ = Target(a, t, radius_, count,
                     Eigen::VectorXd{{1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1}});
    return true;
  }
  return false;
}

bool Tracker::update_target(std::list<Armor> & armors, std::chrono::steady_clock::time_point t)
{
  target_.predict(t);
  bool updated = false;
  for (auto & a : armors) {
    if (a.name != target_.name || a.type != target_.armor_type || a.color != target_.color) continue;
    if (!solver_.solve(a)) continue;
    target_.update(a);
    updated = true;
  }
  return updated;
}
}  // namespace auto_aim
