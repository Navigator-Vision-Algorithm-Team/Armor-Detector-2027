// Offline validation. No hardware, serial or command generation.
#include <chrono>
#include <cmath>
#include <iostream>
#include <nlohmann/json.hpp>

#include "tasks/auto_aim/detector.hpp"
#include "tasks/auto_aim/tracker.hpp"

int main(int argc, char ** argv)
{
  if (argc != 3) {
    std::cerr << "usage: armor_replay CONFIG.yaml VIDEO.mp4\n";
    return 2;
  }
  using json = nlohmann::json;
  using Clock = std::chrono::steady_clock;
  const std::string config(argv[1]);
  auto_aim::Detector detector(config);
  auto_aim::Solver solver(config);
  auto_aim::Tracker tracker(config, solver);
  cv::VideoCapture cap(argv[2]);
  const double fps = cap.get(cv::CAP_PROP_FPS);
  if (!cap.isOpened() || !std::isfinite(fps) || fps <= 0) return 3;
  const auto start = Clock::now();
  int frame = 0;
  cv::Mat bgr;
  while (cap.read(bgr)) {
    if (bgr.size() != cv::Size(1280, 720)) cv::resize(bgr, bgr, {1280, 720}, 0, 0, cv::INTER_AREA);
    auto plates = detector.detect(bgr);
    const auto now = start + std::chrono::duration_cast<Clock::duration>(
                               std::chrono::duration<double>(frame / fps));
    json row = {
      {"frame", frame},
      {"seconds", frame / fps},
      {"observed", json::array()},
      {"model", json::array()},
      {"forecast_100ms", json::array()}};
    for (const auto & p : plates) {
      json corners = json::array();
      for (const auto & q : p.points) corners.push_back({q.x, q.y});
      row["observed"].push_back(
        {{"class", auto_aim::plate_label(p.name)},
         {"team", auto_aim::COLORS.at(p.color)},
         {"confidence", p.confidence},
         {"corners", corners}});
    }
    auto targets = tracker.track(plates, now, false);
    row["state"] = tracker.state();
    if (!targets.empty()) {
      // Work on the track snapshot. Forecasting must never advance the real EKF clock.
      auto target = targets.front();
      auto project = [&](json & output) {
        for (const auto & pose : target.armor_xyza_list()) {
          json pixels = json::array();
          for (auto p :
               solver.reproject_armor(pose.head<3>(), pose[3], target.armor_type, target.name))
            pixels.push_back({p.x, p.y});
          output.push_back(
            {{"xyz_m", {pose.x(), pose.y(), pose.z()}}, {"yaw_rad", pose[3]}, {"corners", pixels}});
        }
      };
      project(row["model"]);
      target.predict(0.1);
      project(row["forecast_100ms"]);
    }
    std::cout << row.dump() << '\n';
    ++frame;
  }
  return frame ? 0 : 4;
}
