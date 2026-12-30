#include <iostream>
#include <stdexcept>

#include "tasks/auto_aim/detector.hpp"
#include "tasks/auto_aim/pnp.hpp"
#include "tasks/auto_aim/tracker.hpp"

static void require(bool ok, const char * why)
{
  if (!ok) throw std::runtime_error(why);
}

int main(int argc, char ** argv)
{
  using namespace auto_aim;
  require(argc == 2, "config expected");
  const std::string path(argv[1]);
  const auto yaml = YAML::LoadFile(path);
  const auto g = load_plate_geometry(yaml);
  require(
    matrix_class(1) == one && matrix_class(2) == three && matrix_class(3) == four &&
      matrix_class(4) == sentry && matrix_class(5) == base && matrix_class(6) == outpost &&
      matrix_class(0) == not_armor,
    "wrong class mapping");
  Detector detector(path);
  cv::Mat frame(720, 1280, CV_8UC3, cv::Scalar(18, 18, 18));
  require(detector.detect(frame).empty(), "blank frame");
  // A blue matrix "7" in a deliberately off-center, strided ROI.
  for (int y = 0; y < 16; ++y)
    for (int x = 0; x < 18; ++x) {
      const bool rim =
        ((x == 0 || x == 17) && y > 0 && y < 15) || ((y == 0 || y == 15) && x > 0 && x < 17);
      if (
        rim || (y >= 2 && y <= 4 && x >= 5 && x <= 12) || (y >= 5 && y <= 13 && x >= 10 && x <= 12))
        cv::circle(frame, {720 + 3 * x, 388 + 3 * y}, 2, {255, 65, 12}, -1);
    }
  cv::GaussianBlur(frame, frame, {5, 5}, 0.75);
  Detector roi(YAML::Load("use_roi: true\nroi: {x: 620, y: 300, width: 300, height: 220}"));
  const auto full = detector.detect(frame);
  const auto crop = roi.detect(frame);
  require(full.size() == 1 && crop.size() == 1, "matrix detector lost the synthetic plate");
  require(crop.front().name == sentry && crop.front().color == blue, "blue 7 mapping");
  require(cv::norm(crop.front().center - cv::Point2f(745.5f, 410.5f)) < 1.0, "ROI offset");
  for (size_t i = 0; i < 4; ++i)
    require(cv::norm(full.front().points[i] - crop.front().points[i]) < .01, "ROI stride");
  require(
    cv::norm(crop.front().center_norm - cv::Point2f(745.5f / 1280, 410.5f / 720)) < .002,
    "ROI normalized coordinates");
  Solver solver(path);
  Armor a;
  a.name = four;
  a.color = blue;
  a.geometry = g;
  const Eigen::Vector3d pos(2.4, 0.1, -0.16);
  a.points = solver.reproject_armor(pos, 0.18, matrix, four);
  for (const auto & p : a.points) a.center += p * 0.25f;
  a.center_norm = {a.center.x / 1280.f, a.center.y / 720.f};
  require(solver.solve(a) && (pos - a.xyz_in_world).norm() < 0.003, "pose round trip");
  require(a.reprojection_error < 0.05, "reprojection");
  Tracker tracker(path, solver);
  const auto t = std::chrono::steady_clock::now();
  for (int i = 0; i < 8; ++i) {
    std::list<Armor> observations{a};
    auto targets = tracker.track(observations, t + std::chrono::milliseconds(16 * i), false);
    require(targets.size() == 1, "track a blue 4 without a red-only filter");
    const auto poses = targets.front().armor_xyza_list();
    require(poses.size() == 4, "four plates");
    for (const auto & p : poses) require(p.allFinite(), "nonfinite model");
    require(
      ((poses[0] + poses[2] - poses[1] - poses[3]).head<2>()).norm() < 1e-6, "chassis closure");
  }
  a.points.assign(4, cv::Point2f(0, 0));
  require(!solver.solve(a), "degenerate quad accepted");
  std::cout << "RMU 2027 detector, pose and four-panel tracking passed\n";
}
