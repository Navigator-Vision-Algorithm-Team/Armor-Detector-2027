#include "detector.hpp"
#include "armor/core.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace auto_aim
{
PlateGeometry load_plate_geometry(const YAML::Node & config)
{
  PlateGeometry g;
  const auto n = config["armor_2027"];
  if (n) {
    g.width_m = n["led_width_mm"].as<double>(102.) * 0.001;
    g.height_m = n["led_height_mm"].as<double>(90.) * 0.001;
    g.max_error_px = n["max_reprojection_px"].as<double>(4.);
  }
  if (!(g.width_m > 0 && g.width_m < 1 && g.height_m > 0 && g.height_m < 1 &&
        std::isfinite(g.max_error_px) && g.max_error_px > 0))
    throw std::invalid_argument("Invalid armor_2027 LED dimensions or reprojection threshold");
  return g;
}

ArmorName matrix_class(int i)
{
  static constexpr ArmorName names[] = {not_armor, one, three, four, sentry, base, outpost};
  return i >= 1 && i <= 6 ? names[i] : not_armor;
}

Detector::Detector(const std::string & path, bool) : Detector(YAML::LoadFile(path)) {}

Detector::Detector(const YAML::Node & config) : geometry_(load_plate_geometry(config))
{
  const auto n = config["armor_2027"];
  if (n) threshold_ = n["confidence"].as<float>(threshold_);
  if (!(threshold_ >= 0.5f && threshold_ <= 1.f))
    throw std::invalid_argument("armor_2027.confidence must be in [0.5, 1]");
  crop_ = config["use_roi"].as<bool>(false);
  if (crop_) {
    const auto r = config["roi"];
    roi_ = {r["x"].as<int>(), r["y"].as<int>(), r["width"].as<int>(), r["height"].as<int>()};
    if (roi_.x < 0 || roi_.y < 0 || roi_.width < -1 || roi_.height < -1 ||
        !roi_.width || !roi_.height) throw std::invalid_argument("Invalid ROI");
  }
}

std::list<Armor> Detector::detect(const cv::Mat & bgr, int) const
{
  std::list<Armor> out;
  if (bgr.empty()) return out;
  if (bgr.type() != CV_8UC3 || bgr.step[0] > std::numeric_limits<int>::max())
    throw std::invalid_argument("Expected CV_8UC3 BGR frame");
  const cv::Rect full(0, 0, bgr.cols, bgr.rows);
  auto r = full;
  if (crop_) {
    if (roi_.x >= bgr.cols || roi_.y >= bgr.rows) return out;
    r = roi_;
    if (r.width < 0 || r.width > bgr.cols - r.x) r.width = bgr.cols - r.x;
    if (r.height < 0 || r.height > bgr.rows - r.y) r.height = bgr.rows - r.y;
  }
  const auto view = bgr(r);
  // Preserve row stride for non-contiguous ROIs, without a copy or letterboxing.
  std::array<::Armor, 128> raw;
  const int count = armor_detect(view.data, view.cols, view.rows, static_cast<int>(view.step[0]),
                                 raw.data(), static_cast<int>(raw.size()), threshold_);
  if (count < 0) throw std::runtime_error("RMU detector rejected the frame size");
  for (int i = 0; i < count; ++i) {
    const auto & row = raw[i];
    Armor plate;
    plate.geometry = geometry_;
    plate.color = row.team > 0 ? red : blue;
    plate.class_id = std::max_element(row.prob + 1, row.prob + 7) - row.prob;
    plate.name = matrix_class(plate.class_id);
    plate.confidence = row.prob[plate.class_id];
    plate.points.reserve(4);
    for (int j = 0; j < 4; ++j) {
      const cv::Point2f point(row.xy[2*j] + r.x, row.xy[2*j+1] + r.y);
      plate.points.push_back(point);
      plate.center += point * .25f;
      plate.edge_support[j] = row.support[j];
    }
    plate.center_norm = {plate.center.x / bgr.cols, plate.center.y / bgr.rows};
    plate.box = cv::boundingRect(plate.points) & full;
    if (!plate.box.empty()) out.push_back(std::move(plate));
  }
  return out;
}
}  // namespace auto_aim
