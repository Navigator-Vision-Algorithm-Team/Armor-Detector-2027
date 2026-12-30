#pragma once
#include <yaml-cpp/yaml.h>

#include "armor.hpp"

namespace auto_aim
{
PlateGeometry load_plate_geometry(const YAML::Node & config);
ArmorName matrix_class(int index);

// One immutable detector per camera. No file I/O or model setup on the frame path.
class Detector
{
public:
  explicit Detector(const std::string & path, bool debug = false);
  explicit Detector(const YAML::Node & config);
  std::list<Armor> detect(const cv::Mat & bgr, int frame_count = -1) const;

private:
  PlateGeometry geometry_;
  float threshold_ = 0.88f;
  bool crop_ = false;
  cv::Rect roi_;
};
}  // namespace auto_aim
