#ifndef AUTO_AIM__ARMOR_HPP
#define AUTO_AIM__ARMOR_HPP

#include <Eigen/Dense>
#include <array>
#include <list>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace auto_aim
{
enum Color
{
  red,
  blue,
  extinguish,
  purple
};
const std::vector<std::string> COLORS = {"red", "blue", "extinguish", "purple"};

enum ArmorType
{
  matrix
};
inline const std::vector<std::string> ARMOR_TYPES = {"matrix"};

enum ArmorName
{
  one,
  two,
  three,
  four,
  five,
  sentry,
  outpost,
  base,
  not_armor
};
const std::vector<std::string> ARMOR_NAMES = {"one",    "two",     "three", "four",     "five",
                                              "sentry", "outpost", "base",  "not_armor"};

// The panel glyph differs from the legacy enum ordinal used by the navigation wire format.
inline std::string plate_label(ArmorName n)
{
  switch (n) {
    case one:
      return "1";
    case three:
      return "3";
    case four:
      return "4";
    case sentry:
      return "7";
    case base:
      return "base";
    case outpost:
      return "outpost";
    default:
      return "unknown";
  }
}

enum ArmorPriority
{
  first = 1,
  second,
  third,
  forth,
  fifth
};

// Dimensions refer to the virtual intersections of LED ridge centerlines.
// The checked-in 6 mm pitch is an estimate. Measure it before metric use.
struct PlateGeometry
{
  double width_m = 0.102;
  double height_m = 0.090;
  double max_error_px = 4.0;
};

struct Armor
{
  Color color = extinguish;
  ArmorType type = matrix;
  ArmorName name = not_armor;
  ArmorPriority priority = fifth;
  int class_id = 0;  // native foreground index: 1, 3, 4, 7, base, outpost in order
  double confidence = 0;
  cv::Rect box;
  cv::Point2f center{}, center_norm{};
  std::vector<cv::Point2f> points;      // TL, TR, BR, BL in the full frame
  std::array<float, 4> edge_support{};  // top, right, bottom, left
  PlateGeometry geometry;
  double reprojection_error = 0;
  Eigen::Vector3d xyz_in_gimbal = Eigen::Vector3d::Zero();
  Eigen::Vector3d xyz_in_world = Eigen::Vector3d::Zero();
  Eigen::Vector3d ypr_in_gimbal = Eigen::Vector3d::Zero();
  Eigen::Vector3d ypr_in_world = Eigen::Vector3d::Zero();
  Eigen::Vector3d ypd_in_world = Eigen::Vector3d::Zero();
  double yaw_raw = 0;
};

}  // namespace auto_aim
#endif
