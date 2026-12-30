#pragma once
#include "armor.hpp"
#include <opencv2/core/eigen.hpp>

namespace auto_aim
{
struct PnPResult
{
  bool success = false;
  Eigen::Vector3d xyz_in_camera = Eigen::Vector3d::Zero();
  Eigen::Matrix3d R_armor2camera = Eigen::Matrix3d::Identity();
  double reprojection_error = 0;
};
std::vector<cv::Point3f> armor_object_points(const PlateGeometry & geometry);
PnPResult solve_pnp_armor(const Armor & armor, const cv::Mat & camera_matrix,
                          const cv::Mat & distort_coeffs);
}  // namespace auto_aim
