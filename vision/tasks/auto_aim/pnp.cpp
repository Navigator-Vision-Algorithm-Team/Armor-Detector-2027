#include "pnp.hpp"

#include <cmath>

namespace auto_aim
{
std::vector<cv::Point3f> armor_object_points(const PlateGeometry & g)
{
  const float w = g.width_m / 2, h = g.height_m / 2;
  return {{0, w, h}, {0, -w, h}, {0, -w, -h}, {0, w, -h}};
}

PnPResult solve_pnp_armor(const Armor & armor, const cv::Mat & K, const cv::Mat & D)
{
  PnPResult result;
  const auto & q = armor.points;
  if (
    q.size() != 4 || K.rows != 3 || K.cols != 3 || K.channels() != 1 || !cv::checkRange(K) ||
    (!D.empty() && !cv::checkRange(D)))
    return result;
  for (const auto & p : q)
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) return result;
  if (!cv::isContourConvex(q) || cv::contourArea(q, true) < 10.) return result;
  const auto model = armor_object_points(armor.geometry);
  try {
    std::vector<cv::Mat> rotations, translations;
    cv::solvePnPGeneric(model, q, K, D, rotations, translations, false, cv::SOLVEPNP_IPPE);
    double best = armor.geometry.max_error_px;
    for (size_t i = 0; i < rotations.size(); ++i) {
      if (!cv::checkRange(rotations[i]) || !cv::checkRange(translations[i])) continue;
      cv::Mat R;
      cv::Rodrigues(rotations[i], R);
      Eigen::Matrix3d rot;
      Eigen::Vector3d pos;
      cv::cv2eigen(R, rot);
      cv::cv2eigen(translations[i], pos);
      // With this point order +X points from the visible plate into the chassis.
      if (!pos.allFinite() || !rot.allFinite() || pos.z() <= 0. || rot.col(0).dot(pos) <= 0.)
        continue;
      std::vector<cv::Point2f> projected;
      cv::projectPoints(model, rotations[i], translations[i], K, D, projected);
      double error = 0.;
      for (int j = 0; j < 4; ++j) error += cv::norm(q[j] - projected[j]) / 4;
      if (std::isfinite(error) && error < best) {
        best = error;
        result = {true, pos, rot, error};
      }
    }
  } catch (const cv::Exception &) {
    return {};
  }
  return result;
}
}  // namespace auto_aim
