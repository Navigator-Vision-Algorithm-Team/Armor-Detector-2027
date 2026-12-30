#include <iostream>
#include <stdexcept>
#include "tasks/auto_aim/detector.hpp"
#include "tasks/auto_aim/pnp.hpp"
#include "tasks/auto_aim/tracker.hpp"

static void require(bool ok, const char * why)
{
  if (!ok) throw std::runtime_error(why);
}

int main(int argc, char **argv)
{
  using namespace auto_aim;
  require(argc == 2, "config expected");
  const std::string path(argv[1]);
  const auto yaml = YAML::LoadFile(path);
  const auto g = load_plate_geometry(yaml);
  require(matrix_class(1)==one && matrix_class(2)==three && matrix_class(3)==four &&
          matrix_class(4)==sentry && matrix_class(5)==base && matrix_class(6)==outpost &&
          matrix_class(0)==not_armor, "wrong class mapping");
  Detector detector(path);
  cv::Mat frame(720,1280,CV_8UC3,cv::Scalar(18,18,18));
  require(detector.detect(frame).empty(),"blank frame");
  Solver solver(path);
  Armor a;
  a.name=four;
  a.color=blue;
  a.geometry=g;
  const Eigen::Vector3d pos(2.4,0.1,-0.16);
  a.points=solver.reproject_armor(pos,0.18,matrix,four);
  for (const auto & p:a.points) a.center+=p*0.25f;
  a.center_norm={a.center.x/1280.f,a.center.y/720.f};
  require(solver.solve(a) && (pos-a.xyz_in_world).norm()<0.003,"pose round trip");
  require(a.reprojection_error<0.05,"reprojection");
  Tracker tracker(path,solver);
  const auto t=std::chrono::steady_clock::now();
  for (int i=0;i<8;++i) {
    std::list<Armor> observations{a};
    auto targets=tracker.track(observations,t+std::chrono::milliseconds(16*i),false);
    require(targets.size()==1,"track a blue 4 without a red-only filter");
    const auto poses=targets.front().armor_xyza_list();
    require(poses.size()==4,"four plates");
    for (const auto & p:poses) require(p.allFinite(),"nonfinite model");
    require(((poses[0]+poses[2]-poses[1]-poses[3]).head<2>()).norm()<1e-6,"chassis closure");
  }
  a.points.assign(4,cv::Point2f(0,0));
  require(!solver.solve(a),"degenerate quad accepted");
  std::cout << "RMU 2027 detector, pose and four-panel tracking passed\n";
}
