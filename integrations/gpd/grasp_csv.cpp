// Export upstream GPD predictions for the Harness. The input cloud is optical XYZ in metres.
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <gpd/grasp_detector.h>

int main(int argc, char** argv) {
  if (argc != 4 && argc != 5) {
    std::cerr << "Usage: ambench-gpd CONFIG CLOUD.pcd OUTPUT.csv [SAMPLES.xyz]\n";
    return 2;
  }
  Eigen::Matrix3Xd viewpoints = Eigen::Matrix3Xd::Zero(3, 1);
  gpd::util::Cloud cloud(argv[2], viewpoints);
  if (cloud.getCloudOriginal()->empty()) {
    std::cerr << "Empty input cloud\n";
    return 2;
  }
  if (argc == 5) {
    std::ifstream file(argv[4]);
    std::vector<Eigen::Vector3d> samples;
    Eigen::Vector3d point;
    while (file >> point.x() >> point.y() >> point.z()) {
      samples.push_back(point);
    }
    if (samples.empty()) {
      std::cerr << "No target sample points\n";
      return 2;
    }
    Eigen::Matrix3Xd data(3, samples.size());
    for (std::size_t i = 0; i < samples.size(); ++i) {
      data.col(i) = samples[i];
    }
    cloud.setSamples(data);
  }
  gpd::GraspDetector detector(argv[1]);
  detector.preprocessPointCloud(cloud);
  auto grasps = detector.detectGrasps(cloud);
  std::stable_sort(grasps.begin(), grasps.end(),
                   [](const auto& a, const auto& b) { return a->getScore() > b->getScore(); });
  std::ofstream out(argv[3]);
  out << std::setprecision(12);
  for (const auto& grasp : grasps) {
    const auto tip = (grasp->getPosition()
        + (grasp->getTop() - grasp->getBottom()) * grasp->getApproach()).eval();
    const auto& frame = grasp->getOrientation();
    out << tip[0] << ',' << tip[1] << ',' << tip[2];
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        out << ',' << frame(row, col);
      }
    }
    out << ',' << grasp->getScore() << ',' << grasp->getGraspWidth();
    out << '\n';
  }
  return out ? 0 : 2;
}
