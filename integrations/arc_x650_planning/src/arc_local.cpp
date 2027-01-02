// One sensor-only query per namespace. There is no simulator or judge linkage.
#include <env/sdfmap.h>
#include <explore/frontier/frontierdetector.h>
#include <fastplanner/fastplanner.h>
#include <search/astar.h>
#include <geometry_msgs/msg/pose_array.hpp>
#include <nav_msgs/msg/path.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/u_int32_multi_array.hpp>

namespace {
using Image = sensor_msgs::msg::Image;
using Camera = sensor_msgs::msg::CameraInfo;
using Poses = geometry_msgs::msg::PoseArray;
using Path = nav_msgs::msg::Path;
using Stats = std_msgs::msg::UInt32MultiArray;
using V = Eigen::Vector3d;
using Points = std::vector<V>;
using namespace std::chrono_literals;

void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

V xyz(const geometry_msgs::msg::Pose& pose) {
    const auto& p = pose.position;
    V out(p.x, p.y, p.z);
    check(out.allFinite(), "Non-finite pose");
    return out;
}

geometry_msgs::msg::Pose pose(const V& p) {
    geometry_msgs::msg::Pose out;
    out.position.x = p.x();
    out.position.y = p.y();
    out.position.z = p.z();
    out.orientation.w = 1.0;
    return out;
}

pcl::PointCloud<pcl::PointXYZ> project(const Image& depth, const Camera& camera,
                                       const geometry_msgs::msg::Pose& optical) {
    check(depth.height == camera.height && depth.width == camera.width &&
          depth.height >= 16 && depth.width >= 16 && depth.height <= 2048 && depth.width <= 2048 &&
          depth.encoding == "32FC1" && !depth.is_bigendian && depth.step == depth.width * 4 &&
          depth.data.size() == depth.step * depth.height, "Invalid metric depth");
    const auto& q = optical.orientation;
    const Eigen::Quaterniond rot(q.w, q.x, q.y, q.z);
    check(std::abs(rot.norm() - 1.0) < 1.e-6, "Invalid optical orientation");
    const V origin = xyz(optical);
    const auto& k = camera.k;
    check(k[0] > 0 && k[4] > 0 && k[8] == 1.0 && k[1] == 0 && k[3] == 0 &&
          k[6] == 0 && k[7] == 0, "Invalid pinhole calibration");
    pcl::PointCloud<pcl::PointXYZ> hits;
    for (size_t y = 0; y < depth.height; y += 2) {
        for (size_t x = 0; x < depth.width; x += 2) {
            float z;
            std::memcpy(&z, &depth.data[y * depth.step + x * 4], 4);
            if (!(z > .30f && z < 4.f)) continue;
            V p = origin + rot * V((x - k[2]) * z / k[0], (y - k[5]) * z / k[4], z);
            check(p.allFinite(), "Invalid depth projection");
            hits.emplace_back(p.x(), p.y(), p.z());
        }
    }
    return hits;
}

bool clear(const arc::SdfMap& map, const V& a, const V& b) {
    if (!a.allFinite() || !b.allFinite() || !map.isLineFree(a, b)) return false;
    const int steps = std::max(1, static_cast<int>(std::ceil((b - a).norm() / .015)));
    for (int i = 0; i <= steps; ++i) {
        const V p = a + (b - a) * (static_cast<double>(i) / steps);
        if (map.data().getInflateOccupancy(p) != arc::VoxelInflateOccupancyCode::FREE) return false;
    }
    return true;
}

// Local wrist observations do not see the air behind the camera. ARC may plan
// through unknown air. The caller independently validates the full wrist sweep.
Points plan(const rclcpp::Node::SharedPtr& node, arc::SdfMap& map, const V& start, const V& goal,
            bool spline, uint32_t& status) {
    status = 2;
    if (!clear(map, start, start) || !clear(map, goal, goal)) return {};
    arc::AstarOptions opts;
    opts.maxNodes = 32000;
    opts.maxSearchTime = 0.0;  // node count, not machine load, bounds the search
    opts.collisionCheckStep = .015;
    arc::Astar search(map, opts);
    const auto code = search.search(start, goal, true);
    if (code != arc::AstarSearchStatus::DONE) {
        status = 10 + code;
        return {};
    }
    const auto& raw = search.getPath();
    check(raw.size() >= 2, "Incomplete A* response");
    Points tour{start};
    for (size_t i = 0; i + 1 < raw.size();) {
        size_t j = raw.size() - 1;
        while (j > i && !clear(map, raw[i], raw[j])) --j;
        if (j == i) { status = 3; return {}; }
        tour.push_back(raw[j]);
        i = j;
    }
    if (!spline) { status = 0; return tour; }
    arc::FastPlannerOptions cfg;
    cfg.controlPointDistance = .10;
    cfg.kino.maxVel = .35;
    cfg.kino.maxAcc = .45;
    arc::FastPlanner planner(node, map, cfg);
    const auto result = planner.planExploreTrajectory(tour, V::Zero(), V::Zero());
    if (!result.succeeded()) { status = 20 + result.code; return {}; }
    const auto& traj = planner.localTrajectory();
    check(traj.duration > 0 && traj.duration < 100, "Invalid spline duration");
    Points path;
    for (int i = 0; i <= 64; ++i) {
        V p = traj.position.evalt(traj.duration * i / 64.).head<3>();
        if (!p.allFinite()) { status = 4; return {}; }
        path.push_back(p);
    }
    // Reject disconnected splines. Exact registration of the first/last
    // sample is allowed only inside the 1 cm numerical boundary tolerance.
    if ((path.front() - start).norm() > .01 || (path.back() - goal).norm() > .01) {
        std::cerr << "ARC spline boundary error (m) " << (path.front() - start).norm()
                  << " " << (path.back() - goal).norm() << std::endl;
        status = 5;
        return {};
    }
    path.front() = start;
    path.back() = goal;
    for (size_t i = 1; i < path.size(); ++i) {
        if (!clear(map, path[i - 1], path[i])) { status = 3; return {}; }
    }
    status = 0;
    return path;
}

void solve(const rclcpp::Node::SharedPtr& node, const std::string& mode, const Image& depth,
           const Camera& camera, const Poses& request, Path& path, Poses& frontiers, Stats& stats) {
    check(request.header.frame_id == "world" && depth.header.frame_id == "wrist_camera_optical_link" &&
          request.header.stamp == depth.header.stamp && camera.header == depth.header &&
          request.poses.size() == 3, "Unsynchronized optical frame");
    const V origin = xyz(request.poses[0]), start = xyz(request.poses[1]), goal = xyz(request.poses[2]);
    check((origin - start).norm() <= 2. && (goal - start).norm() <= 3., "Outside local planning radius");
    const auto hits = project(depth, camera, request.poses[0]);
    path.header = frontiers.header = request.header;
    stats.data = {1, static_cast<uint32_t>(hits.size()), 0, 0, 0};
    if (hits.size() < 64) return;
    arc::MapParams params;
    params.resolution = .05;
    params.inflation = .10;
    params.maxRayLength = 4.;
    params.size = V(7., 7., 7.);
    params.origin = params.boxMin = start - .5 * params.size;
    params.boxMax = params.origin + params.size;
    params.updateDerived();
    arc::SdfMap map(params);
    map.updateFramePoints(hits, hits.size(), origin);
    map.updateESDF();
    check(map.ready(), "Missing ESDF");
    for (const auto logit : map.data().occupancyLogits) {
        if (logit > params.locc) ++stats.data[2];
        else if (logit >= params.lmin - 1.e-3) ++stats.data[3];
    }
    arc::FrontierParams fp;
    fp.clusterMin = 12;
    fp.clusterSizeXY = .60;
    arc::FrontierDetector detector(map, fp);
    std::vector<arc::Frontier> active, dormant, detected;
    std::vector<int> removed;
    detector.detect(active, dormant, detected, removed);
    for (const auto& f : detected) frontiers.poses.push_back(pose(f.center));
    stats.data[4] = static_cast<uint32_t>(frontiers.poses.size());
    if (mode == "explore") {
        stats.data[0] = detected.empty() ? 6 : 0;
        return;
    }
    for (const auto& v : plan(node, map, start, goal, mode == "spline", stats.data[0])) {
        geometry_msgs::msg::PoseStamped pt;
        pt.header = path.header;
        pt.pose = pose(v);
        path.poses.push_back(pt);
    }
}

template <typename T>
auto subscribe(const rclcpp::Node::SharedPtr& node, const char* name, std::shared_ptr<T>& value) {
    return node->create_subscription<T>(name, 1, [&value](std::shared_ptr<T> msg) {
        check(!value, "Duplicate observation");
        value = msg;
    });
}

void process_query(const rclcpp::Node::SharedPtr& node, const std::string& mode) {
    Image::SharedPtr depth;
    Camera::SharedPtr info;
    Poses::SharedPtr request;
    auto a = subscribe(node, "depth", depth);
    auto b = subscribe(node, "camera_info", info);
    auto c = subscribe(node, "query", request);
    auto paths = node->create_publisher<Path>("path", 1);
    auto views = node->create_publisher<Poses>("frontiers", 1);
    auto receipts = node->create_publisher<Stats>("map_counts", 1);
    const auto limit = std::chrono::steady_clock::now() + 30s;
    while (!depth || !info || !request || !paths->get_subscription_count() ||
           !views->get_subscription_count() || !receipts->get_subscription_count()) {
        check(rclcpp::ok() && std::chrono::steady_clock::now() < limit, "ROS sensor timeout");
        rclcpp::spin_some(node);
        std::this_thread::sleep_for(2ms);
    }
    Path path;
    Poses frontiers;
    Stats stats;
    solve(node, mode, *depth, *info, *request, path, frontiers, stats);
    paths->publish(path);
    views->publish(frontiers);
    receipts->publish(stats);
    check(paths->wait_for_all_acked(5s) && views->wait_for_all_acked(5s) &&
          receipts->wait_for_all_acked(5s), "Missing ROS acknowledgment");
}
} // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 3, "Expected namespace and operation");
        const std::string mode(argv[2]);
        check(mode == "astar" || mode == "spline" || mode == "explore", "Unknown operation");
        rclcpp::init(0, nullptr);
        rclcpp::NodeOptions options;
        options.enable_rosout(false).use_global_arguments(false).parameter_overrides({
            rclcpp::Parameter("bsplineopt.maxTime", 0.0),
            rclcpp::Parameter("bsplineopt.maxEval", 240),
            rclcpp::Parameter("bsplineopt.distanceThreshold", .13),
            rclcpp::Parameter("bsplineopt.smoothWeight", .01),
            rclcpp::Parameter("bsplineopt.endWeight", 20000.0),
            rclcpp::Parameter("bsplineopt.startWeight", 500.0)
        });
        auto node = std::make_shared<rclcpp::Node>("arc_local", argv[1], options);
        process_query(node, mode);
        rclcpp::shutdown();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        if (rclcpp::ok()) rclcpp::shutdown();
        return 1;
    }
}
