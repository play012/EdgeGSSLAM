// Thin pybind11 bridge around stella_vslam::system.
//
// Design goals:
//  * zero-copy hand-over of decoded frames (numpy -> cv::Mat header)
//  * the GIL is released for everything that runs inside stella_vslam,
//    so the Python decode / depth / Gaussian-mapping threads keep running
//  * expose just enough of the map (keyframe poses, per-keyframe landmark
//    observations) for the dense Gaussian back-end.

#include <stella_vslam/system.h>
#include <stella_vslam/config.h>
#include <stella_vslam/type.h>
#include <stella_vslam/data/keyframe.h>
#include <stella_vslam/data/landmark.h>
#include <stella_vslam/publish/map_publisher.h>
#include <stella_vslam/publish/frame_publisher.h>

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <opencv2/core.hpp>
#include <spdlog/spdlog.h>

#include <memory>
#include <set>
#include <string>
#include <vector>

namespace py = pybind11;
using u8array = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;

namespace {

cv::Mat as_mat(const u8array& arr) {
    const auto info = arr.request();
    if (info.ndim == 2) {
        return cv::Mat(static_cast<int>(info.shape[0]), static_cast<int>(info.shape[1]), CV_8UC1, info.ptr);
    }
    if (info.ndim == 3 && (info.shape[2] == 3 || info.shape[2] == 1)) {
        return cv::Mat(static_cast<int>(info.shape[0]), static_cast<int>(info.shape[1]),
                       info.shape[2] == 3 ? CV_8UC3 : CV_8UC1, info.ptr);
    }
    throw std::runtime_error("expected HxW or HxWx3 uint8 array");
}

py::array_t<double> mat44_to_np(const stella_vslam::Mat44_t& m) {
    py::array_t<double> out({4, 4});
    auto r = out.mutable_unchecked<2>();
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            r(i, j) = m(i, j);
    return out;
}

class PySystem {
public:
    PySystem(const std::string& config_path, const std::string& vocab_path, const std::string& log_level) {
        spdlog::set_level(spdlog::level::from_str(log_level));
        cfg_ = std::make_shared<stella_vslam::config>(config_path);
        sys_ = std::make_unique<stella_vslam::system>(cfg_, vocab_path);
    }

    void startup() {
        py::gil_scoped_release nogil;
        sys_->startup(true);
    }

    void shutdown() {
        py::gil_scoped_release nogil;
        sys_->shutdown();
    }

    // Returns the camera pose T_wc (camera -> world, 4x4) as stella_vslam's feed_monocular_frame
    // does, or None when tracking failed / is not initialised.
    py::object track(const u8array& img, double timestamp, py::object mask_obj) {
        cv::Mat im = as_mat(img);
        cv::Mat mask;
        u8array mask_arr;
        if (!mask_obj.is_none()) {
            mask_arr = mask_obj.cast<u8array>();
            mask = as_mat(mask_arr);
        }
        std::shared_ptr<stella_vslam::Mat44_t> pose;
        {
            py::gil_scoped_release nogil;
            pose = sys_->feed_monocular_frame(im, timestamp, mask);
        }
        if (!pose) {
            return py::none();
        }
        return mat44_to_np(*pose);
    }

    std::string tracking_state() const {
        return sys_->get_frame_publisher()->get_tracking_state();
    }

    // All live keyframes: (ids[int64 K], timestamps[float64 K], T_cw[K,4,4])
    py::tuple keyframes() const {
        std::vector<std::shared_ptr<stella_vslam::data::keyframe>> kfs;
        std::vector<int64_t> ids;
        std::vector<double> ts;
        std::vector<stella_vslam::Mat44_t, Eigen::aligned_allocator<stella_vslam::Mat44_t>> poses;
        {
            py::gil_scoped_release nogil;
            sys_->get_map_publisher()->get_keyframes(kfs);
            ids.reserve(kfs.size());
            for (const auto& kf : kfs) {
                if (!kf || kf->will_be_erased()) continue;
                ids.push_back(kf->id_);
                ts.push_back(kf->timestamp_);
                poses.push_back(kf->get_pose_cw());
            }
        }
        const auto n = static_cast<py::ssize_t>(ids.size());
        py::array_t<int64_t> ids_np(n);
        py::array_t<double> ts_np(n);
        py::array_t<double> poses_np({n, py::ssize_t(4), py::ssize_t(4)});
        auto pi = ids_np.mutable_unchecked<1>();
        auto pt = ts_np.mutable_unchecked<1>();
        auto pp = poses_np.mutable_unchecked<3>();
        for (py::ssize_t k = 0; k < n; ++k) {
            pi(k) = ids[k];
            pt(k) = ts[k];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    pp(k, i, j) = poses[k](i, j);
        }
        return py::make_tuple(ids_np, ts_np, poses_np);
    }

    // Landmark observations of one keyframe: (uv[N,2] float32 in tracking-image pixels,
    // pos_w[N,3] float64). Used to fix the scale of the monocular depth prediction.
    py::object keyframe_observations(int64_t kf_id) const {
        std::vector<float> uv;
        std::vector<double> xyz;
        bool found = false;
        {
            py::gil_scoped_release nogil;
            std::vector<std::shared_ptr<stella_vslam::data::keyframe>> kfs;
            sys_->get_map_publisher()->get_keyframes(kfs);
            for (const auto& kf : kfs) {
                if (!kf || static_cast<int64_t>(kf->id_) != kf_id) continue;
                found = true;
                const auto lms = kf->get_landmarks();
                const auto& kps = kf->frm_obs_.undist_keypts_;
                for (size_t idx = 0; idx < lms.size() && idx < kps.size(); ++idx) {
                    const auto& lm = lms[idx];
                    if (!lm || lm->will_be_erased()) continue;
                    if (lm->num_observations() < 3) continue;
                    const stella_vslam::Vec3_t p = lm->get_pos_in_world();
                    uv.push_back(kps[idx].pt.x);
                    uv.push_back(kps[idx].pt.y);
                    xyz.push_back(p(0));
                    xyz.push_back(p(1));
                    xyz.push_back(p(2));
                }
                break;
            }
        }
        if (!found) return py::none();
        const auto n = static_cast<py::ssize_t>(uv.size() / 2);
        py::array_t<float> uv_np({n, py::ssize_t(2)});
        py::array_t<double> xyz_np({n, py::ssize_t(3)});
        std::copy(uv.begin(), uv.end(), uv_np.mutable_data());
        std::copy(xyz.begin(), xyz.end(), xyz_np.mutable_data());
        return py::make_tuple(uv_np, xyz_np);
    }

    // All live landmark positions [N,3].
    py::array_t<double> landmarks() const {
        std::vector<double> xyz;
        {
            py::gil_scoped_release nogil;
            std::vector<std::shared_ptr<stella_vslam::data::landmark>> lms;
            std::set<std::shared_ptr<stella_vslam::data::landmark>> local;
            sys_->get_map_publisher()->get_landmarks(lms, local);
            xyz.reserve(lms.size() * 3);
            for (const auto& lm : lms) {
                if (!lm || lm->will_be_erased()) continue;
                const stella_vslam::Vec3_t p = lm->get_pos_in_world();
                xyz.push_back(p(0));
                xyz.push_back(p(1));
                xyz.push_back(p(2));
            }
        }
        py::array_t<double> out({static_cast<py::ssize_t>(xyz.size() / 3), py::ssize_t(3)});
        std::copy(xyz.begin(), xyz.end(), out.mutable_data());
        return out;
    }

    bool loop_BA_is_running() const { return sys_->loop_BA_is_running(); }

    void save_frame_trajectory(const std::string& path, const std::string& fmt) const {
        py::gil_scoped_release nogil;
        sys_->save_frame_trajectory(path, fmt);
    }
    void save_keyframe_trajectory(const std::string& path, const std::string& fmt) const {
        py::gil_scoped_release nogil;
        sys_->save_keyframe_trajectory(path, fmt);
    }
    bool save_map(const std::string& path) const {
        py::gil_scoped_release nogil;
        return sys_->save_map_database(path);
    }

private:
    std::shared_ptr<stella_vslam::config> cfg_;
    std::unique_ptr<stella_vslam::system> sys_;
};

} // namespace

PYBIND11_MODULE(stella_py, m) {
    m.doc() = "Minimal Python bridge to stella_vslam for EdgeGSSLAM";
    py::class_<PySystem>(m, "System")
        .def(py::init<const std::string&, const std::string&, const std::string&>(),
             py::arg("config"), py::arg("vocab"), py::arg("log_level") = "warn")
        .def("startup", &PySystem::startup)
        .def("shutdown", &PySystem::shutdown)
        .def("track", &PySystem::track, py::arg("img"), py::arg("timestamp"), py::arg("mask") = py::none())
        .def("tracking_state", &PySystem::tracking_state)
        .def("keyframes", &PySystem::keyframes)
        .def("keyframe_observations", &PySystem::keyframe_observations, py::arg("kf_id"))
        .def("landmarks", &PySystem::landmarks)
        .def("loop_BA_is_running", &PySystem::loop_BA_is_running)
        .def("save_frame_trajectory", &PySystem::save_frame_trajectory, py::arg("path"), py::arg("format") = "TUM")
        .def("save_keyframe_trajectory", &PySystem::save_keyframe_trajectory, py::arg("path"), py::arg("format") = "TUM")
        .def("save_map", &PySystem::save_map, py::arg("path"));
}
