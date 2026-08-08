#pragma once
#ifndef HOTPP_WORKER
#define HOTPP_WORKER

#include "uds.h"
#include "unit.h"

#include <torch/cuda.h>
#include <torch/script.h>

#include <condition_variable>
#include <future>
#include <mutex>
#include <thread>

struct TaskPackage {
    uds::InputMessage input;
    std::promise<uds::OutputMessage> res_promise;

    TaskPackage(uds::InputMessage &&in, std::promise<uds::OutputMessage> &&pr)
        : input(std::move(in)), res_promise(std::move(pr)) {}
};

// 每个实例管理一个模型、一个线程、一个设备
class ModelWorker {
  public:
    ModelWorker(int id, const std::string &model_path, torch::Device device,
                torch::ScalarType dtype, double efactor, double ffactor,
                int comp_size);

    ~ModelWorker();

    void AcceptTasks(std::vector<TaskPackage> &tasks);

  private:
    int id_;

    torch::Device device_;
    torch::ScalarType dtype_;
    torch::jit::script::Module module_;
    double cutoff_;
    double energy_factor_;
    double forces_factor_;
    int compute_size_;

    std::vector<TaskPackage> incoming_queue_; // 待交换桶
    std::vector<TaskPackage> active_queue_;   // 正在算桶

    std::vector<torch::Tensor> all_coords;
    std::vector<torch::Tensor> all_numbers;
    std::vector<int64_t> all_idx_i, all_idx_j;
    std::vector<int64_t> batch_ids;

    std::mutex mtx_;
    std::condition_variable cv_;
    std::thread worker_thread_;
    bool stop_;

    auto PrepareInputDict() -> torch::Dict<std::string, torch::Tensor>;
    auto Run() -> void;
};

inline ModelWorker::ModelWorker(int id, const std::string &model_path,
                                torch::Device device, torch::ScalarType dtype,
                                double efactor, double ffactor, int comp_size)
    : id_(id), device_(device), dtype_(dtype), stop_(false),
      energy_factor_(efactor), forces_factor_(ffactor),
      compute_size_(comp_size) {
    try {
        // 加载模型
        auto raw_module = torch::jit::load(model_path);
        cutoff_ = raw_module.attr("cutoff").toTensor().item<double>();

        raw_module.to(device, dtype);
        raw_module.eval();
        module_ = torch::jit::optimize_for_inference(raw_module);

        std::cout << "Worker " << id_ << " model: " << model_path
                  << " loaded on " << device_ << ", cutoff = " << cutoff_;
        if (device.is_cuda()) { std::cout << ", using CUDA stream"; }
        std::cout << std::endl;
    } catch (const c10::Error &e) {
        std::cerr << "Error loading model: " << e.msg() << std::endl;
    }

    incoming_queue_.reserve(compute_size_);
    active_queue_.reserve(compute_size_);

    all_coords.reserve(compute_size_);
    all_numbers.reserve(compute_size_);
    all_idx_i.reserve(compute_size_ * 50);
    all_idx_j.reserve(compute_size_ * 50);
    batch_ids.reserve(compute_size_ * 50);

    // 启动工作线程
    worker_thread_ = std::thread(&ModelWorker::Run, this);
}

inline ModelWorker::~ModelWorker() {
    std::cout << "ModelWorker thread " << id_ << " destructing..." << std::endl;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        stop_ = true;
    }
    cv_.notify_all();

    if (worker_thread_.joinable()) {
        std::cout << "ModelWorker thread " << id_ << " joining..." << std::endl;
        worker_thread_.join();
    }
    std::cout << "ModelWorker thread " << id_ << " joined." << std::endl;
}

inline auto ModelWorker::AcceptTasks(std::vector<TaskPackage> &tasks) -> void {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        // 核心性能点：O(1) 时间交换指针，主线程的 tasks 瞬间变空
        incoming_queue_.swap(tasks);
    }
    cv_.notify_one(); // 铃声：开工！
}

inline auto
ModelWorker::PrepareInputDict() -> torch::Dict<std::string, torch::Tensor> {
    int64_t total_atoms = 0;
    for (const auto &task : active_queue_) { total_atoms += task.input.n; }

    int64_t current_atom_offset = 0;

    for (int b = 0; b < active_queue_.size(); ++b) {
        auto &msg = active_queue_[b].input;
        int64_t n = msg.n;

        // 1. 处理坐标和原子序号
        auto c = torch::from_blob(msg.coord.data(), {n, 3}, torch::kDouble)
                     .to(device_, dtype_);
        all_coords.push_back(c * toolkit::unit::NANOMETER2ANGSTROM);

        auto z = torch::from_blob(msg.type.data(), {n}, torch::kInt)
                     .to(device_, torch::kInt64);
        all_numbers.push_back(z);

        // 2. CPU 侧邻居搜索 (带偏移量)
        const double cutoff_sq = cutoff_ * cutoff_;
        for (int64_t i = 0; i < n; ++i) {
            batch_ids.push_back(b); // 记录每个原子属于 batch 里的哪个数据
            for (int64_t j = 0; j < n; ++j) {
                if (i == j) continue;

                double dx = msg.coord[i * 3 + 0] - msg.coord[j * 3 + 0];
                double dy = msg.coord[i * 3 + 1] - msg.coord[j * 3 + 1];
                double dz = msg.coord[i * 3 + 2] - msg.coord[j * 3 + 2];
                double r2 = dx * dx + dy * dy + dz * dz;

                if (r2 < cutoff_sq) {
                    // 核心：加上偏移量，保证全局索引唯一
                    all_idx_i.push_back(i + current_atom_offset);
                    all_idx_j.push_back(j + current_atom_offset);
                }
            }
        }
        current_atom_offset += n;
    }

    // 3. 将所有数据一次性推向 GPU
    auto coords_tensor = torch::cat(all_coords, 0).set_requires_grad(true);
    auto numbers_tensor = torch::cat(all_numbers, 0);
    auto idxi_tensor =
        torch::tensor(all_idx_i, torch::device(device_).dtype(torch::kInt64));
    auto idxj_tensor =
        torch::tensor(all_idx_j, torch::device(device_).dtype(torch::kInt64));
    auto batch_tensor =
        torch::tensor(batch_ids, torch::device(device_).dtype(torch::kInt64));

    // 4. 构造输入 Dict
    torch::Dict<std::string, torch::Tensor> batch_data;
    batch_data.insert("coordinate", coords_tensor);
    batch_data.insert("atomic_number", numbers_tensor);
    batch_data.insert("idx_i", idxi_tensor);
    batch_data.insert("idx_j", idxj_tensor);
    batch_data.insert("ghost_neigh", idxj_tensor); // 非周期性
    batch_data.insert("batch", batch_tensor);

    return batch_data;
}

inline auto ModelWorker::Run() -> void {
    // 线程内部设置 CUDA设备？
    if (device_.is_cuda()) { // setup
    }

    while (true) {
        // 快速交换数据
        {
            std::unique_lock<std::mutex> lock(mtx_);
            cv_.wait(lock,
                     [this] { return !incoming_queue_.empty() or stop_; });

            if (stop_ and incoming_queue_.empty()) {
                std::cout << "Worker thread " << id_ << " exiting loop."
                          << std::endl;
                break;
            }
            active_queue_.swap(incoming_queue_);
        }

        if (!active_queue_.empty()) {
            auto batch_data = PrepareInputDict();

            // 推理
            std::vector<std::string> props_vec = {"energy", "forces"};
            auto props = c10::List<std::string>(props_vec);
            auto result =
                module_.forward({batch_data, props, false}).toGenericDict();

            auto energy = result.at("energy_p").toTensor();
            auto forces = result.at("forces_p").toTensor();

            energy = energy * energy_factor_;
            forces = forces * forces_factor_;

            auto energy_out =
                energy.to(torch::kCPU, torch::kFloat64).contiguous();
            auto forces_out =
                forces.to(torch::kCPU, torch::kFloat64).contiguous();

            int64_t atom_cursor = 0;
            for (int b = 0; b < active_queue_.size(); ++b) {

                uds::OutputMessage res;
                res.n = active_queue_[b].input.n;
                res.energy = energy_out[b].item<double>();
                res.force.reserve(3 * res.n);

                // 切片获取该数据的力
                auto f_slice = forces_out.narrow(0, atom_cursor, res.n);
                res.force.assign(static_cast<double *>(f_slice.data_ptr()),
                                 static_cast<double *>(f_slice.data_ptr()) +
                                     res.n * 3);

                auto prom = std::move(active_queue_[b].res_promise);
                try {
                    prom.set_value(std::move(res));
                } catch (const std::future_error &e) {}
                atom_cursor += res.n;
            }

            all_coords.clear();
            all_numbers.clear();
            all_idx_i.clear();
            all_idx_j.clear();
            batch_ids.clear();

            active_queue_.clear();
        }
    }
}
#endif
