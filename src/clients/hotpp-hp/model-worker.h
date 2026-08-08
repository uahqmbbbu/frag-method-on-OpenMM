#pragma once
#ifndef HP_MODEL_WORKER
#define HP_MODEL_WORKER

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

    std::mutex mtx_;
    std::condition_variable cv_;
    std::thread worker_thread_;
    bool stop_;

    auto PrepareInputDict(int batch_start, int batch_end)
        -> torch::Dict<std::string, torch::Tensor>;
    auto Run() -> void;
};

inline ModelWorker::ModelWorker(int id, const std::string &model_path,
                                torch::Device device, torch::ScalarType dtype,
                                double efactor, double ffactor, int comp_size)
    : id_(id), device_(device), dtype_(dtype), stop_(false),
      energy_factor_(efactor), forces_factor_(ffactor),
      compute_size_(comp_size) { // 直接使用传入的配置值，DeviceManager已做验证
    try {
        // 加载模型
        auto raw_module = torch::jit::load(model_path);
        cutoff_ = raw_module.attr("cutoff").toTensor().item<double>();

        raw_module.to(device, dtype);
        raw_module.eval();
        module_ = torch::jit::optimize_for_inference(raw_module);

        std::cout << "Worker " << id_ << " model: " << model_path
                  << " loaded on " << device_ << ", cutoff = " << cutoff_;
        std::cout << std::endl;
    } catch (const c10::Error &e) {
        std::cerr << "Error loading model: " << e.msg() << std::endl;
    }

    incoming_queue_.reserve(compute_size_);
    active_queue_.reserve(compute_size_);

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

    if (worker_thread_.joinable()) { worker_thread_.join(); }
    std::cout << "ModelWorker thread " << id_ << " destructed." << std::endl;
}

inline auto ModelWorker::AcceptTasks(std::vector<TaskPackage> &tasks) -> void {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        // 核心性能点：O(1) 时间交换指针，主线程的 tasks 瞬间变空
        incoming_queue_.swap(tasks);
    }
    cv_.notify_one(); // 铃声：开工！
}

inline auto ModelWorker::PrepareInputDict(int batch_start, int batch_end)
    -> torch::Dict<std::string, torch::Tensor> {

    // 第一遍：计算总原子数和总邻居对数
    int64_t total_atoms = 0;
    int64_t total_pairs = 0;
    for (int b = batch_start; b < batch_end; ++b) {
        auto &msg = active_queue_[b].input;
        int64_t n = msg.n;
        total_atoms += n;

        // 计算距离矩阵以统计邻居对数
        auto coords_cpu =
            torch::from_blob(msg.coord.data(), {n, 3}, torch::kDouble);
        auto coords_device = coords_cpu.to(device_, dtype_);

        auto dist_matrix =
            torch::cdist(coords_device, coords_device, 2.0); // L2距离
        auto dist_sq = dist_matrix * dist_matrix;            // 平方距离

        auto cutoff_sq_tensor = torch::tensor(
            cutoff_ * cutoff_, torch::device(device_).dtype(dtype_));
        auto mask = dist_sq < cutoff_sq_tensor;

        // 排除对角线 (i == j)
        auto eye_mask =
            torch::eye(n, torch::device(device_).dtype(torch::kBool));
        mask = mask & ~eye_mask;

        total_pairs += mask.sum().item<int64_t>();
    }

    // 预分配最终张量
    auto coords_tensor =
        torch::empty({total_atoms, 3}, torch::device(device_).dtype(dtype_));
    auto numbers_tensor = torch::empty(
        {total_atoms}, torch::device(device_).dtype(torch::kInt64));
    auto idxi_tensor = torch::empty(
        {total_pairs}, torch::device(device_).dtype(torch::kInt64));
    auto idxj_tensor = torch::empty(
        {total_pairs}, torch::device(device_).dtype(torch::kInt64));
    auto batch_tensor = torch::empty(
        {total_atoms}, torch::device(device_).dtype(torch::kInt64));

    // 第二遍：填充数据
    int64_t atom_offset = 0;
    int64_t pair_offset = 0;
    int batch_local_index = 0;

    for (int b = batch_start; b < batch_end; ++b) {
        auto &msg = active_queue_[b].input;
        int64_t n = msg.n;

        // 坐标转换并填充
        auto coords_cpu =
            torch::from_blob(msg.coord.data(), {n, 3}, torch::kDouble);
        auto coords_device = coords_cpu.to(device_, dtype_);
        auto coords_converted =
            coords_device * toolkit::unit::NANOMETER2ANGSTROM;
        coords_tensor.slice(0, atom_offset, atom_offset + n)
            .copy_(coords_converted);

        // 原子序填充
        auto z = torch::from_blob(msg.type.data(), {n}, torch::kInt)
                     .to(device_, torch::kInt64);
        numbers_tensor.slice(0, atom_offset, atom_offset + n).copy_(z);

        // 邻居搜索
        auto dist_matrix = torch::cdist(coords_device, coords_device, 2.0);
        auto dist_sq = dist_matrix * dist_matrix;

        auto cutoff_sq_tensor = torch::tensor(
            cutoff_ * cutoff_, torch::device(device_).dtype(dtype_));
        auto mask = dist_sq < cutoff_sq_tensor;

        auto eye_mask =
            torch::eye(n, torch::device(device_).dtype(torch::kBool));
        mask = mask & ~eye_mask;

        auto indices = torch::nonzero(mask); // 形状: [K, 2]

        if (indices.size(0) > 0) {
            auto idx_i = indices.select(1, 0) + atom_offset;
            auto idx_j = indices.select(1, 1) + atom_offset;

            // 直接拷贝到预分配张量的对应位置
            idxi_tensor.slice(0, pair_offset, pair_offset + indices.size(0))
                .copy_(idx_i);
            idxj_tensor.slice(0, pair_offset, pair_offset + indices.size(0))
                .copy_(idx_j);
        }

        // 批次ID填充
        batch_tensor.slice(0, atom_offset, atom_offset + n)
            .fill_(batch_local_index);

        // 更新偏移量
        pair_offset += indices.size(0);
        atom_offset += n;
        batch_local_index++;
    }

    // 设置坐标张量需要梯度
    coords_tensor.set_requires_grad(true);

    // 构造输入 Dict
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
            int total_tasks = active_queue_.size();
            int processed = 0;

            // 分批处理循环
            while (processed < total_tasks) {
                // 确定当前批次大小
                int batch_end =
                    std::min(processed + compute_size_, total_tasks);
                int batch_size = batch_end - processed;

                // 准备当前批次的输入数据
                auto batch_data = PrepareInputDict(processed, batch_end);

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

                // 处理当前批次的结果
                int64_t atom_cursor = 0;
                for (int b = processed; b < batch_end; ++b) {
                    uds::OutputMessage res;
                    res.n = active_queue_[b].input.n;
                    res.energy = energy_out[b - processed].item<double>();
                    res.force.reserve(3 * res.n);

                    // 切片获取该数据的力
                    auto f_slice = forces_out.narrow(0, atom_cursor, res.n);
                    res.force.assign(static_cast<double *>(f_slice.data_ptr()),
                                     static_cast<double *>(f_slice.data_ptr()) +
                                         res.n * 3);

                    auto prom = std::move(active_queue_[b].res_promise);
                    try {
                        prom.set_value(std::move(res));
                    } catch (const std::future_error &e) {
                        std::cerr << "Worker " << id_
                                  << ": Failed to set promise for task " << b
                                  << std::endl;
                    }
                    atom_cursor += res.n;
                }

                // 更新处理进度
                processed = batch_end;

                // 注意：这里不清空临时数据，因为PrepareInputDict会自己清空
                // 但需要确保下一批开始时临时数据是干净的
            }

            // 所有批次处理完成，清空active_queue_
            active_queue_.clear();
        }
    }
}
#endif
