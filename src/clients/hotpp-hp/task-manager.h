#pragma once
#ifndef HP_TASK_MANAGER
#define HP_TASK_MANAGER

#include "device-manager.h"
#include "hotpp-calc.h"

#include <torch/script.h>

#include <future>
#include <iostream>
#include <memory>
#include <vector>

// 顶层调度器：接收InputMessage，按氨基酸类型分组，静态分配到不同设备
class TaskManager {
  public:
    TaskManager(const std::string &model_prefix, torch::ScalarType dtype,
                const std::vector<Amino> &amino_types);
    ~TaskManager() {
        std::cout << "TaskManager destructing..." << std::endl;
        device_managers_.clear();
    }

    auto PrintAllocationInfo() const -> void;
    auto ProcessBatch(std::vector<uds::InputMessage> &&inputs,
                      const std::vector<Amino> &amino_types)
        -> std::vector<uds::OutputMessage>;

  private:
    int device_count_;
    std::string model_prefix_;
    torch::ScalarType dtype_;
    std::vector<Amino> amino_types_;
    std::vector<int> amino_counts_;

    std::vector<std::vector<std::size_t>> inputs_to_device_;
    auto GetDeviceCount() const -> int;
    auto InitializeDeviceManagers() -> void;
    auto BuildStaticMapping() -> void;

    std::vector<std::shared_ptr<DeviceManager>> device_managers_;
};

inline TaskManager::TaskManager(const std::string &model_prefix,
                                torch::ScalarType dtype,
                                const std::vector<Amino> &amino_types)
    : model_prefix_(model_prefix), dtype_(dtype), amino_types_(amino_types) {

    std::cout << "TaskManager initializing..." << std::endl;
    std::cout << "  Amino types: " << amino_types_.size() << std::endl;
    std::cout << "  Model prefix: " << model_prefix_ << std::endl;
    std::cout << "  Precision: " << dtype << std::endl;

    device_count_ = GetDeviceCount();
    BuildStaticMapping();
    InitializeDeviceManagers();
    PrintAllocationInfo();
}

inline auto TaskManager::BuildStaticMapping() -> void {
    std::cout << "\nBuild Static Mapping called" << std::endl;

    amino_counts_ = CountAminos(amino_types_);
    int num_devices = device_count_;

    inputs_to_device_.resize(num_devices);

    // 如果只有一个设备，所有输入都分配给设备0
    if (num_devices == 1) {
        std::cout << "Single device detected, assigning all inputs "
                     "to device 0"
                  << std::endl;
        for (std::size_t i = 0; i < amino_types_.size(); ++i) {
            inputs_to_device_[0].push_back(i);
        }
        std::cout << "Assigned " << amino_types_.size() << " inputs to device 0"
                  << std::endl;
    } else {

        // 统计每种氨基酸类型的出现次数和位置
        std::unordered_map<int, std::vector<std::size_t>> amino_type_to_indices;
        for (std::size_t i = 0; i < amino_types_.size(); ++i) {
            int amino_type = static_cast<int>(amino_types_[i]);
            amino_type_to_indices[amino_type].push_back(i);
        }
        std::cout << "Number of distinct amino types = "
                  << amino_type_to_indices.size() << std::endl;

        // 将氨基酸类型组按大小*原子数的权重降序排序
        std::vector<std::pair<int, std::vector<std::size_t>>> sorted_groups;
        for (const auto &pair : amino_type_to_indices) {
            sorted_groups.emplace_back(pair.first, pair.second);
        }
        std::sort(sorted_groups.begin(), sorted_groups.end(),
                  [](const auto &a, const auto &b) {
                      std::size_t weight_a =
                          a.second.size() * FIXED_ATOM_COUNTS[a.first];
                      std::size_t weight_b =
                          b.second.size() * FIXED_ATOM_COUNTS[b.first];
                      return weight_a > weight_b;
                  });

        std::cout << "Sorted groups (type -> count -> weight): ";
        for (const auto &group : sorted_groups) {
            std::size_t weight =
                group.second.size() * FIXED_ATOM_COUNTS[group.first];
            std::cout << group.first << "(" << group.second.size() << "->"
                      << weight << ") ";
        }
        std::cout << std::endl;

        // 贪心分配：将最大的组分配给当前任务最少的设备
        std::vector<std::size_t> device_loads(num_devices, 0);
        std::cout << "Initial device loads: ";
        for (std::size_t load : device_loads) { std::cout << load << " "; }
        std::cout << std::endl;

        for (const auto &group : sorted_groups) {
            // 找到当前负载最小的设备
            int min_device = 0;
            std::size_t min_load = device_loads[0];
            for (std::size_t i = 1; i < device_loads.size(); ++i) {
                if (device_loads[i] < min_load) {
                    min_load = device_loads[i];
                    min_device = i;
                }
            }

            std::size_t weight =
                group.second.size() * FIXED_ATOM_COUNTS[group.first];
            std::cout << "Assigning amino type " << group.first << " (size "
                      << group.second.size() << ", weight " << weight
                      << ") to device " << min_device << " (current load "
                      << min_load << ")" << std::endl;

            // 将该氨基酸类型的所有输入分配给该设备
            for (std::size_t index : group.second) {
                inputs_to_device_[min_device].push_back(index);
            }

            // 更新设备负载（按权重）
            device_loads[min_device] += weight;
        }

        std::cout << "Final device loads: ";
        for (std::size_t i = 0; i < device_loads.size(); ++i) {
            std::cout << "device " << i << ": " << device_loads[i] << " ";
        }
    }

    std::cout << "\nStatic device load alloc completed." << std::endl;
}

inline auto TaskManager::GetDeviceCount() const -> int {
    if (torch::cuda::is_available()) {
        int num_devices = torch::cuda::device_count();
        std::cout << "  Found " << num_devices << " CUDA device(s)"
                  << std::endl;
        return num_devices;
    } else {
        std::cout << "  CUDA not available, using CPU only" << std::endl;
        return 1; // CPU设备
    }
}

inline auto TaskManager::InitializeDeviceManagers() -> void {
    int num_devices = device_count_;

    device_managers_.resize(num_devices);
    for (int i = 0; i < num_devices; ++i) {
        device_managers_[i] = std::make_shared<DeviceManager>(i);

        // 准备该设备的分配信息
        std::vector<Amino> device_amino_types;
        device_amino_types.reserve(inputs_to_device_[i].size());

        for (auto idx : inputs_to_device_[i]) {
            device_amino_types.push_back(amino_types_[idx]);
        }

        device_managers_[i]->InitializeModels(model_prefix_, dtype_,
                                              device_amino_types);
    }
}

inline auto TaskManager::PrintAllocationInfo() const -> void {
    std::cout << "\n=== Device Information ===" << std::endl;
    for (std::size_t i = 0; i < device_managers_.size(); ++i) {
        std::cout << "  Device " << i << ": "
                  << (i == 0 && !torch::cuda::is_available() ? "CPU" : "GPU")
                  << std::endl;
    }

    std::cout << "\n=== Amino Type Allocation ===" << std::endl;
    for (std::size_t device_id = 0;
         device_id < static_cast<int>(device_managers_.size()); ++device_id) {
        std::cout << "  Device " << device_id << ": ";
        for (auto idx : inputs_to_device_[device_id]) {
            std::cout << idx << " ";
        }
        std::cout << "\n";
    }
    std::cout << "\n=============================" << std::endl;
}

inline auto TaskManager::ProcessBatch(std::vector<uds::InputMessage> &&inputs,
                                      const std::vector<Amino> &amino_types)
    -> std::vector<uds::OutputMessage> {

    if (inputs.empty()) { return {}; }
    if (inputs.size() != amino_types.size()) {
        throw std::runtime_error("Inputs and amino types size mismatch.");
    }

    std::vector<uds::OutputMessage> final_results(inputs.size());

    // 为每个设备创建异步任务，合并三阶段：提交 → 计算 → 等待结果
    std::vector<std::future<void>> device_futures;

    for (std::size_t device_id = 0; device_id < inputs_to_device_.size();
         ++device_id) {
        const auto &device_indices = inputs_to_device_[device_id];
        if (device_indices.empty()) continue;

        auto device_manager = device_managers_[device_id];
        if (!device_manager) continue;

        // 为每个设备创建异步任务
        device_futures.push_back(
            std::async(std::launch::async, [device_manager, &device_indices,
                                            &inputs, &final_results]() {
                // 1. 按device_indices顺序提取输入
                std::vector<uds::InputMessage> device_inputs;
                device_inputs.reserve(device_indices.size());

                for (int idx : device_indices) {
                    device_inputs.push_back(std::move(inputs[idx]));
                }

                // 2. 提交输入
                device_manager->SubmitInputs(std::move(device_inputs));

                // 3. 启动计算并等待结果
                device_manager->StartProcessing();
                auto device_results = device_manager->WaitForCompletion();

                // 4. 将结果放回正确位置
                // device_results顺序与device_inputs顺序一致
                // device_indices[i]是原始全局索引
                for (std::size_t i = 0; i < device_indices.size(); ++i) {
                    std::size_t original_idx = device_indices[i];
                    final_results[original_idx] = device_results[i];
                }
            }));
    }

    // 等待所有设备完成
    for (auto &future : device_futures) { future.get(); }

    return final_results;
}
#endif // HP_TASK_MANAGER
