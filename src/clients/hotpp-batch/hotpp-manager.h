#pragma once
#include <cstddef>
#ifndef HOTPP_MANAGER
#define HOTPP_MANAGER

#include "hotpp-calc.h"
#include "hotpp-worker.h"

class ModelManager {
  public:
    ModelManager(const std::string &model_prefix, torch::Device device,
                 torch::ScalarType dtype,
                 const std::vector<int> &system_amino_counts);

    auto PredictBatch(std::vector<uds::InputMessage> &inputs,
                      const std::vector<Amino> &amino_types)
        -> std::vector<uds::OutputMessage>;

  private:
    std::vector<int> amino_counts_;
    std::vector<std::unique_ptr<ModelWorker>> workers_;
    std::vector<TaskPackage>
        dispatcher_bins_[static_cast<int>(Amino::COUNT)]; // 为每模型准备的缓冲
};

inline ModelManager::ModelManager(const std::string &model_prefix,
                                  torch::Device device, torch::ScalarType dtype,
                                  const std::vector<int> &system_amino_counts)
    : amino_counts_(system_amino_counts) {

    // enable the optimize of torch.script
    torch::jit::GraphOptimizerEnabledGuard guard{true};
    torch::jit::setGraphExecutorOptimize(true);

    std::vector<std::string> model_paths;
    model_paths.reserve(static_cast<int>(Amino::COUNT));
    for (const auto &name : AMINONAMES) {
        model_paths.emplace_back(model_prefix + name + ".pt");
    }

    for (int i = 0; i < model_paths.size(); ++i) {
        torch::Device dev = (device.is_cuda())
                                ? torch::Device(torch::kCUDA, device.index())
                                : torch::Device(torch::kCPU);
        workers_.push_back(std::make_unique<ModelWorker>(
            i, model_paths[i], dev, dtype, ModelFactors[i][0],
            ModelFactors[i][1], amino_counts_[i]));
    }
}

inline auto ModelManager::PredictBatch(std::vector<uds::InputMessage> &inputs,
                                       const std::vector<Amino> &amino_types)
    -> std::vector<uds::OutputMessage> {
    std::size_t n = inputs.size();
    std::vector<std::future<uds::OutputMessage>> all_futures;
    all_futures.reserve(n);

    // 将 InputMessage 分发至缓冲篮子里
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        auto &msg = inputs[i];
        auto prom = std::promise<uds::OutputMessage>();
        all_futures.push_back(prom.get_future());

        int model_id = static_cast<int>(amino_types[i]);

        // 扔进对应的篮子 (TaskPackage)
        dispatcher_bins_[model_id].emplace_back(std::move(msg),
                                                std::move(prom));
    }

    // 2. 批量交换 (Swap) 并通知开工
    for (int i = 0; i < workers_.size(); ++i) {
        if (!dispatcher_bins_[i].empty()) {
            workers_[i]->AcceptTasks(dispatcher_bins_[i]);
            // 执行完 accept_tasks 后，dispatcher_bins_[i] 已经被 swap
            // 为空，容量(Capacity)保留
        }
    }

    // 3. 阻塞式顺次收集结果，确保顺序与输入一致
    std::vector<uds::OutputMessage> results;
    results.reserve(n);
    for (int i = 0; i < n; ++i) { results.push_back(all_futures[i].get()); }

    for (auto &bin : dispatcher_bins_) { bin.clear(); }

    return results;
}
#endif
