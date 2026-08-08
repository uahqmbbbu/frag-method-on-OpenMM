#pragma once
#ifndef EEGMFCC_CALC_H_
#define EEGMFCC_CALC_H_

#include "calculator.h"
#include "info.h"
#include "ini.h"

#include <vector>

class EEGMFCCCalculator : public Calculator {
  public:
    EEGMFCCCalculator(const toolkit::INIsetup &ini_outside,
                      const toolkit::Topology &topo_outside);
    ~EEGMFCCCalculator();

    auto Initialize() -> void override;
    auto Execute(const std::vector<double> &box, const double *pos_ptr,
                 double *force_ptr, bool need_energy, bool need_force)
        -> double override;

  private:
    // inisetup中得到
    toolkit::INIsetup ini;
    const int &port = ini.port;
    const int &num_clients = ini.num_clients;
    const std::vector<std::string> &client_models = ini.client_models;
    const std::vector<int> &model_threads = ini.model_threads;
    const std::vector<int> &calc_threads = ini.calc_threads;
    const std::vector<toolkit::Region> regions = ini.regions;
    const std::vector<std::map<int, int>> client_type_map = ini.client_type_map;

    const bool pbc = ini.pbc;
    const double cutoff = ini.cutoff;

    // topo中得到
    toolkit::Topology topo;
    const int &N = topo.n;
    std::vector<std::string> names = topo.names;
    const std::vector<int> &residues = topo.res_idx;
    const std::vector<int> &type = topo.type;
    const std::vector<double> &charges = topo.charge;
    const std::vector<double> &epsilon = topo.epsilon;
    const std::vector<double> &sigma = topo.sigma;

    const std::vector<std::array<int, 2>> &expair = topo.expair;
    const std::vector<double> &expair_charge_prod = topo.expair_charge_prod;
    const std::vector<double> &expair_epsilon = topo.expair_epsilon;
    const std::vector<double> &expair_sigma = topo.expair_sigma;

    int listen_fd;
    std::vector<int> connections;
    auto InitClient() -> void;

    std::vector<double> qq_table;
    std::vector<double> lj1;
    std::vector<double> lj2;
    std::vector<double> lj3;
    std::vector<double> lj4;
    auto PreCalc() -> void;

    std::vector<std::vector<int>> maptype;
    auto PreMap() -> void;

    std::vector<std::vector<int>> frag_atom;
    std::vector<std::vector<std::array<int, 2>>> exclusion;
    auto PreFrag() -> void;

    // 正式计算
    auto PrepareBasicInput(const std::vector<int> &frag_idx, const vec3 *pos,
                           const int client_idx)
        -> std::tuple<std::vector<int>, std::vector<double>, std::vector<int>>;
    auto FindAtominNames(const int frag_idx, const std::vector<int> &frag,
                         const std::string name) -> int;
    auto AddHydrogen(const vec3 pos_main, const vec3 pos_con,
                     const double length) -> std::array<double, 3>;
    auto AddPrevHydrogen(const vec3 *pos, const int res_main,
                         const int res_prev) -> std::array<double, 3>;
    auto AddPostHydrogen(const vec3 *pos, const int res_main,
                         const int res_post) -> std::array<double, 3>;

    // coul/lj
    auto ComputePair(const double rsq, const double qq_prod, const double lj1,
                     const double lj2, const double lj3, const double lj4)
        -> std::array<double, 2>;
    auto ComputePairNoCutoff(const vec3 *pos, const int idxi, const int idxj,
                             const double cutoff)
        -> std::tuple<bool, double, std::vector<double>>;
    auto ComputePairCutoff(const vec3 *pos, const int idxi, const int idxj,
                           const double cutoff)
        -> std::tuple<bool, double, std::vector<double>>;
};

#endif
