#pragma once
#ifndef INFO_H_
#define INFO_H_

#include <array>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include <fstream>
#include <iostream>
#include <sstream>

namespace toolkit {
template <typename T, typename M>
auto ExtractMember(const std::vector<T> &vec, M T::*member) -> std::vector<M> {
    std::vector<M> out;
    out.reserve(vec.size());
    for (const auto &x : vec) { out.push_back(x.*member); }
    return out;
}

template <typename T, typename... Ms>
auto ExtractMembers(const std::vector<T> &vec,
                    Ms T::*...members) -> std::tuple<std::vector<Ms>...> {
    return std::make_tuple(ExtractMember(vec, members)...);
}

static const std::map<std::string, int> Element2TypeMap = {
    {"H", 1},  {"C", 6},  {"N", 7},   {"O", 8}, {"Na", 11},
    {"P", 15}, {"S", 16}, {"Cl", 17}, {"K", 19}};

class AtomInfo {
  public:
    AtomInfo() {}
    ~AtomInfo() = default;
    auto Element2Type() -> void { type = Element2TypeMap.at(element); }

    int index;
    int res_idx;
    int type;
    double charge;
    double epsilon;
    double sigma;

    std::string name;
    std::string element;
    std::string res_name;
    std::string chain;
};

inline auto
ReadSystemInfo(const std::string info_file) -> std::vector<AtomInfo> {
    std::vector<AtomInfo> info;
    std::ifstream info_stream(info_file);
    std::string line;
    std::getline(info_stream, line);
    std::getline(info_stream, line);
    while (std::getline(info_stream, line)) {
        AtomInfo info_;
        info_.index = std::stoull(line.substr(0, 6));
        std::istringstream name_stream(line.substr(7, 4));
        name_stream >> info_.name;
        std::istringstream element_stream(line.substr(12, 2));
        element_stream >> info_.element;
        info_.res_idx = std::stoi(line.substr(15, 3));
        std::istringstream res_name_stream(line.substr(19, 3));
        res_name_stream >> info_.res_name;
        std::istringstream chain_stream(line.substr(23, 2));
        chain_stream >> info_.chain;
        info.push_back(std::move(info_));
    }
    return info;
}

struct Topology {
    int n;
    std::vector<int> index;
    std::vector<int> res_idx;
    std::vector<std::string> res_name;
    std::vector<int> type;
    std::vector<double> charge;
    std::vector<double> epsilon;
    std::vector<double> sigma;

    std::vector<std::array<int, 2>> expair;
    std::vector<double> expair_charge_prod;
    std::vector<double> expair_epsilon;
    std::vector<double> expair_sigma;

    std::vector<std::string> names;

    enum class NonbondedMethod {
        NoCutoff = 0,
        CutoffNonPeriodic = 1,
        CutoffPeriodic = 2,
        Ewald = 3,
        PME = 4,
        LJPME = 5
    };

    double pme_alpha;
};

inline auto Info2Topo(const std::vector<AtomInfo> &info) -> Topology {
    Topology topo;

    const std::size_t n = info.size();
    topo.n = n;
    topo.index.reserve(n);
    topo.res_idx.reserve(n);
    topo.res_name.reserve(n);
    topo.type.reserve(n);
    topo.charge.reserve(n);
    topo.epsilon.reserve(n);
    topo.sigma.reserve(n);
    topo.names.reserve(n);

    for (const auto &i : info) {
        topo.index.emplace_back(i.index);
        topo.res_idx.emplace_back(i.res_idx);
        topo.res_name.emplace_back(i.res_name);
        topo.type.emplace_back(i.type);
        topo.charge.emplace_back(i.charge);
        topo.epsilon.emplace_back(i.epsilon);
        topo.sigma.emplace_back(i.sigma);
        topo.names.emplace_back(i.name);
    }

    return topo;
}

auto NameinTopo(const Topology &topo, const int idx) -> std::string;

inline auto TopoPrint(const Topology &topo) -> void {
    for (std::size_t i = 0; i < topo.n; ++i) {
        std::cout << topo.index[i] << " " << topo.names[i] << " "
                  << topo.res_idx[i] << std::endl;
    }
}

class Region {
  public:
    int begin;
    int end;
    int client_index;

    Region(const int b, const int e, const int m)
        : begin(b), end(e), client_index(m) {}
    ~Region() = default;

    auto PrintRegion(std::ostream &os) const -> void {
        os << "Begin: " << begin << ", End: " << end
           << ", Client Index: " << client_index << "\n";
    }
};
} // namespace toolkit

#endif
