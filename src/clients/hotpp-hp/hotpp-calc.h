#pragma once
#ifndef HP_CALC
#define HP_CALC

#include "info.h"
#include "ini.h"
#include "unit.h"

#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

// 维护所有的氨基酸名称
#define AMINO_LIST(V)                                                          \
    V(ACE_NME)                                                                 \
    V(ALA)                                                                     \
    V(ARG)                                                                     \
    V(ASN)                                                                     \
    V(ASP)                                                                     \
    V(CYS)                                                                     \
    V(GLN)                                                                     \
    V(GLU)                                                                     \
    V(GLY)                                                                     \
    V(HIS)                                                                     \
    V(ILE)                                                                     \
    V(LEU)                                                                     \
    V(LYS)                                                                     \
    V(MET)                                                                     \
    V(PHE)                                                                     \
    V(PRO)                                                                     \
    V(SER)                                                                     \
    V(THR)                                                                     \
    V(TRP)                                                                     \
    V(TYR)                                                                     \
    V(VAL)

// 自动生成枚举类
enum class Amino : int {
#define AS_ENUM(name) name,
    AMINO_LIST(AS_ENUM)
#undef AS_ENUM
        COUNT // 自动获取总数
};

// 自动生成字符串名称列表
const std::array<std::string, static_cast<size_t>(Amino::COUNT)> AMINONAMES = {
#define AS_STRING(name) #name,
    AMINO_LIST(AS_STRING)
#undef AS_STRING
};

// 每种氨基酸类型的固定原子数（假数据，需用户替换）
const std::array<int, static_cast<std::size_t>(Amino::COUNT)>
    FIXED_ATOM_COUNTS = {
        12, // ACE_NME
        22, // ALA
        36, // ARG
        26, // ASN
        24, // ASP
        23, // CYS
        29, // GLN
        27, // GLU
        19, // GLY
        29, // HIS
        31, // ILE
        31, // LEU
        34, // LYS
        29, // MET
        32, // PHE
        26, // PRO
        23, // SER
        26, // THR
        36, // TRP
        33, // TYR
        28, // VAL
};

auto PrepareModelFactors()
    -> std::array<std::array<double, 2>, static_cast<int>(Amino::COUNT)>;
const auto ModelFactors = PrepareModelFactors();

inline auto PrepareModelFactors()
    -> std::array<std::array<double, 2>, static_cast<int>(Amino::COUNT)> {
    auto factors =
        std::array<std::array<double, 2>, static_cast<int>(Amino::COUNT)>();

    for (std::size_t i = 0; i < factors.size(); ++i) {
        if (AMINONAMES[i] == "ACE_NME") {
            factors[i] = {toolkit::unit::HATREE2KJ,
                          toolkit::unit::HATREE_BOHR2EV_ANGSTROM *
                              toolkit::unit::EV_ANGSTROM2KJ_NANOMETER};
        } else {
            factors[i] = {toolkit::unit::EV2KJ,
                          toolkit::unit::EV_ANGSTROM2KJ_NANOMETER};
        }
    }
    return factors;
}

inline auto
PrepareAminoTypes(const std::string &ini_path) -> std::vector<Amino> {
    toolkit::INI_V2 ini(ini_path);
    const std::string &info_path = ini.info_text;
    std::vector<toolkit::AtomInfo> info = toolkit::ReadSystemInfo(info_path);

    const auto res_name =
        toolkit::ExtractMember(info, &toolkit::AtomInfo::res_name);
    const auto res_idx =
        toolkit::ExtractMember(info, &toolkit::AtomInfo::res_idx);

    const std::size_t num_residues =
        *(std::max_element(res_idx.begin(), res_idx.end())) + 1;

    std::vector<std::vector<int>> frag_atom;
    frag_atom.resize(num_residues);
    for (std::size_t i = 0; i < res_idx.size(); ++i) {
        frag_atom[res_idx[i]].emplace_back(i);
    }

    std::vector<std::string> amino_names;
    for (int i = 0; i < ini.regions.size(); ++i) {
        const int res_begin = ini.regions[i].begin;
        const int res_end = ini.regions[i].end;

        for (int ii = res_begin + 1; ii <= res_end - 1; ++ii) {
            amino_names.emplace_back(res_name[frag_atom[ii].front()]);
        }

        const int num_region_res = res_end - res_begin + 1;
        for (int n = 0; n < num_region_res - 3; ++n) {
            amino_names.emplace_back("ACE_NME");
        }
    }

    std::vector<Amino> aminos;
    aminos.reserve(amino_names.size());
    for (const auto &name : amino_names) {
        // 用于比较的宏
#define CHECK_AND_PUSH(x)                                                      \
    if (name == #x) {                                                          \
        aminos.emplace_back(Amino::x);                                         \
    } else

        // 展开宏
        AMINO_LIST(CHECK_AND_PUSH)

        {
            aminos.emplace_back(Amino::ACE_NME);
        }
#undef CHECK_AND_PUSH
    }

    return aminos;
}

inline auto DumpAminos(const std::vector<Amino> &sequence) -> void {
    for (const auto t : sequence) {
        const auto ti = static_cast<int>(t);
        std::cout << AMINONAMES[ti] << "\n";
    }
    std::cout << std::flush;
}

inline auto
CountAminos(const std::vector<Amino> &sequence) -> std::vector<int> {
    std::vector<int> stats(static_cast<int>(Amino::COUNT), 0);
    for (auto a : sequence) { stats[static_cast<int>(a)]++; }

    std::cout << "Aminos: " << std::endl;
    for (int i = 0; i < stats.size(); ++i) {
        if (stats[i] > 0) {
            std::cout << AMINONAMES[i] << ": " << stats[i] << "\n";
        }
    }
    std::cout << std::flush;

    return stats;
}
#endif
