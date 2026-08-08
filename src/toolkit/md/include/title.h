#pragma once
#ifndef TITLE_H_
#define TITLE_H_

#include <iostream>

namespace toolkit {
namespace title {
inline auto Bootstrap() -> void {
    std::cout << "----------------------------------------\n"
              << "            OpenMM Bootstrap            \n"
              << "----------------------------------------\n"
              << std::flush;
}

inline auto EnvironmentCheck() -> void {
    std::cout << "\n";
    std::cout << "----------------------------------------\n"
              << "        OpenMM Environment Check        \n"
              << "----------------------------------------\n"
              << std::flush;
}

inline auto Setup() -> void {
    std::cout << "\n";
    std::cout << "----------------------------------------\n"
              << "              OpenMM Setup              \n"
              << "----------------------------------------\n"
              << std::flush;
}

inline auto SinglePoint() -> void {
    std::cout << "\n";
    std::cout << "----------------------------------------\n"
              << "          OpenMM Single Point           \n"
              << "----------------------------------------\n"
              << std::flush;
}

inline auto Dynamics() -> void {
    std::cout << "\n";
    std::cout << "----------------------------------------\n"
              << "        OpenMM Molecuar Dynamics        \n"
              << "----------------------------------------\n"
              << std::flush;
}
} // namespace title
} // namespace toolkit

#endif
