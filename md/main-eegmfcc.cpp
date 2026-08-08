#include "FragMLPForce.h"
#include "info.h"

#include "eegmfcc-calc.h"

#include "ini.h"
#include "md.h"
#include "prepare.h"
#include "title.h"

#include "CLI11.hpp"

#include <openmm/Integrator.h>
#include <openmm/Platform.h>
#include <openmm/System.h>

#include <iostream>

using OpenMM::Context;
using OpenMM::Integrator;
using OpenMM::Platform;
using OpenMM::System;
using namespace toolkit;

extern "C" OPENMM_EXPORT void registerReferenceFragMLPKernelFactories();

int main(int argc, char *argv[]) {
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cerr.tie(nullptr);

    CLI::App app{""};

    bool sp{false};
    bool md{false};
    auto mode_group =
        app.add_option_group("Running mode: single point & dynamics");
    mode_group->add_flag("--sp", sp, "single point");
    mode_group->add_flag("--md", md, "molecular dynamics");
    mode_group->require_option(1);

    std::string ini_file;
    app.add_option("--input", ini_file, "Input ini file")->required();

    std::string platform_name = "Reference";
    app.add_option("--plat", platform_name, "Running platform");

    CLI11_PARSE(app, argc, argv);

    title::Bootstrap();

    // 准备基础体系信息
    INI_V2 ini(ini_file);
    ini.PrintINI(std::cout);
    const std::string system_file = ini.system_xml;
    const std::string integrator_file = ini.integrator_xml;
    const std::string state_file = ini.state_xml;
    const std::string info_file = ini.info_text;
    std::vector<AtomInfo> info = prepare::PrepareInfomation(info_file);
    std::cout << "Read ini and info file." << std::endl;

    // 环境检测
    title::EnvironmentCheck();
    Platform::loadPluginsFromDirectory(Platform::getDefaultPluginsDirectory());
    prepare::DiagnoseEnvironment();

    // 选择模拟平台
    Platform &platform = Platform::getPlatformByName(platform_name);
    if (platform.getName() == "CPU") {
        platform.setPropertyDefaultValue("Threads", "12");
    }
    registerReferenceFragMLPKernelFactories();
    std::cout << "Using forced Platform \"" << platform.getName() << "\""
              << std::endl;

    title::Setup();
    // 加载python事先预设的system, integrator
    System system = prepare::PrepareSystem(system_file);
    Integrator *integrator = prepare::PrepareIntegrator(integrator_file);

    // 加载FragMLP通用框架
    auto topo = prepare::PrepareTopo(system, info);
    FragMLP::FragMLPForce *mlp_force = new FragMLP::FragMLPForce(ini);
    EEGMFCCCalculator *calc = new EEGMFCCCalculator(ini, topo);

    mlp_force->setCalculator(calc);
    system.addForce(mlp_force);
    std::cout << "FragMLPForce added to System." << std::endl;

    // 去除重复的力
    const auto region_atoms = prepare::RegionAtoms(ini.regions, info);
    prepare::RemoveBond(system, region_atoms);
    prepare::RemoveAngle(system, region_atoms);
    prepare::RemoveDihedral(system, region_atoms);
    // prepare::RemoveNonbonded(system, region_atoms);
    std::cout << "Coresponding modification applied." << std::endl;

    // 设定力组
    mlp_force->setForceGroup(1);
    prepare::FindForce(system, "HarmonicBondForce")->setForceGroup(2);
    prepare::FindForce(system, "HarmonicAngleForce")->setForceGroup(2);
    prepare::FindForce(system, "PeriodicTorsionForce")->setForceGroup(2);
    prepare::FindForce(system, "NonbondedForce")->setForceGroup(3);
    prepare::FindForce(system, "CMMotionRemover")->setForceGroup(4);
    std::cout << "Force group setted." << std::endl;

    Context context(system, *integrator, platform);
    prepare::PrepareInitState(state_file, context);
    std::cout << "Created Context and set Init State." << std::endl;

    // 运行模拟
    if (sp) {
        md::SinglePoint(integrator, context,
                        toolkit::ExtractMember(info, &AtomInfo::type));
    } else if (md) {
        md::Dynamics(integrator, context, ini,
                     toolkit::ExtractMember(info, &AtomInfo::type));
    } else {
        // do something
    }

    delete integrator;
    delete calc;

    return 0;
}
