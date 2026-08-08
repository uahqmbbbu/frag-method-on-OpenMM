#include "FragMLPForce.h"
#include "eegmfcc-calc.h"
#include "info.h"

#include "md.h"
#include "prepare.h"
#include "title.h"

#include <openmm/Integrator.h>
#include <openmm/Platform.h>
#include <openmm/System.h>

#include <iostream>
#include <stdexcept>

using OpenMM::Context;
using OpenMM::Integrator;
using OpenMM::Platform;
using OpenMM::System;
using namespace toolkit;

extern "C" OPENMM_EXPORT void registerReferenceFragMLPKernelFactories();

int main(int argc, char *argv[]) {
    if (argc != 2) throw std::runtime_error("HELP: ./program ./x.ini");
    const std::string ini_file = argv[1];

    title::Bootstrap();

    // 准备基础体系信息
    INIsetup ini(ini_file);
    ini.PrintINI(std::cout);
    const std::string system_file = ini.system_xml;
    const std::string integrator_file = ini.integrator_xml;
    const std::string state_file = ini.state_xml;
    const std::string info_file = ini.info_text;
    const std::string plugin_relative_dir = ini.plugin_path;
    const std::string platform_name = ini.platform;

    std::vector<AtomInfo> info = prepare::PrepareInfomation(info_file);
    std::cout << "SUCCESS: Read ini and info file." << std::endl;

    // 环境检测
    title::EnvironmentCheck();
    Platform::loadPluginsFromDirectory(plugin_relative_dir);
    Platform::loadPluginsFromDirectory(Platform::getDefaultPluginsDirectory());
    prepare::DiagnoseEnvironment();

    // 选择模拟平台
    Platform &platform = Platform::getPlatformByName(platform_name);
    if (platform.getName() == "CPU") {
        platform.setPropertyDefaultValue("Threads", "12");
    }
    registerReferenceFragMLPKernelFactories();
    std::cout << "INFO: Using forced Platform \"" << platform.getName() << "\""
              << std::endl;

    title::Setup();
    // 加载python事先预设的system
    System system = prepare::PrepareSystem(system_file);

    // 加载FragMLP通用框架
    prepare::ModifySystem(system, ini, info);

    auto topo = Info2Topo(info);
    prepare::PrepareExclusion(system, topo);
    FragMLP::FragMLPForce *mlp_force = new FragMLP::FragMLPForce(ini);
    EEGMFCCCalculator *calc = new EEGMFCCCalculator(ini, topo);
    mlp_force->setCalculator(calc);
    mlp_force->setForceGroup(1);
    system.addForce(mlp_force);
    std::cout << "SUCCESS: FragMLPForce added to System." << std::endl;

    // 加载integrator
    Integrator *integrator = prepare::PrepareIntegrator(integrator_file);

    Context context(system, *integrator, platform);
    std::cout << "SUCCESS: Create Context." << std::endl;

    // 加载初始state
    prepare::PrepareInitState(state_file, context);

    // 运行模拟
    md::SinglePoint(integrator, context, info);
    // md::Dynamics(integrator, context, ini, info);
    delete calc;
    delete integrator;
}
