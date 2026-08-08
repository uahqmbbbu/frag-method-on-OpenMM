#pragma once
#ifndef OPENMM_WINDOWSEXPORTFragMLP_H_
#define OPENMM_WINDOWSEXPORTFragMLP_H_

#ifdef _MSC_VER
// We don't want to hear about how sprintf is "unsafe".
#pragma warning(disable : 4996)
// Keep MS VC++ quiet about lack of dll export of private members.
#pragma warning(disable : 4251)
#if defined(FragMLP_BUILDING_SHARED_LIBRARY)
#define OPENMM_EXPORT_FragMLP __declspec(dllexport)
#elif defined(FragMLP_BUILDING_STATIC_LIBRARY) ||                              \
    defined(FragMLP_USE_STATIC_LIBRARIES)
#define OPENMM_EXPORT_FragMLP
#else
#define OPENMM_EXPORT_FragMLP                                                  \
    __declspec(dllimport) // i.e., a client of a shared library
#endif
#else
#define OPENMM_EXPORT_FragMLP // Linux, Mac
#endif

#endif
