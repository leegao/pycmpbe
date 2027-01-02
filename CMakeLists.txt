cmake_minimum_required(VERSION 3.20)
project(pycmpbe LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Always build against prebuilt LLVM 15.0.6; no stubs or HAVE_LLVM15 forks.
set(LLVM15_DIR "${CMAKE_SOURCE_DIR}/third_party/prebuilts/llvm-15"
    CACHE PATH "Path to prebuilt LLVM 15.0.6 root (containing include/ and lib/)")
set(LLVM15_INC "${LLVM15_DIR}/include")
set(LLVM15_LIB "${LLVM15_DIR}/lib")

if(NOT EXISTS "${LLVM15_INC}/llvm/CodeGen/MachineScheduler.h")
    message(FATAL_ERROR "Missing LLVM 15 headers at ${LLVM15_INC}/llvm/CodeGen/MachineScheduler.h")
endif()
if(NOT EXISTS "${LLVM15_LIB}/libLLVM-15.so")
    message(FATAL_ERROR "Missing libLLVM-15.so at ${LLVM15_LIB}/libLLVM-15.so")
endif()

set(PYLLVM_CPP_DIR "${CMAKE_SOURCE_DIR}/mali_r54p3_cmpbe/pyllvm/cpp")

# Prebuilt Debian libLLVM-15.so.1 declares DT_NEEDED libxml2.so.2 solely for
# WindowsManifestMerger (unused by pyllvm). On newer Linux hosts lacking
# libxml2.so.2 (e.g., distros on libxml2.so.16), build a minimal versioned
# SONAME=libxml2.so.2 shim in build/ so linking and ctypes loading succeed.
option(PYLLVM_BUILD_LIBXML2_SHIM "Force building the libxml2.so.2 runtime shim" OFF)
find_library(HOST_LIBXML2_SO2 NAMES libxml2.so.2)
if(PYLLVM_BUILD_LIBXML2_SHIM OR NOT HOST_LIBXML2_SO2)
    message(STATUS "Host libxml2.so.2 not found (or shim forced) — building build/libxml2.so.2 shim")
    add_library(pyllvm_libxml2_shim SHARED "${PYLLVM_CPP_DIR}/libxml2_shim.c")
    set_target_properties(pyllvm_libxml2_shim PROPERTIES
        OUTPUT_NAME "xml2"
        SOVERSION "2"
        VERSION "2"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
    target_link_options(pyllvm_libxml2_shim PRIVATE
        "-Wl,--version-script=${PYLLVM_CPP_DIR}/libxml2_shim.map"
    )
endif()

# Extract private LLVM 15 CodeGen objects not exported by libLLVM-15.so.
set(LLVM15_CODEGEN_A "${LLVM15_LIB}/libLLVMCodeGen.a")
if(NOT EXISTS "${LLVM15_CODEGEN_A}")
    message(FATAL_ERROR "Missing libLLVMCodeGen.a at ${LLVM15_CODEGEN_A}")
endif()
set(LLVM15_EXTRACTED_OBJS
    "${CMAKE_BINARY_DIR}/SplitKit.cpp.o"
    "${CMAKE_BINARY_DIR}/InterferenceCache.cpp.o"
)
add_custom_command(
    OUTPUT ${LLVM15_EXTRACTED_OBJS}
    COMMAND "${CMAKE_AR}" x "${LLVM15_CODEGEN_A}" SplitKit.cpp.o InterferenceCache.cpp.o
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
    DEPENDS "${LLVM15_CODEGEN_A}"
    COMMENT "Extracting SplitKit.cpp.o and InterferenceCache.cpp.o from libLLVMCodeGen.a"
)

add_library(pyllvm15 SHARED
    "${PYLLVM_CPP_DIR}/valhall_target.cpp"
    "${PYLLVM_CPP_DIR}/mir_bridge.cpp"
    "${PYLLVM_CPP_DIR}/valhall_splitkit.cpp"
    "${PYLLVM_CPP_DIR}/valhall_ragreedy.cpp"
    "${PYLLVM_CPP_DIR}/mali_antidep_breaker.cpp"
    "${PYLLVM_CPP_DIR}/valhall_post_ra_sched.cpp"
    "${PYLLVM_CPP_DIR}/valhall_instruction_patcher.cpp"
    "${PYLLVM_CPP_DIR}/valhall_postra_optimize_node.cpp"
    "${PYLLVM_CPP_DIR}/valhall_spill_vectorizer.cpp"
    "${PYLLVM_CPP_DIR}/valhall_legalize_empty_blocks.cpp"
    "${PYLLVM_CPP_DIR}/valhall_post_ra_small_passes.cpp"
    "${PYLLVM_CPP_DIR}/valhall_pre_antidep_sched.cpp"
    "${PYLLVM_CPP_DIR}/valhall_convergence.cpp"
    "${PYLLVM_CPP_DIR}/mali_fi_elimination.cpp"
    "${PYLLVM_CPP_DIR}/valhall_finalize.cpp"
    "${PYLLVM_CPP_DIR}/pass_runner.cpp"
    "${PYLLVM_CPP_DIR}/newpm_module_bridge.cpp"
    "${PYLLVM_CPP_DIR}/mali_aa_tti.cpp"
    "${PYLLVM_CPP_DIR}/mali_ic_native.cpp"
    "${PYLLVM_CPP_DIR}/mali_ic_g_folds.cpp"
    "${PYLLVM_CPP_DIR}/newpm_runner.cpp"
    ${LLVM15_EXTRACTED_OBJS}
)

# Output build/libpyllvm15.so directly in the top-level build directory.
set(PYLLVM_RPATH "\$ORIGIN:\$ORIGIN/../third_party/prebuilts/llvm-15/lib:${LLVM15_LIB}")
set_target_properties(pyllvm15 PROPERTIES
    OUTPUT_NAME "pyllvm15"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    BUILD_RPATH "${PYLLVM_RPATH}"
    INSTALL_RPATH "${PYLLVM_RPATH}"
)

target_include_directories(pyllvm15 PRIVATE
    "${LLVM15_INC}"
    "${PYLLVM_CPP_DIR}"
)

# Debian's libLLVM-15.so is built with -DNDEBUG and RTTI enabled; do NOT pass -fno-rtti.
target_compile_definitions(pyllvm15 PRIVATE NDEBUG)
target_compile_options(pyllvm15 PRIVATE
    -O2
    -g
    -fPIC
    -Wall
    -Wextra
    -Wno-unused-parameter
)

target_link_directories(pyllvm15 PRIVATE "${LLVM15_LIB}" "${CMAKE_BINARY_DIR}")
target_link_libraries(pyllvm15 PRIVATE LLVM-15)
target_link_options(pyllvm15 PRIVATE "-Wl,--no-undefined")
if(TARGET pyllvm_libxml2_shim)
    add_dependencies(pyllvm15 pyllvm_libxml2_shim)
    target_link_options(pyllvm15 PRIVATE "-Wl,-rpath-link,${CMAKE_BINARY_DIR}")
endif()
