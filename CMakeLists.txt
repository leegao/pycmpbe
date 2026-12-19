cmake_minimum_required(VERSION 3.20)
project(pycmpbe LANGUAGES CXX)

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

add_library(pyllvm15 SHARED
    "${PYLLVM_CPP_DIR}/valhall_target.cpp"
    "${PYLLVM_CPP_DIR}/mir_bridge.cpp"
    "${PYLLVM_CPP_DIR}/pass_runner.cpp"
)

# Output build/libpyllvm15.so directly in the top-level build directory.
set_target_properties(pyllvm15 PROPERTIES
    OUTPUT_NAME "pyllvm15"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    BUILD_RPATH "${LLVM15_LIB}"
    INSTALL_RPATH "${LLVM15_LIB}"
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

target_link_directories(pyllvm15 PRIVATE "${LLVM15_LIB}")
target_link_libraries(pyllvm15 PRIVATE LLVM-15)
