# pyllvm C++ shared library build (always links against prebuilt LLVM 15; NO stubs, NO HAVE_LLVM15 fork)

CXX ?= g++
REPO_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../../..)
LLVM15_DIR := $(REPO_ROOT)/third_party/prebuilts/llvm-15
LLVM15_INC := $(LLVM15_DIR)/include
LLVM15_LIB := $(LLVM15_DIR)/lib

# Fail early and loudly if LLVM 15 prebuilts are missing
ifeq ($(wildcard $(LLVM15_INC)/llvm/CodeGen/MachineScheduler.h),)
  $(error Missing LLVM 15 headers at $(LLVM15_INC)/llvm/CodeGen/MachineScheduler.h)
endif
ifeq ($(wildcard $(LLVM15_LIB)/libLLVM-15.so),)
  $(error Missing libLLVM-15.so at $(LLVM15_LIB)/libLLVM-15.so)
endif

TARGET := libpyllvm15.so
SRCS := valhall_target.cpp mir_bridge.cpp pass_runner.cpp
OBJS := $(SRCS:.cpp=.o)

# Note: Debian's libLLVM-15.so is built WITH RTTI enabled; do NOT pass -fno-rtti.
CXXFLAGS := -std=c++17 -O2 -DNDEBUG -g -fPIC -Wall -Wextra -Wno-unused-parameter \
            -I$(LLVM15_INC) -I.
LDFLAGS := -shared -L$(LLVM15_LIB) -lLLVM-15 -Wl,-rpath,$(LLVM15_LIB)

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(OBJS) $(LDFLAGS) -o $@

%.o: %.cpp pyllvm_c_api.h valhall_target.h mir_bridge.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) $(TARGET)
