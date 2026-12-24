#pragma once

#include "llvm/CodeGen/MachineFunctionPass.h"

namespace pyllvm {

/// Native C++17 reimplementation of libGLES_mali.so
/// `(anonymous namespace)::ValhallPostRAOptimizeNode::runOnMachineFunction`
/// (0x01f35480) — combines paired half-register `SWZ_HH_v2i16` moves targeting
/// the low and high halves of the same 32-bit GP register `$rN` into a single
/// `MKVEC_XHH_v2i16` (or half-swap `MOV_i32` with `MOD_SWZ_H10 = 130`).
llvm::MachineFunctionPass *createValhallPostRAOptimizeNodePass();

}  // namespace pyllvm
