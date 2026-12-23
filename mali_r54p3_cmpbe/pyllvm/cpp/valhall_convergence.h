#pragma once

namespace llvm {
class MachineFunctionPass;
}

namespace pyllvm {

/// Creates the native C++17 ValhallConvergence MachineFunctionPass mirroring
/// ValhallConvergence::runOnMachineFunction (libGLES_mali.so RVA 0x1e61490)
/// and llvm::Mali::ReversePostOrderBlocks (RVA 0x240fac0).
llvm::MachineFunctionPass *createValhallConvergencePass();

}  // namespace pyllvm
