#ifndef PYLLVM_VALHALL_RAGREEDY_H
#define PYLLVM_VALHALL_RAGREEDY_H

#include "llvm/CodeGen/MachineFunctionPass.h"

namespace pyllvm {

/// Mali Valhall-exact greedy register allocator pass.
///
/// Implements the exact Mali DDK r54p3 RAGreedy deltas verified from
/// libGLES_mali.so:
///   1. RAGreedy::enqueueImpl (0x27ff0d0): static getNumRegsToCoverRegFile
///      (0x1ff2680; 16 for gp128regs, MC->RegsSize for all others, never
///      shrunk in 32-reg mode), shouldEnableAllocationPriority (0x1ff4c80),
///      and reverseLocalAssignment = false (0x9b5ae0).
///   2. Two-pass AllocationOrder via ValhallRegisterInfo::getDynamicOrder
///      (0x1ff26c0): even 4-word-aligned quads ($q0,$q2,...,$q30) first for
///      gp128regs, falling back to full order on Pass 2; tryEvict uses Pass 1.
///   3. Dynamic 32-reg -> 64-reg mode escalation (RAGreedy::runOnMachineFunction
///      0x2808940 + selectOrSplitImpl 0x2804d00): starts in 32-reg mode
///      (excluding Bank 2 $r16..$r47) and escalates mid-allocation to 64-reg
///      mode when tryAssign + tryEvict fail.
///
/// If an interval still cannot be assigned or evicted after escalating to
/// 64-reg mode (requiring SplitKit / spilling), the pass sets
/// *out_needs_split_fallback = true and returns cleanly so the caller can fall
/// back to stock LLVM 15 createGreedyRegisterAllocator() on a fresh MF.
llvm::MachineFunctionPass *
createValhallRAGreedyPass(bool start_in_32reg_mode,
                          bool allow_mode_escalation,
                          bool *out_needs_split_fallback);

}  // namespace pyllvm

#endif  // PYLLVM_VALHALL_RAGREEDY_H
