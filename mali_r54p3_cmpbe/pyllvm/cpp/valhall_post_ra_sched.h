#ifndef PYLLVM_VALHALL_POST_RA_SCHED_H
#define PYLLVM_VALHALL_POST_RA_SCHED_H

namespace llvm {
class MachineFunctionPass;
}

namespace pyllvm {

/// Creates the native C++17 Valhall PostMachineScheduler pass mirroring
/// Valhall::createValhallPostMachineScheduler (libGLES_mali.so 0x1f84c80):
/// ScheduleDAGMIValhall + Mali::AggressiveAntiDepBreaker +
/// ValhallMachineSchedStrategy + ValhallVectorLoadOrderDAGMutation.
llvm::MachineFunctionPass *createValhallPostMachineSchedulerPass();

}  // namespace pyllvm

#endif  // PYLLVM_VALHALL_POST_RA_SCHED_H
