// ValhallSpillVectorizer — C++17 reimplementation of libGLES_mali.so
// _anonymous_namespace_::ValhallSpillVectorizer::runOnMachineFunction (0x1f448c0).
//
// Post-RA pass (occ=1 after PEI, occ=2 after PostMachineScheduler):
//   1. Identifies scalar 32-bit stack-slot spills (`STORE_i32 $rX, 0, %stack.F, 0, 0, 0, 0`)
//      and reloads (`$rX = LOAD_i32 %stack.F, 0, 0, 0, 0`) whose 4-byte stack slots
//      have only offset-0 32-bit accesses.
//   2. Within each MachineBasicBlock, finds vectorizable groups of 4, 3, or 2
//      loads (or stores) targeting consecutive 32-bit GP registers starting at an
//      even register (`$r(2N)..$r(2N+k-1)` -> `$dN`, `$pN`, or `$qN`) with distinct
//      4-byte stack slots and no intervening register or memory hazards.
//   3. Allocates a coalesced stack slot (`size = 4*k`, `align = 8` for k=2 or `16`
//      for k=3,4), marks the old 4-byte slots dead (`MFI.RemoveStackObject`),
//      rewrites all remaining accesses to those slots across the function to use
//      the new slot at byte offsets `0, 4, 8, 12`, and replaces the grouped
//      scalar ops with a single `LOAD_i64/i96/i128` or `STORE_i64/i96/i128`.
//   4. Re-computes stack frame offsets via `ValhallFrameLowering::orderFrameObjects`
//      with first-fit padding-gap packing whenever any slot was coalesced.

#include "valhall_spill_vectorizer.h"
#include "valhall_target.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineOperand.h"
#include "llvm/CodeGen/TargetFrameLowering.h"
#include "llvm/Support/Alignment.h"

#include <algorithm>
#include <cstdint>
#include <string>

using namespace llvm;

namespace pyllvm {
namespace {

// Parse a 32-bit GP register name "$rN" -> N in [0..63], or -1 if not a GP32 reg.
static int parseGP32Index(const ValhallRegisterInfo *VTRI, MCRegister reg) {
  if (!reg.isValid()) return -1;
  std::string name = VTRI->getPhysRegName(reg);
  if (name.size() < 3 || name[0] != '$' || name[1] != 'r') return -1;
  for (size_t i = 2; i < name.size(); ++i) {
    if (name[i] < '0' || name[i] > '9') return -1;
  }
  int idx = std::stoi(name.substr(2));
  return (idx >= 0 && idx < 64) ? idx : -1;
}

static MCRegister lookupVecReg(const ValhallRegisterInfo *VTRI,
                               int baseR, unsigned width) {
  if ((baseR & 1) != 0) return MCRegister();
  int vidx = baseR / 2;
  std::string name;
  if (width == 2)      name = "d" + std::to_string(vidx);
  else if (width == 3) name = "p" + std::to_string(vidx);
  else if (width == 4) name = "q" + std::to_string(vidx);
  else return MCRegister();
  return VTRI->lookupPhysReg(name.c_str());
}

struct ScalarAccess {
  MachineInstr *MI = nullptr;
  bool isStore = false;
  int regIdx = -1;
  int fi = -1;
  unsigned pos = 0;  // index in MBB
};

static bool extractScalarSpill32(const MachineInstr &MI,
                                 const ValhallInstrInfo *VTII,
                                 const ValhallRegisterInfo *VTRI,
                                 ScalarAccess &out) {
  StringRef op = VTII->getOpcodeName(MI.getOpcode());
  if (op == "LOAD_i32" && MI.getNumExplicitOperands() >= 5 &&
      MI.getOperand(0).isReg() && MI.getOperand(0).isDef() &&
      MI.getOperand(0).getReg().isPhysical() &&
      MI.getOperand(1).isFI() &&
      MI.getOperand(3).isImm() && MI.getOperand(3).getImm() == 0) {
    int r = parseGP32Index(VTRI, MI.getOperand(0).getReg().asMCReg());
    if (r < 0) return false;
    out.MI = const_cast<MachineInstr *>(&MI);
    out.isStore = false;
    out.regIdx = r;
    out.fi = MI.getOperand(1).getIndex();
    return true;
  }
  if (op == "STORE_i32" && MI.getNumExplicitOperands() >= 6 &&
      MI.getOperand(0).isReg() && MI.getOperand(0).isUse() &&
      MI.getOperand(0).getReg().isPhysical() &&
      MI.getOperand(2).isFI() &&
      MI.getOperand(4).isImm() && MI.getOperand(4).getImm() == 0) {
    int r = parseGP32Index(VTRI, MI.getOperand(0).getReg().asMCReg());
    if (r < 0) return false;
    out.MI = const_cast<MachineInstr *>(&MI);
    out.isStore = true;
    out.regIdx = r;
    out.fi = MI.getOperand(2).getIndex();
    return true;
  }
  return false;
}

static bool instrTouchesReg(const MachineInstr &MI,
                            const ValhallRegisterInfo *VTRI,
                            MCRegister reg,
                            bool checkReads,
                            bool checkWrites) {
  for (const MachineOperand &MO : MI.operands()) {
    if (!MO.isReg() || !MO.getReg().isPhysical()) continue;
    if (!VTRI->regsOverlap(MO.getReg().asMCReg(), reg)) continue;
    if (MO.isDef() && checkWrites) return true;
    if (MO.isUse() && checkReads) return true;
  }
  return false;
}

static bool instrTouchesFI(const MachineInstr &MI, int fi) {
  for (const MachineOperand &MO : MI.operands()) {
    if (MO.isFI() && MO.getIndex() == fi) return true;
  }
  return false;
}

static bool canMoveLoadToPos(const SmallVectorImpl<MachineInstr *> &mbbInstrs,
                             unsigned targetPos,
                             const ScalarAccess &acc,
                             const ValhallRegisterInfo *VTRI) {
  MCRegister reg = acc.MI->getOperand(0).getReg().asMCReg();
  unsigned lo = std::min(targetPos, acc.pos);
  unsigned hi = std::max(targetPos, acc.pos);
  for (unsigned p = lo; p < hi; ++p) {
    const MachineInstr *Mid = mbbInstrs[p];
    if (Mid == acc.MI) continue;
    // Moving a load earlier across Mid: Mid cannot read or write reg, and
    // cannot store to acc.fi.
    if (instrTouchesReg(*Mid, VTRI, reg, /*reads=*/true, /*writes=*/true)) {
      return false;
    }
    if (Mid->mayStore() && instrTouchesFI(*Mid, acc.fi)) {
      return false;
    }
    if (Mid->isCall() || Mid->isTerminator() || Mid->hasUnmodeledSideEffects()) {
      return false;
    }
  }
  return true;
}

static bool canMoveStoreToPos(const SmallVectorImpl<MachineInstr *> &mbbInstrs,
                              unsigned targetPos,
                              const ScalarAccess &acc,
                              const ValhallRegisterInfo *VTRI) {
  MCRegister reg = acc.MI->getOperand(0).getReg().asMCReg();
  unsigned lo = std::min(targetPos, acc.pos);
  unsigned hi = std::max(targetPos, acc.pos);
  for (unsigned p = lo; p < hi; ++p) {
    const MachineInstr *Mid = mbbInstrs[p];
    if (Mid == acc.MI) continue;
    // Moving a store earlier across Mid: Mid cannot write reg (value not ready),
    // and cannot load or store acc.fi.
    if (instrTouchesReg(*Mid, VTRI, reg, /*reads=*/false, /*writes=*/true)) {
      return false;
    }
    if ((Mid->mayLoad() || Mid->mayStore()) && instrTouchesFI(*Mid, acc.fi)) {
      return false;
    }
    if (Mid->isCall() || Mid->isTerminator() || Mid->hasUnmodeledSideEffects()) {
      return false;
    }
  }
  return true;
}

static bool isGroupLegal(const SmallVectorImpl<MachineInstr *> &mbbInstrs,
                         const SmallVectorImpl<ScalarAccess> &group,
                         const ValhallRegisterInfo *VTRI,
                         unsigned &anchorPosOut) {
  if (group.size() < 2) return false;
  bool isStore = group[0].isStore;
  unsigned anchorPos = group[0].pos;
  for (const auto &g : group) {
    anchorPos = std::min(anchorPos, g.pos);
  }
  for (const auto &g : group) {
    bool ok = isStore ? canMoveStoreToPos(mbbInstrs, anchorPos, g, VTRI)
                      : canMoveLoadToPos(mbbInstrs, anchorPos, g, VTRI);
    if (!ok) return false;
  }
  anchorPosOut = anchorPos;
  return true;
}

struct VectorGroup {
  SmallVector<ScalarAccess, 4> members;
  unsigned anchorPos = 0;
};

class ValhallSpillVectorizerPass final : public MachineFunctionPass {
public:
  static char ID;

  ValhallSpillVectorizerPass() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return "ValhallSpillVectorizer"; }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (MF.getRegInfo().getNumVirtRegs() != 0) return false;

    const auto *VTII =
        static_cast<const ValhallInstrInfo *>(MF.getSubtarget().getInstrInfo());
    const auto *VTRI = static_cast<const ValhallRegisterInfo *>(
        MF.getSubtarget().getRegisterInfo());
    const TargetFrameLowering *TFL = MF.getSubtarget().getFrameLowering();
    if (!VTII || !VTRI || !TFL) return false;

    MachineFrameInfo &MFI = MF.getFrameInfo();
    if (!MFI.hasStackObjects()) return false;

    // 1. Identify eligible 4-byte stack slots: size == 4, live, and ONLY
    //    referenced by offset-0 LOAD_i32 / STORE_i32 instructions.
    DenseSet<int> ineligibleFIs;
    for (int fi = MFI.getObjectIndexBegin(); fi < MFI.getObjectIndexEnd(); ++fi) {
      if (fi < 0 || MFI.isDeadObjectIndex(fi) || MFI.getObjectSize(fi) != 4) {
        ineligibleFIs.insert(fi);
      }
    }
    for (const MachineBasicBlock &MBB : MF) {
      for (const MachineInstr &MI : MBB) {
        ScalarAccess tmp;
        bool isScalar32 = extractScalarSpill32(MI, VTII, VTRI, tmp);
        for (const MachineOperand &MO : MI.operands()) {
          if (!MO.isFI()) continue;
          if (!isScalar32 || MO.getIndex() != tmp.fi) {
            ineligibleFIs.insert(MO.getIndex());
          }
        }
      }
    }

    bool changed = false;
    DenseSet<int> mergedFIs;

    // 2. Scan each MBB for vectorizable load or store groups.
    //    Prefer wider aligned groups (4-way -> 3-way -> 2-way) and evaluate
    //    seeds by lowest regIdx first so e.g. $r44..$r47 is not split into
    //    ($r46..$r47) + ($r44..$r45) when $r46 appears earlier in the MBB.
    for (MachineBasicBlock &MBB : MF) {
      SmallVector<MachineInstr *, 64> mbbInstrs;
      for (MachineInstr &MI : MBB) mbbInstrs.push_back(&MI);

      SmallVector<ScalarAccess, 32> accesses;
      for (unsigned pos = 0; pos < mbbInstrs.size(); ++pos) {
        ScalarAccess acc;
        if (extractScalarSpill32(*mbbInstrs[pos], VTII, VTRI, acc) &&
            !ineligibleFIs.count(acc.fi) && !mergedFIs.count(acc.fi)) {
          acc.pos = pos;
          accesses.push_back(acc);
        }
      }
      if (accesses.size() < 2) continue;

      // Sort seed indices by (regIdx asc, pos asc) so lower even registers get
      // first chance to form 4-way / 3-way groups.
      SmallVector<size_t, 32> seedOrder;
      for (size_t i = 0; i < accesses.size(); ++i) {
        if ((accesses[i].regIdx & 1) == 0) {
          seedOrder.push_back(i);
        }
      }
      std::stable_sort(seedOrder.begin(), seedOrder.end(),
                       [&](size_t a, size_t b) {
                         if (accesses[a].regIdx != accesses[b].regIdx) {
                           return accesses[a].regIdx < accesses[b].regIdx;
                         }
                         return accesses[a].pos < accesses[b].pos;
                       });

      DenseSet<MachineInstr *> reservedMIs;
      DenseSet<int> reservedFIs;
      SmallVector<VectorGroup, 8> selectedGroups;

      for (unsigned targetWidth = 4; targetWidth >= 2; --targetWidth) {
        for (size_t si : seedOrder) {
          const ScalarAccess &seed = accesses[si];
          if (reservedMIs.count(seed.MI) || reservedFIs.count(seed.fi) ||
              mergedFIs.count(seed.fi)) {
            continue;
          }
          if (seed.regIdx + static_cast<int>(targetWidth) > 64) continue;

          SmallVector<ScalarAccess, 4> group;
          group.push_back(seed);
          DenseSet<int> groupFIs;
          groupFIs.insert(seed.fi);

          bool complete = true;
          for (unsigned delta = 1; delta < targetWidth; ++delta) {
            int wantReg = seed.regIdx + static_cast<int>(delta);
            // Pick the closest legal candidate matching wantReg.
            int bestIdx = -1;
            unsigned bestDist = ~0u;
            for (size_t j = 0; j < accesses.size(); ++j) {
              const ScalarAccess &cand = accesses[j];
              if (cand.isStore != seed.isStore) continue;
              if (cand.regIdx != wantReg) continue;
              if (reservedMIs.count(cand.MI) || reservedFIs.count(cand.fi) ||
                  mergedFIs.count(cand.fi)) {
                continue;
              }
              if (groupFIs.count(cand.fi)) continue;
              unsigned dist = (cand.pos > seed.pos) ? (cand.pos - seed.pos)
                                                    : (seed.pos - cand.pos);
              if (dist < bestDist) {
                group.push_back(cand);
                unsigned tmpAnchor = 0;
                bool ok = isGroupLegal(mbbInstrs, group, VTRI, tmpAnchor);
                group.pop_back();
                if (ok) {
                  bestDist = dist;
                  bestIdx = static_cast<int>(j);
                }
              }
            }
            if (bestIdx < 0) {
              complete = false;
              break;
            }
            const ScalarAccess &chosen = accesses[static_cast<size_t>(bestIdx)];
            group.push_back(chosen);
            groupFIs.insert(chosen.fi);
          }

          if (!complete) continue;
          unsigned anchorPos = 0;
          if (!isGroupLegal(mbbInstrs, group, VTRI, anchorPos)) continue;

          VectorGroup vg;
          vg.members = std::move(group);
          vg.anchorPos = anchorPos;
          for (const auto &m : vg.members) {
            reservedMIs.insert(m.MI);
            reservedFIs.insert(m.fi);
          }
          selectedGroups.push_back(std::move(vg));
        }
      }

      if (selectedGroups.empty()) continue;

      // Emit selected groups in MBB anchor order so newFI indices match
      // ValhallSpillVectorizer's instruction-order slot creation.
      std::stable_sort(selectedGroups.begin(), selectedGroups.end(),
                       [](const VectorGroup &a, const VectorGroup &b) {
                         return a.anchorPos < b.anchorPos;
                       });

      DenseSet<MachineInstr *> consumedMIs;
      for (const VectorGroup &vg : selectedGroups) {
        const auto &group = vg.members;
        const ScalarAccess &seed = group[0];
        const unsigned width = static_cast<unsigned>(group.size());
        const unsigned bytes = width * 4u;
        const MCRegister vecReg = lookupVecReg(VTRI, seed.regIdx, width);
        const unsigned vecOp = seed.isStore ? VTII->getSpillStoreOpcode(bytes)
                                            : VTII->getSpillLoadOpcode(bytes);
        if (!vecReg.isValid() || vecOp == 0) continue;

        // 3. Allocate coalesced stack slot and mark old slots dead.
        const Align align(width == 2 ? 8 : 16);
        int newFI = MFI.CreateStackObject(bytes, align, /*isSpillSlot=*/true);

        DenseMap<int, int64_t> fiToOffset;
        for (unsigned k = 0; k < width; ++k) {
          int oldFI = group[k].fi;
          fiToOffset[oldFI] = static_cast<int64_t>(k * 4u);
          mergedFIs.insert(oldFI);
          MFI.RemoveStackObject(oldFI);
        }

        // 4. Emit the vectorized load or store at the anchor position.
        MachineInstr *anchorMI = mbbInstrs[vg.anchorPos];
        auto insertPt = anchorMI->getIterator();
        const DebugLoc DL = anchorMI->getDebugLoc();

        if (seed.isStore) {
          BuildMI(MBB, insertPt, DL, VTII->get(vecOp))
              .addReg(vecReg)
              .addImm(0)
              .addFrameIndex(newFI)
              .addImm(0)
              .addImm(0)
              .addImm(0)
              .addImm(0);
        } else {
          BuildMI(MBB, insertPt, DL, VTII->get(vecOp), vecReg)
              .addFrameIndex(newFI)
              .addImm(0)
              .addImm(0)
              .addImm(0)
              .addImm(0);
        }

        for (const auto &g : group) {
          consumedMIs.insert(g.MI);
        }

        // 5. Rewrite all OTHER accesses to oldFIs across the entire function.
        for (MachineBasicBlock &OtherMBB : MF) {
          for (MachineInstr &OtherMI : OtherMBB) {
            if (consumedMIs.count(&OtherMI)) continue;
            ScalarAccess acc;
            if (!extractScalarSpill32(OtherMI, VTII, VTRI, acc)) continue;
            auto it = fiToOffset.find(acc.fi);
            if (it == fiToOffset.end()) continue;
            int64_t byteOff = it->second;
            if (acc.isStore) {
              OtherMI.getOperand(2).ChangeToFrameIndex(newFI);
              OtherMI.getOperand(4).setImm(OtherMI.getOperand(4).getImm() + byteOff);
            } else {
              OtherMI.getOperand(1).ChangeToFrameIndex(newFI);
              OtherMI.getOperand(3).setImm(OtherMI.getOperand(3).getImm() + byteOff);
            }
          }
        }

        changed = true;
      }

      // Erase consumed scalar instructions from this MBB.
      for (MachineInstr *DeadMI : consumedMIs) {
        DeadMI->eraseFromParent();
      }
    }

    if (!changed) return false;

    // 6. Re-layout stack frame offsets using ValhallFrameLowering::orderFrameObjects
    //    with first-fit padding-gap packing.
    SmallVector<int, 32> objectsToAllocate;
    for (int fi = MFI.getObjectIndexBegin(); fi < MFI.getObjectIndexEnd(); ++fi) {
      if (fi < 0 || MFI.isDeadObjectIndex(fi)) continue;
      if (MFI.getObjectSize(fi) <= 0) continue;
      objectsToAllocate.push_back(fi);
    }
    TFL->orderFrameObjects(MF, objectsToAllocate);

    struct FreeGap {
      int64_t start;
      int64_t end;
    };
    SmallVector<FreeGap, 16> gaps;
    int64_t offset = 0;
    for (int fi : objectsToAllocate) {
      int64_t size = MFI.getObjectSize(fi);
      uint64_t align = MFI.getObjectAlign(fi).value();
      if (align < 1) align = 1;

      bool placed = false;
      for (size_t gi = 0; gi < gaps.size(); ++gi) {
        int64_t alignedStart = static_cast<int64_t>(
            alignTo(static_cast<uint64_t>(gaps[gi].start), align));
        if (alignedStart + size <= gaps[gi].end) {
          MFI.setObjectOffset(fi, alignedStart);
          int64_t oldStart = gaps[gi].start;
          int64_t oldEnd = gaps[gi].end;
          gaps.erase(gaps.begin() + gi);
          size_t insIdx = gi;
          if (alignedStart > oldStart) {
            gaps.insert(gaps.begin() + insIdx++, FreeGap{oldStart, alignedStart});
          }
          if (alignedStart + size < oldEnd) {
            gaps.insert(gaps.begin() + insIdx, FreeGap{alignedStart + size, oldEnd});
          }
          placed = true;
          break;
        }
      }
      if (!placed) {
        int64_t alignedOff = static_cast<int64_t>(
            alignTo(static_cast<uint64_t>(offset), align));
        if (alignedOff > offset) {
          gaps.push_back(FreeGap{offset, alignedOff});
        }
        MFI.setObjectOffset(fi, alignedOff);
        offset = alignedOff + size;
      }
    }
    MFI.setStackSize(alignTo(static_cast<uint64_t>(offset),
                             TFL->getStackAlign().value()));

    return true;
  }
};

char ValhallSpillVectorizerPass::ID = 0;

}  // namespace

MachineFunctionPass *createValhallSpillVectorizerPass() {
  return new ValhallSpillVectorizerPass();
}

}  // namespace pyllvm
