// ValhallPostRAOptimizeNode — C++17 reimplementation of libGLES_mali.so
// (anonymous namespace)::ValhallPostRAOptimizeNode::runOnMachineFunction (0x01f35480)
// and optimizeMovI16.
//
// Combines paired 16-bit half-register moves (`$h(2N) = SWZ_HH_v2i16 $srcLo, 0, 0`
// and `$h(2N+1) = SWZ_HH_v2i16 $srcHi, 0, 0`) in the same MachineBasicBlock
// whose legal movement windows overlap into a single 32-bit instruction:
//   - If $srcLo == $h(2K+1) and $srcHi == $h(2K) (swapped halves of same 32-bit
//     reg $rK or $urK): emits `$rN = MOV_i32 $rK, 130, 0` (MOD_SWZ_H10 = 0x82).
//   - Otherwise (subject to FAU uniform bank limits):
//     emits `$rN = MKVEC_XHH_v2i16 $srcLo, 0, $srcHi, 0, 0`.

#include "valhall_postra_optimize_node.h"
#include "valhall_target.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineOperand.h"

#include <algorithm>
#include <cstdint>
#include <string>

using namespace llvm;

namespace pyllvm {
namespace {

// Parse "$hN" -> N in [0..127], or -1 if not a GP half register.
static int parseGPHalfIndex(const ValhallRegisterInfo *VTRI, MCRegister reg) {
  if (!reg.isValid()) return -1;
  std::string name = VTRI->getPhysRegName(reg);
  if (name.size() < 3 || name[0] != '$' || name[1] != 'h') return -1;
  for (size_t i = 2; i < name.size(); ++i) {
    if (name[i] < '0' || name[i] > '9') return -1;
  }
  int idx = std::stoi(name.substr(2));
  return (idx >= 0 && idx < 128) ? idx : -1;
}

// Parse "$uhN" -> N in [0..255], or -1 if not a uniform half register.
static int parseUniformHalfIndex(const ValhallRegisterInfo *VTRI, MCRegister reg) {
  if (!reg.isValid()) return -1;
  std::string name = VTRI->getPhysRegName(reg);
  if (name.size() < 4 || name[0] != '$' || name[1] != 'u' || name[2] != 'h')
    return -1;
  for (size_t i = 3; i < name.size(); ++i) {
    if (name[i] < '0' || name[i] > '9') return -1;
  }
  int idx = std::stoi(name.substr(3));
  return (idx >= 0 && idx < 256) ? idx : -1;
}

static bool isSupportedMovI16Src(const ValhallRegisterInfo *VTRI, MCRegister reg) {
  return parseGPHalfIndex(VTRI, reg) >= 0 || parseUniformHalfIndex(VTRI, reg) >= 0;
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

struct MovI16Cand {
  MachineInstr *MI = nullptr;
  unsigned pos = 0;
  int dstHalf = -1;     // 0..127
  MCRegister dstReg;
  MCRegister srcReg;
  unsigned earliestPos = 0;
  unsigned latestPos = 0;
  bool consumed = false;
};

class ValhallPostRAOptimizeNodePass final : public MachineFunctionPass {
public:
  static char ID;

  ValhallPostRAOptimizeNodePass() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return "ValhallPostRAOptimizeNode"; }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (MF.getRegInfo().getNumVirtRegs() != 0) return false;

    const auto *VTII =
        static_cast<const ValhallInstrInfo *>(MF.getSubtarget().getInstrInfo());
    const auto *VTRI = static_cast<const ValhallRegisterInfo *>(
        MF.getSubtarget().getRegisterInfo());
    if (!VTII || !VTRI) return false;

    const unsigned mkvecOp = VTII->getMkvecXhhV2i16Opcode();
    const unsigned mov32Op = VTII->getMovI32Opcode();
    if (mkvecOp == 0) return false;

    bool changed = false;

    for (MachineBasicBlock &MBB : MF) {
      SmallVector<MachineInstr *, 64> instrs;
      for (MachineInstr &MI : MBB) instrs.push_back(&MI);
      if (instrs.size() < 2) continue;

      SmallVector<MovI16Cand, 16> cands;
      for (unsigned pos = 0; pos < instrs.size(); ++pos) {
        MachineInstr *MI = instrs[pos];
        if (StringRef(VTII->getOpcodeName(MI->getOpcode())) != "SWZ_HH_v2i16") continue;
        if (MI->getNumExplicitOperands() < 4) continue;
        const MachineOperand &dstMO = MI->getOperand(0);
        const MachineOperand &srcMO = MI->getOperand(1);
        const MachineOperand &srcModMO = MI->getOperand(2);
        const MachineOperand &instModMO = MI->getOperand(3);
        if (!dstMO.isReg() || !dstMO.isDef() || !dstMO.getReg().isPhysical())
          continue;
        if (!srcMO.isReg() || !srcMO.isUse() || !srcMO.getReg().isPhysical())
          continue;
        if (!srcModMO.isImm() || srcModMO.getImm() != 0) continue;
        if (!instModMO.isImm() || instModMO.getImm() != 0) continue;

        MCRegister dstReg = dstMO.getReg().asMCReg();
        MCRegister srcReg = srcMO.getReg().asMCReg();
        int dstH = parseGPHalfIndex(VTRI, dstReg);
        if (dstH < 0 || !isSupportedMovI16Src(VTRI, srcReg)) continue;

        MovI16Cand c;
        c.MI = MI;
        c.pos = pos;
        c.dstHalf = dstH;
        c.dstReg = dstReg;
        c.srcReg = srcReg;
        c.earliestPos = pos;
        c.latestPos = pos;

        // Compute earliest position this SWZ_HH_v2i16 can legally move up to.
        for (int p = static_cast<int>(pos) - 1; p >= 0; --p) {
          const MachineInstr *Mid = instrs[static_cast<size_t>(p)];
          if (Mid->isCall() || Mid->isTerminator() || Mid->hasUnmodeledSideEffects())
            break;
          if (instrTouchesReg(*Mid, VTRI, dstReg, /*reads=*/true, /*writes=*/true))
            break;
          if (instrTouchesReg(*Mid, VTRI, srcReg, /*reads=*/false, /*writes=*/true))
            break;
          c.earliestPos = static_cast<unsigned>(p);
        }

        // Compute latest position this SWZ_HH_v2i16 can legally move down to.
        for (unsigned p = pos + 1; p < instrs.size(); ++p) {
          const MachineInstr *Mid = instrs[p];
          if (Mid->isCall() || Mid->isTerminator() || Mid->hasUnmodeledSideEffects())
            break;
          if (instrTouchesReg(*Mid, VTRI, dstReg, /*reads=*/true, /*writes=*/true))
            break;
          if (instrTouchesReg(*Mid, VTRI, srcReg, /*reads=*/false, /*writes=*/true))
            break;
          c.latestPos = p;
        }

        cands.push_back(c);
      }

      if (cands.size() < 2) continue;

      SmallVector<MachineInstr *, 8> toErase;
      for (size_t i = 0; i < cands.size(); ++i) {
        if (cands[i].consumed) continue;
        int wantPartnerHalf = cands[i].dstHalf ^ 1;

        for (size_t j = i + 1; j < cands.size(); ++j) {
          if (cands[j].consumed) continue;
          if (cands[j].dstHalf != wantPartnerHalf) continue;

          // Check that the two instructions can meet at a common point.
          unsigned loPos = std::min(cands[i].pos, cands[j].pos);
          unsigned hiPos = std::max(cands[i].pos, cands[j].pos);
          unsigned meetLo = std::max(cands[i].earliestPos, cands[j].earliestPos);
          unsigned meetHi = std::min(cands[i].latestPos, cands[j].latestPos);
          // Allow meeting at either loPos or hiPos (or within [meetLo, meetHi]).
          bool canMeetAtHi = (cands[i].latestPos >= hiPos && cands[j].earliestPos <= hiPos);
          bool canMeetAtLo = (cands[j].earliestPos <= loPos && cands[i].latestPos >= loPos);
          if (meetLo > meetHi && !canMeetAtHi && !canMeetAtLo) continue;

          // Ensure neither instruction's dst is read by the other's src.
          if (VTRI->regsOverlap(cands[i].dstReg, cands[j].srcReg) ||
              VTRI->regsOverlap(cands[j].dstReg, cands[i].srcReg)) {
            continue;
          }

          const MovI16Cand &loCand = (cands[i].dstHalf < cands[j].dstHalf) ? cands[i] : cands[j];
          const MovI16Cand &hiCand = (cands[i].dstHalf < cands[j].dstHalf) ? cands[j] : cands[i];

          // FAU uniform bank limit check: if both sources are uniform half-regs,
          // they must share the same 64-bit FAU bank (uh(4k)..uh(4k+3)).
          int uhLo = parseUniformHalfIndex(VTRI, loCand.srcReg);
          int uhHi = parseUniformHalfIndex(VTRI, hiCand.srcReg);
          if (uhLo >= 0 && uhHi >= 0 && (uhLo >> 2) != (uhHi >> 2)) {
            continue;
          }

          int dstRIdx = loCand.dstHalf / 2;
          std::string dstRName = "r" + std::to_string(dstRIdx);
          MCRegister dstR = VTRI->lookupPhysReg(dstRName.c_str());
          if (!dstR.isValid()) continue;

          // Anchor at the later instruction's position if legal, else the earlier.
          MachineInstr *anchorMI = canMeetAtHi ? instrs[hiPos] : instrs[loPos];
          auto insertPt = anchorMI->getIterator();
          const DebugLoc DL = anchorMI->getDebugLoc();

          // Pattern A: half-swap of same 32-bit GP or uniform register.
          int gpLo = parseGPHalfIndex(VTRI, loCand.srcReg);
          int gpHi = parseGPHalfIndex(VTRI, hiCand.srcReg);
          bool emittedSwap = false;
          if (mov32Op != 0 &&
              ((gpLo >= 0 && gpHi >= 0 && (gpLo & 1) == 1 && gpHi + 1 == gpLo) ||
               (uhLo >= 0 && uhHi >= 0 && (uhLo & 1) == 1 && uhHi + 1 == uhLo))) {
            std::string src32Name = (gpHi >= 0)
                                        ? ("r" + std::to_string(gpHi / 2))
                                        : ("ur" + std::to_string(uhHi / 2));
            MCRegister src32Reg = VTRI->lookupPhysReg(src32Name.c_str());
            if (src32Reg.isValid()) {
              BuildMI(MBB, insertPt, DL, VTII->get(mov32Op), dstR)
                  .addReg(src32Reg)
                  .addImm(130)  // MOD_SWZ_H10 (0x82)
                  .addImm(0);
              emittedSwap = true;
            }
          }

          // Pattern B: MKVEC_XHH_v2i16 $srcLo, 0, $srcHi, 0, 0
          if (!emittedSwap) {
            BuildMI(MBB, insertPt, DL, VTII->get(mkvecOp), dstR)
                .addReg(loCand.srcReg)
                .addImm(0)
                .addReg(hiCand.srcReg)
                .addImm(0)
                .addImm(0);
          }

          cands[i].consumed = true;
          cands[j].consumed = true;
          toErase.push_back(cands[i].MI);
          toErase.push_back(cands[j].MI);
          changed = true;
          break;
        }
      }

      for (MachineInstr *DeadMI : toErase) {
        DeadMI->eraseFromParent();
      }
    }

    return changed;
  }
};

char ValhallPostRAOptimizeNodePass::ID = 0;

}  // namespace

MachineFunctionPass *createValhallPostRAOptimizeNodePass() {
  return new ValhallPostRAOptimizeNodePass();
}

}  // namespace pyllvm
