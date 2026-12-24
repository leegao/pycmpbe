// ValhallSpillVectorizer — C++17 reimplementation of libGLES_mali.so
// _anonymous_namespace_::ValhallSpillVectorizer::runOnMachineFunction (0x1f448c0),
// Vectorize::all (0x1f486f0), Vectorize::tryVectorize (0x1f4a950),
// Vectorize::adjacentMerge (0x1f4b040), and commitVecs (0x1f49160).
//
// Post-RA pass (occ=1 after PEI, occ=2 after PostMachineScheduler):
//   1. Identifies eligible spill stack slots (size in {4, 8, 12}, live, and ONLY
//      referenced by offset-0 LOAD/STORE instructions matching the slot size).
//   2. Runs two passes over all MachineBasicBlocks:
//        Pass 1: STORES (walking each MBB backwards, rbegin -> rend)
//        Pass 2: LOADS  (walking each MBB backwards, rbegin -> rend)
//   3. Builds per-access conflict bitvectors during the backward scan, then runs
//      the sliding-window Vectorize::all -> tryVectorize -> adjacentMerge
//      grouping algorithm (1+1->2, 2+2->4, 3+1->4, 2+1->3).
//   4. Commits each VecInfo in creation order via commitVecs: allocates a
//      coalesced stack slot, checks the original spill-region high-water budget
//      (reverting if exceeded), marks old slots dead, emits the vectorized op
//      at the earliest member instruction in the MBB, and rewrites all other
//      accesses to the merged slots across the function.
//   5. Re-computes stack frame offsets via ValhallFrameLowering::orderFrameObjects
//      with first-fit padding-gap packing whenever any slot was coalesced.

#include "valhall_spill_vectorizer.h"
#include "valhall_target.h"

#include "llvm/ADT/BitVector.h"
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

// Parse a GP register ("$rN", "$dN", "$pN") into (baseR, widthWords).
// Returns false if not a 32/64/96-bit GP register.
static bool parseGPRegBaseAndWidth(const ValhallRegisterInfo *VTRI,
                                   MCRegister reg,
                                   int &baseROut,
                                   unsigned &widthOut) {
  if (!reg.isValid()) return false;
  std::string name = VTRI->getPhysRegName(reg);
  if (name.size() < 3 || name[0] != '$') return false;
  char prefix = name[1];
  for (size_t i = 2; i < name.size(); ++i) {
    if (name[i] < '0' || name[i] > '9') return false;
  }
  int idx = std::stoi(name.substr(2));
  if (prefix == 'r') {
    if (idx < 0 || idx >= 64) return false;
    baseROut = idx;
    widthOut = 1;
    return true;
  }
  if (prefix == 'd') {
    if (idx < 0 || idx >= 32) return false;
    baseROut = idx * 2;
    widthOut = 2;
    return true;
  }
  if (prefix == 'p') {
    if (idx < 0 || idx >= 31) return false;
    baseROut = idx * 2;
    widthOut = 3;
    return true;
  }
  return false;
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

struct SpillAccess {
  MachineInstr *MI = nullptr;
  bool isStore = false;
  int baseR = -1;
  unsigned widthWords = 0;  // 1, 2, or 3
  int fi = -1;
  unsigned pos = 0;         // forward index in MBB
  unsigned id = 0;          // backward index in MBB (0 = latest in MBB)
  BitVector conflicts;      // earlier-id MemInfos that cannot move up to this MI
};

static bool extractSpillAccess(const MachineInstr &MI,
                               const ValhallInstrInfo *VTII,
                               const ValhallRegisterInfo *VTRI,
                               SpillAccess &out) {
  StringRef op = VTII->getOpcodeName(MI.getOpcode());
  unsigned expectedWidth = 0;
  bool isStore = false;
  if (op == "LOAD_i32")       { expectedWidth = 1; isStore = false; }
  else if (op == "LOAD_i64")  { expectedWidth = 2; isStore = false; }
  else if (op == "LOAD_i96")  { expectedWidth = 3; isStore = false; }
  else if (op == "STORE_i32") { expectedWidth = 1; isStore = true; }
  else if (op == "STORE_i64") { expectedWidth = 2; isStore = true; }
  else if (op == "STORE_i96") { expectedWidth = 3; isStore = true; }
  else return false;

  if (!isStore) {
    if (MI.getNumExplicitOperands() < 5 ||
        !MI.getOperand(0).isReg() || !MI.getOperand(0).isDef() ||
        !MI.getOperand(0).getReg().isPhysical() ||
        !MI.getOperand(1).isFI() ||
        !MI.getOperand(3).isImm() || MI.getOperand(3).getImm() != 0) {
      return false;
    }
    int baseR = -1;
    unsigned w = 0;
    if (!parseGPRegBaseAndWidth(VTRI, MI.getOperand(0).getReg().asMCReg(), baseR, w) ||
        w != expectedWidth) {
      return false;
    }
    out.MI = const_cast<MachineInstr *>(&MI);
    out.isStore = false;
    out.baseR = baseR;
    out.widthWords = w;
    out.fi = MI.getOperand(1).getIndex();
    return true;
  } else {
    if (MI.getNumExplicitOperands() < 6 ||
        !MI.getOperand(0).isReg() || !MI.getOperand(0).isUse() ||
        !MI.getOperand(0).getReg().isPhysical() ||
        !MI.getOperand(2).isFI() ||
        !MI.getOperand(4).isImm() || MI.getOperand(4).getImm() != 0) {
      return false;
    }
    int baseR = -1;
    unsigned w = 0;
    if (!parseGPRegBaseAndWidth(VTRI, MI.getOperand(0).getReg().asMCReg(), baseR, w) ||
        w != expectedWidth) {
      return false;
    }
    out.MI = const_cast<MachineInstr *>(&MI);
    out.isStore = true;
    out.baseR = baseR;
    out.widthWords = w;
    out.fi = MI.getOperand(2).getIndex();
    return true;
  }
}

// Compute 64-bit GP32 register mask for all GP32 registers overlapped by a
// physical register operand.
static uint64_t regGP32Mask(const ValhallRegisterInfo *VTRI, MCRegister reg) {
  if (!reg.isValid()) return 0;
  std::string name = VTRI->getPhysRegName(reg);
  if (name.size() < 3 || name[0] != '$') return 0;
  char prefix = name[1];
  size_t numStart = 2;
  if (prefix == 'h' && name.size() >= 4 && name[2] == 'p') {
    // $hpN covers $h(2N)..$h(2N+2) -> 2 consecutive GP32 regs starting at rN?
    // Actually $hpN = {$h(2N), $h(2N+1), $h(2N+2)} -> r(N), r(N+1)
    numStart = 3;
    for (size_t i = numStart; i < name.size(); ++i)
      if (name[i] < '0' || name[i] > '9') return 0;
    int idx = std::stoi(name.substr(numStart));
    uint64_t m = 0;
    int r0 = (idx * 2) / 2;
    int r1 = (idx * 2 + 2) / 2;
    if (r0 >= 0 && r0 < 64) m |= (1ULL << r0);
    if (r1 >= 0 && r1 < 64) m |= (1ULL << r1);
    return m;
  }
  for (size_t i = numStart; i < name.size(); ++i)
    if (name[i] < '0' || name[i] > '9') return 0;
  int idx = std::stoi(name.substr(numStart));
  int baseR = -1;
  int count = 0;
  switch (prefix) {
    case 'h': baseR = idx / 2; count = 1; break;
    case 'r': baseR = idx;     count = 1; break;
    case 'd': baseR = idx * 2; count = 2; break;
    case 'p': baseR = idx * 2; count = 3; break;
    case 'q': baseR = idx * 2; count = 4; break;
    case 't': baseR = idx * 2; count = 6; break;
    case 'o': baseR = idx * 2; count = 8; break;
    default: return 0;
  }
  uint64_t m = 0;
  for (int k = 0; k < count; ++k) {
    int r = baseR + k;
    if (r >= 0 && r < 64) m |= (1ULL << r);
  }
  return m;
}

static uint64_t spillAccessRegMask(const SpillAccess &acc) {
  uint64_t m = 0;
  for (unsigned k = 0; k < acc.widthWords; ++k) {
    int r = acc.baseR + static_cast<int>(k);
    if (r >= 0 && r < 64) m |= (1ULL << r);
  }
  return m;
}

// Mirrors _anonymous_namespace_::Vectorize::VecInfo and CandTy.
struct VecInfo {
  int baseR = -1;
  unsigned widthWords = 0;
  SmallVector<unsigned, 4> memberIds;  // indices into memInfos (ordered low-to-high reg)
  bool abandoned = false;
};

struct CandTy {
  int kind = 0;      // 0 = raw MemInfo idx, 1 = VecInfo idx, 2 = consumed
  unsigned idx = 0;
};

class SpillVectorizerWindow {
public:
  const SmallVectorImpl<SpillAccess> &memInfos;
  BitVector &mergedFIs;
  SmallVector<VecInfo, 8> vecs;

  SpillVectorizerWindow(const SmallVectorImpl<SpillAccess> &m, BitVector &mf)
      : memInfos(m), mergedFIs(mf) {}

  void runAll() {
    const unsigned N = static_cast<unsigned>(memInfos.size());
    if (N < 2) return;

    BitVector window(N, false);
    BitVector blocked(N, false);

    for (unsigned i = 0; i < N; ++i) {
      blocked |= memInfos[i].conflicts;
      BitVector remaining = window;
      remaining.reset(blocked);
      if (window.count() >= 2 && remaining != window) {
        tryVectorize(window);
      }
      window.reset(blocked);
      window.set(i);
    }
    if (window.count() >= 2) {
      tryVectorize(window);
    }
  }

private:
  int candBaseR(const CandTy &c) const {
    return (c.kind == 1) ? vecs[c.idx].baseR : memInfos[c.idx].baseR;
  }

  unsigned candWidth(const CandTy &c) const {
    return (c.kind == 1) ? vecs[c.idx].widthWords : memInfos[c.idx].widthWords;
  }

  bool hasDistinctFIs(const CandTy &a, const CandTy &b) const {
    SmallVector<int, 4> fis;
    auto collect = [&](const CandTy &c) {
      if (c.kind == 1) {
        for (unsigned id : vecs[c.idx].memberIds) fis.push_back(memInfos[id].fi);
      } else {
        fis.push_back(memInfos[c.idx].fi);
      }
    };
    collect(a);
    collect(b);
    for (size_t i = 0; i < fis.size(); ++i) {
      if (fis[i] >= 0 && static_cast<unsigned>(fis[i]) < mergedFIs.size() &&
          mergedFIs.test(static_cast<unsigned>(fis[i]))) {
        return false;
      }
      for (size_t j = i + 1; j < fis.size(); ++j) {
        if (fis[i] == fis[j]) return false;
      }
    }
    return true;
  }

  bool tryAdjacent(CandTy &a, CandTy &b, BitVector &window) {
    if (a.kind == 2 || b.kind == 2) return false;
    int baseA = candBaseR(a);
    unsigned wA = candWidth(a);
    int baseB = candBaseR(b);
    unsigned wB = candWidth(b);
    if (baseA + static_cast<int>(wA) != baseB) return false;
    unsigned newW = wA + wB;
    if (newW < 2 || newW > 4) return false;
    if ((baseA & 1) != 0) return false;
    if (baseA + static_cast<int>(newW) > 64) return false;
    if (!hasDistinctFIs(a, b)) return false;

    if (a.kind == 0 && b.kind == 0) {
      VecInfo v;
      v.baseR = baseA;
      v.widthWords = newW;
      v.memberIds.push_back(a.idx);
      v.memberIds.push_back(b.idx);
      unsigned vIdx = static_cast<unsigned>(vecs.size());
      vecs.push_back(std::move(v));
      window.reset(a.idx);
      window.reset(b.idx);
      a.kind = 1;
      a.idx = vIdx;
      b.kind = 2;
      return true;
    }
    if (a.kind == 1 && b.kind == 0) {
      VecInfo &v = vecs[a.idx];
      v.widthWords = newW;
      v.memberIds.push_back(b.idx);
      window.reset(b.idx);
      b.kind = 2;
      return true;
    }
    if (a.kind == 1 && b.kind == 1) {
      VecInfo &va = vecs[a.idx];
      VecInfo &vb = vecs[b.idx];
      va.widthWords = newW;
      for (unsigned id : vb.memberIds) va.memberIds.push_back(id);
      vb.abandoned = true;
      b.kind = 2;
      return true;
    }
    if (a.kind == 0 && b.kind == 1) {
      VecInfo &vb = vecs[b.idx];
      SmallVector<unsigned, 4> merged;
      merged.push_back(a.idx);
      for (unsigned id : vb.memberIds) merged.push_back(id);
      vb.baseR = baseA;
      vb.widthWords = newW;
      vb.memberIds = std::move(merged);
      window.reset(a.idx);
      a.kind = 1;
      a.idx = b.idx;
      b.kind = 2;
      return true;
    }
    return false;
  }

  void adjacentMerge(SmallVectorImpl<CandTy> &cands, BitVector &window) {
    if (cands.size() < 2) return;
    std::sort(cands.begin(), cands.end(), [&](const CandTy &x, const CandTy &y) {
      int rx = candBaseR(x);
      int ry = candBaseR(y);
      if (rx != ry) return rx < ry;
      return x.idx < y.idx;
    });

    size_t i = 0;
    while (i + 1 < cands.size()) {
      if (cands[i].kind == 2) { ++i; continue; }
      size_t next = i + 1;
      if (candBaseR(cands[i]) + static_cast<int>(candWidth(cands[i])) !=
          candBaseR(cands[next])) {
        ++i;
        continue;
      }
      if (tryAdjacent(cands[i], cands[next], window)) {
        size_t j = next + 1;
        while (j < cands.size() &&
               candBaseR(cands[i]) + static_cast<int>(candWidth(cands[i])) ==
                   candBaseR(cands[j])) {
          if (!tryAdjacent(cands[i], cands[j], window)) break;
          ++j;
        }
        i = j;
      } else {
        ++i;
      }
    }
  }

  void tryVectorize(BitVector &window) {
    SmallVector<CandTy, 16> cands1, cands2, cands3;
    for (int id = window.find_first(); id >= 0; id = window.find_next(id)) {
      const SpillAccess &acc = memInfos[static_cast<size_t>(id)];
      if (acc.fi >= 0 && static_cast<unsigned>(acc.fi) < mergedFIs.size() &&
          mergedFIs.test(static_cast<unsigned>(acc.fi))) {
        window.reset(static_cast<unsigned>(id));
        continue;
      }
      CandTy c{0, static_cast<unsigned>(id)};
      if (acc.widthWords == 1)      cands1.push_back(c);
      else if (acc.widthWords == 2) cands2.push_back(c);
      else if (acc.widthWords == 3) cands3.push_back(c);
    }

    // Step 1: Pair adjacent width-1 candidates (and extend consecutive runs).
    adjacentMerge(cands1, window);

    // Step 2: Promote newly formed width-2 VecInfos into cands2, and index
    // remaining width-1 singletons by GP32 register index.
    CandTy singletons[64];
    for (int r = 0; r < 64; ++r) singletons[r] = CandTy{2, 0};

    for (const CandTy &c : cands1) {
      if (c.kind == 2) continue;
      unsigned w = candWidth(c);
      if (w == 2) {
        cands2.push_back(c);
      } else if (w == 1) {
        int r = candBaseR(c);
        if (r >= 0 && r < 64) singletons[r] = c;
      }
    }

    // Step 3: Pair adjacent width-2 candidates into width-4.
    adjacentMerge(cands2, window);

    // Step 4: Extend width-3 candidates with singleton at baseR + 3 -> width-4.
    for (CandTy &c : cands3) {
      if (c.kind == 2) continue;
      int wantR = candBaseR(c) + 3;
      if (wantR >= 0 && wantR < 64 && singletons[wantR].kind != 2) {
        tryAdjacent(c, singletons[wantR], window);
      }
    }

    // Step 5: Extend remaining width-2 candidates with singleton at baseR + 2 -> width-3.
    for (CandTy &c : cands2) {
      if (c.kind != 0) continue;  // mirrors oracle piVar21[1] == 0 check
      int wantR = candBaseR(c) + 2;
      if (wantR >= 0 && wantR < 64 && singletons[wantR].kind != 2) {
        tryAdjacent(c, singletons[wantR], window);
      }
    }
  }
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

    const int fiEnd = MFI.getObjectIndexEnd();
    if (fiEnd <= 0) return false;

    // 1. Identify eligible stack slots: live, size in {4, 8, 12}, and ONLY
    //    referenced by offset-0 LOAD/STORE matching the slot size.
    BitVector ineligibleFIs(static_cast<unsigned>(fiEnd), false);
    SmallVector<int, 32> activeSpillFIs;
    int64_t minSpillOffset = INT64_MAX;
    int64_t maxSpillEnd = 0;
    bool hasValidBudget = false;  // Only enforce once MaliMachineFunctionInfo::SpillFIs is tracked separately from non-spill allocas

    for (int fi = 0; fi < fiEnd; ++fi) {
      if (MFI.isDeadObjectIndex(fi)) {
        ineligibleFIs.set(static_cast<unsigned>(fi));
        continue;
      }
      int64_t sz = MFI.getObjectSize(fi);
      if (sz <= 0) {
        ineligibleFIs.set(static_cast<unsigned>(fi));
        continue;
      }
      if (MFI.isSpillSlotObjectIndex(fi)) {
        activeSpillFIs.push_back(fi);
        int64_t off = MFI.getObjectOffset(fi);
        if (off < 0) {
          hasValidBudget = false;
        } else {
          minSpillOffset = std::min(minSpillOffset, off);
          maxSpillEnd = std::max(maxSpillEnd, off + sz);
        }
      }
      if (sz != 4 && sz != 8 && sz != 12) {
        ineligibleFIs.set(static_cast<unsigned>(fi));
      }
    }
    if (activeSpillFIs.empty() || minSpillOffset == INT64_MAX) {
      hasValidBudget = false;
    }

    for (const MachineBasicBlock &MBB : MF) {
      for (const MachineInstr &MI : MBB) {
        SpillAccess tmp;
        bool isSpill = extractSpillAccess(MI, VTII, VTRI, tmp);
        for (const MachineOperand &MO : MI.operands()) {
          if (!MO.isFI()) continue;
          int fi = MO.getIndex();
          if (fi < 0 || fi >= fiEnd) continue;
          if (!isSpill || fi != tmp.fi ||
              MFI.getObjectSize(fi) != static_cast<int64_t>(tmp.widthWords * 4u)) {
            ineligibleFIs.set(static_cast<unsigned>(fi));
          }
        }
      }
    }

    BitVector mergedFIs(static_cast<unsigned>(fiEnd), false);
    bool changed = false;

    // 2. Two-pass function traversal matching libGLES_mali.so 0x1f448c0:
    //    Pass 0: STORES across all MBBs (each MBB scanned backwards)
    //    Pass 1: LOADS  across all MBBs (each MBB scanned backwards)
    for (int pass = 0; pass < 2; ++pass) {
      const bool wantStore = (pass == 0);

      for (MachineBasicBlock &MBB : MF) {
        SmallVector<MachineInstr *, 64> mbbInstrs;
        for (MachineInstr &MI : MBB) mbbInstrs.push_back(&MI);
        if (mbbInstrs.size() < 2) continue;

        SmallVector<SpillAccess, 32> memInfos;
        // Track which already-seen (later in MBB) MemInfos are blocked from
        // moving up past the current instruction.
        BitVector blockedSoFar;

        for (int pos = static_cast<int>(mbbInstrs.size()) - 1; pos >= 0; --pos) {
          MachineInstr *MI = mbbInstrs[static_cast<size_t>(pos)];

          // First check if MI is a candidate spill access of the current pass.
          SpillAccess acc;
          bool isCand = extractSpillAccess(*MI, VTII, VTRI, acc) &&
                        acc.isStore == wantStore &&
                        acc.fi >= 0 &&
                        acc.fi < fiEnd &&
                        !ineligibleFIs.test(static_cast<unsigned>(acc.fi)) &&
                        !mergedFIs.test(static_cast<unsigned>(acc.fi));

          if (isCand) {
            unsigned id = static_cast<unsigned>(memInfos.size());
            acc.pos = static_cast<unsigned>(pos);
            acc.id = id;
            acc.conflicts = blockedSoFar;
            acc.conflicts.resize(id + 1, false);
            uint64_t myMask = spillAccessRegMask(acc);
            for (unsigned prev = 0; prev < id; ++prev) {
              if (memInfos[prev].fi == acc.fi ||
                  (spillAccessRegMask(memInfos[prev]) & myMask) != 0) {
                acc.conflicts.set(prev);
              }
            }
            memInfos.push_back(std::move(acc));
            blockedSoFar.resize(id + 1, false);
            continue;
          }

          if (memInfos.empty()) continue;

          // Non-candidate instruction: check hazards against all seen memInfos.
          if (MI->isCall() || MI->isTerminator() || MI->hasUnmodeledSideEffects()) {
            blockedSoFar.set(0, static_cast<unsigned>(memInfos.size()));
            continue;
          }

          uint64_t clobberMask = 0;
          SmallVector<int, 2> touchedFIs;
          for (const MachineOperand &MO : MI->operands()) {
            if (MO.isReg() && MO.getReg().isPhysical()) {
              if (MO.isDef() || (!wantStore && MO.isUse())) {
                clobberMask |= regGP32Mask(VTRI, MO.getReg().asMCReg());
              }
            } else if (MO.isFI()) {
              if (wantStore ? (MI->mayLoad() || MI->mayStore()) : MI->mayStore()) {
                touchedFIs.push_back(MO.getIndex());
              }
            }
          }

          if (clobberMask != 0 || !touchedFIs.empty()) {
            for (unsigned prev = 0; prev < memInfos.size(); ++prev) {
              if (blockedSoFar.test(prev)) continue;
              if ((spillAccessRegMask(memInfos[prev]) & clobberMask) != 0) {
                blockedSoFar.set(prev);
                continue;
              }
              for (int tfi : touchedFIs) {
                if (memInfos[prev].fi == tfi) {
                  blockedSoFar.set(prev);
                  break;
                }
              }
            }
          }
        }

        if (memInfos.size() < 2) continue;

        // Normalize conflict bitvectors to full size N.
        const unsigned N = static_cast<unsigned>(memInfos.size());
        for (auto &m : memInfos) m.conflicts.resize(N, false);

        SpillVectorizerWindow vectorizer(memInfos, mergedFIs);
        vectorizer.runAll();
        if (vectorizer.vecs.empty()) continue;

        // Commit VecInfos in exact creation order (commitVecs 0x1f49160).
        DenseSet<MachineInstr *> consumedMIs;
        for (const VecInfo &vi : vectorizer.vecs) {
          if (vi.abandoned || vi.memberIds.size() < 2) continue;

          bool alreadyMerged = false;
          for (unsigned id : vi.memberIds) {
            int fi = memInfos[id].fi;
            if (fi >= 0 && static_cast<unsigned>(fi) < mergedFIs.size() &&
                mergedFIs.test(static_cast<unsigned>(fi))) {
              alreadyMerged = true;
              break;
            }
          }
          if (alreadyMerged) continue;

          const unsigned width = vi.widthWords;
          const unsigned bytes = width * 4u;
          const MCRegister vecReg = lookupVecReg(VTRI, vi.baseR, width);
          const unsigned vecOp = wantStore ? VTII->getSpillStoreOpcode(bytes)
                                           : VTII->getSpillLoadOpcode(bytes);
          if (!vecReg.isValid() || vecOp == 0) continue;

          const Align align(width == 2 ? 8 : 16);
          int newFI = MFI.CreateStackObject(bytes, align, /*isSpillSlot=*/true);

          // Budget check matching commitVecs (0x1f49160 lines 144-215).
          if (hasValidBudget) {
            SmallVector<int, 32> trialFIs;
            for (int fi : activeSpillFIs) {
              bool isMember = false;
              for (unsigned id : vi.memberIds) {
                if (memInfos[id].fi == fi) { isMember = true; break; }
              }
              if (!isMember) trialFIs.push_back(fi);
            }
            trialFIs.push_back(newFI);
            TFL->orderFrameObjects(MF, trialFIs);
            int64_t endOff = minSpillOffset;
            for (int fi : trialFIs) {
              uint64_t a = MFI.getObjectAlign(fi).value();
              if (a < 1) a = 1;
              endOff = static_cast<int64_t>(
                           alignTo(static_cast<uint64_t>(endOff), a)) +
                       MFI.getObjectSize(fi);
            }
            if (endOff > maxSpillEnd) {
              MFI.RemoveStackObject(newFI);
              continue;
            }
            activeSpillFIs = std::move(trialFIs);
          }

          if (static_cast<unsigned>(newFI) >= mergedFIs.size()) {
            mergedFIs.resize(static_cast<unsigned>(newFI) + 1, false);
          }
          mergedFIs.set(static_cast<unsigned>(newFI));

          DenseMap<int, int64_t> fiToOffset;
          unsigned anchorPos = ~0u;
          int64_t runningOff = 0;
          for (unsigned id : vi.memberIds) {
            const SpillAccess &m = memInfos[id];
            fiToOffset[m.fi] = runningOff;
            runningOff += static_cast<int64_t>(m.widthWords * 4u);
            mergedFIs.set(static_cast<unsigned>(m.fi));
            MFI.RemoveStackObject(m.fi);
            anchorPos = std::min(anchorPos, m.pos);
            consumedMIs.insert(m.MI);
          }

          MachineInstr *anchorMI = mbbInstrs[anchorPos];
          auto insertPt = anchorMI->getIterator();
          const DebugLoc DL = anchorMI->getDebugLoc();

          if (wantStore) {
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

          // Rewrite all OTHER accesses to the merged FIs across MF.
          for (MachineBasicBlock &OtherMBB : MF) {
            for (MachineInstr &OtherMI : OtherMBB) {
              if (consumedMIs.count(&OtherMI)) continue;
              SpillAccess acc;
              if (!extractSpillAccess(OtherMI, VTII, VTRI, acc)) continue;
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

        for (MachineInstr *DeadMI : consumedMIs) {
          DeadMI->eraseFromParent();
        }
      }
    }

    if (!changed) return false;

    // 3. Re-layout stack frame offsets using ValhallFrameLowering::orderFrameObjects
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
