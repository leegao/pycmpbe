// ValhallFinalize: native C++17 MachineFunctionPass mirroring
// ValhallFinalize::runOnMachineFunction (libGLES_mali.so RVA 0x1e6bc10),
// Mali::LiveRange::getMergeCost (0x23fc9a0), and DepSlotHelper::setWaitMask (0x1e7d230).

#include "valhall_finalize.h"
#include "valhall_target.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/CodeGen/LivePhysRegs.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include "llvm/Support/raw_ostream.h"
#include <string>
#include <utility>

using namespace llvm;

namespace pyllvm {

namespace {

// Valhall 9-bit modifier IDs (verified from libGLES_mali.so 0x1e6bc10).
constexpr uint32_t MOD_TEX_LOD_COMPUTED = 71;             // 0x47
constexpr uint32_t MOD_TEX_LOD_COMPUTED_FORCE_DELTA = 74; // 0x4a
constexpr uint32_t MOD_TEX_SKIP = 306;                    // 0x132
constexpr uint32_t MOD_FLOW_SKIP = 85;        // 0x55
constexpr uint32_t MOD_FLOW_END = 91;         // 0x5b
constexpr uint32_t MOD_FLOW_RECONVERGE = 269; // 0x10d
constexpr uint32_t MOD_SLOT0 = 307;           // 0x133
constexpr uint32_t MOD_SLOT1 = 308;           // 0x134
constexpr uint32_t MOD_SLOT2 = 309;           // 0x135
constexpr uint32_t MOD_SLOT_BARRIER = 310;    // 0x136
constexpr uint32_t MOD_WAIT_ALL = 353;        // 0x161
constexpr uint32_t MOD_WAIT0 = 354;           // 0x162 (0b001)
constexpr uint32_t MOD_WAIT01 = 355;          // 0x163 (0b011)
constexpr uint32_t MOD_WAIT012 = 356;         // 0x164 (0b111)
constexpr uint32_t MOD_WAIT_DISCARD = 357;    // 0x165 (0x47)
constexpr uint32_t MOD_WAIT02 = 358;          // 0x166 (0b101)
constexpr uint32_t MOD_WAIT1 = 359;           // 0x167 (0b010)
constexpr uint32_t MOD_WAIT12 = 360;          // 0x168 (0b110)
constexpr uint32_t MOD_WAIT2 = 361;           // 0x169 (0b100)

// cl::opt defaults verified from libGLES_mali.so .init_array:
//   valhall-max-msgs-per-slot (*0x314dc60) = 15 (0xf)
//   valhall-msg-latency       (*0x314ee20) = 25 (0x19)
constexpr uint32_t kMaxMsgsPerSlot = 15;
constexpr uint32_t kMsgLatency = 25;

static int64_t packMods64(ArrayRef<uint32_t> mods) {
  if (mods.empty()) return 0;
  uint64_t u = static_cast<uint64_t>(mods.size()) & 0x3FFu;
  for (size_t i = 0; i < mods.size() && i < 6; ++i) {
    u |= (static_cast<uint64_t>(mods[i] & 0x1FFu) << (10 + 9 * i));
  }
  return static_cast<int64_t>(u);
}

static SmallVector<uint32_t, 12> unpackModsFromMO(const MachineOperand &MO) {
  SmallVector<uint32_t, 12> out;
  APInt v(128, 0);
  if (MO.isImm()) {
    v = APInt(128, static_cast<uint64_t>(MO.getImm()));
  } else if (MO.isSymbol()) {
    StringRef S(MO.getSymbolName());
    if (S.startswith("i128 ")) {
      S = S.drop_front(5).trim();
      v = APInt(128, S, 10);
    } else {
      return out;
    }
  } else {
    return out;
  }
  uint32_t cnt = static_cast<uint32_t>(v.extractBitsAsZExtValue(10, 0));
  if (cnt > 12) cnt = 12;
  for (uint32_t i = 0; i < cnt; ++i) {
    uint32_t bitPos = 10 + 9 * i;
    if (bitPos + 9 <= 128) {
      out.push_back(static_cast<uint32_t>(v.extractBitsAsZExtValue(9, bitPos)));
    }
  }
  return out;
}

static void writeModsToMO(MachineInstr &MI, unsigned opIdx,
                          ArrayRef<uint32_t> mods) {
  if (mods.empty()) {
    if (MI.getOperand(opIdx).isImm()) {
      MI.getOperand(opIdx).setImm(0);
    }
    return;
  }
  APInt v(128, static_cast<uint64_t>(mods.size()) & 0x3FFu);
  for (size_t i = 0; i < mods.size() && i < 12; ++i) {
    APInt m(128, static_cast<uint64_t>(mods[i] & 0x1FFu));
    v |= m.shl(static_cast<unsigned>(10 + 9 * i));
  }
  if (v.getActiveBits() <= 64 && MI.getOperand(opIdx).isImm()) {
    MI.getOperand(opIdx).setImm(static_cast<int64_t>(v.getZExtValue()));
  } else {
    SmallString<48> buf;
    buf.append("i128 ");
    v.toStringUnsigned(buf, 10);
    MachineFunction *MF = MI.getParent()->getParent();
    const char *sym = MF->createExternalSymbolName(buf.str());
    MI.getOperand(opIdx).ChangeToES(sym);
  }
}

static bool isWaitMod(uint32_t m) {
  return m >= MOD_WAIT_ALL && m <= 362;
}

static bool isFlowMod(uint32_t m) {
  return m == MOD_FLOW_SKIP || m == MOD_FLOW_END || m == MOD_FLOW_RECONVERGE;
}

static uint32_t waitMaskToMod(uint32_t mask) {
  if (mask == 0) return 0;
  if (mask == 0xFFFFFFFFu || (mask & 0x80u)) return MOD_WAIT_ALL;
  if (mask == 0x47u) return MOD_WAIT_DISCARD;
  switch (mask & 0x7u) {
    case 0x1: return MOD_WAIT0;
    case 0x2: return MOD_WAIT1;
    case 0x3: return MOD_WAIT01;
    case 0x4: return MOD_WAIT2;
    case 0x5: return MOD_WAIT02;
    case 0x6: return MOD_WAIT12;
    case 0x7: return MOD_WAIT012;
    default:  return MOD_WAIT_ALL;
  }
}

static int getModOperandIdx(const MachineInstr &MI) {
  if (MI.getNumOperands() == 0) return -1;
  for (int i = static_cast<int>(MI.getNumOperands()) - 1; i >= 0; --i) {
    const MachineOperand &MO = MI.getOperand(i);
    if (MO.isImm()) return i;
    if (MO.isSymbol() && StringRef(MO.getSymbolName()).startswith("i128 ")) return i;
    if (!MO.isImplicit()) break;
  }
  return -1;
}

static void appendMod(MachineInstr &MI, uint32_t mod) {
  int idx = getModOperandIdx(MI);
  if (idx < 0) return;
  auto mods = unpackModsFromMO(MI.getOperand(idx));
  if (std::find(mods.begin(), mods.end(), mod) != mods.end()) return;
  mods.push_back(mod);
  writeModsToMO(MI, static_cast<unsigned>(idx), mods);
}

static bool hasAnyFlowMod(const MachineInstr &MI) {
  int idx = getModOperandIdx(MI);
  if (idx < 0) return false;
  auto mods = unpackModsFromMO(MI.getOperand(idx));
  for (uint32_t m : mods) {
    if (isFlowMod(m) || isWaitMod(m)) return true;
  }
  return false;
}

static bool hasMod(const MachineInstr &MI, uint32_t target) {
  int idx = getModOperandIdx(MI);
  if (idx < 0) return false;
  auto mods = unpackModsFromMO(MI.getOperand(idx));
  for (uint32_t m : mods) {
    if (m == target) return true;
  }
  return false;
}

static bool replaceMod(MachineInstr &MI, uint32_t fromMod, uint32_t toMod) {
  int idx = getModOperandIdx(MI);
  if (idx < 0) return false;
  auto mods = unpackModsFromMO(MI.getOperand(idx));
  bool changed = false;
  for (uint32_t &m : mods) {
    if (m == fromMod) {
      m = toMod;
      changed = true;
    }
  }
  if (changed) {
    writeModsToMO(MI, static_cast<unsigned>(idx), mods);
  }
  return changed;
}

static void setFlowMod(MachineInstr &MI, uint32_t flow) {
  int idx = getModOperandIdx(MI);
  if (idx < 0) return;
  auto mods = unpackModsFromMO(MI.getOperand(idx));
  for (uint32_t m : mods) {
    if (isFlowMod(m)) return;
  }
  mods.push_back(flow);
  writeModsToMO(MI, static_cast<unsigned>(idx), mods);
}

static void setWaitMod(MachineInstr &MI, uint32_t waitMod) {
  if (waitMod == 0) return;
  int idx = getModOperandIdx(MI);
  if (idx < 0) return;
  auto mods = unpackModsFromMO(MI.getOperand(idx));
  for (uint32_t &m : mods) {
    if (isWaitMod(m)) {
      m = waitMod;
      writeModsToMO(MI, static_cast<unsigned>(idx), mods);
      return;
    }
  }
  mods.push_back(waitMod);
  writeModsToMO(MI, static_cast<unsigned>(idx), mods);
}

static bool isBlendOp(StringRef Op) {
  return Op.startswith("BLEND_") || Op == "CALL_NOSTACK_NORET_BLEND";
}

static bool isAsyncProducerOp(StringRef Op) {
  return Op.startswith("LOAD_") || Op.startswith("STORE_") ||
         Op.startswith("LD_") || Op.startswith("ST_") ||
         Op.startswith("LEA_ATTR") || Op.startswith("TEX_") ||
         Op.startswith("ATOM_") || Op.startswith("ATEST") ||
         Op.startswith("ZS_EMIT") || Op.startswith("BLEND_FRAG_TERM_") ||
         Op == "BARRIER";
}

static bool isFixedSlot0Op(StringRef Op) {
  return Op.startswith("ATEST") || Op.startswith("ZS_EMIT") ||
         Op.startswith("BLEND_FRAG_TERM_");
}

static bool isFixedBarrierOp(StringRef Op) {
  return Op == "BARRIER";
}

static bool isStoreAsyncOp(StringRef Op) {
  return Op.startswith("STORE_") || Op.startswith("ST_") || Op.startswith("ATOM_");
}

static bool isMemDependencyOp(StringRef Op) {
  return Op.startswith("LOAD_") || Op.startswith("LD_") ||
         Op.startswith("STORE_") || Op.startswith("ST_") ||
         Op.startswith("ATOM_") || Op == "BARRIER";
}

static int getFixedStackIndex(const MachineInstr &MI) {
  for (const MachineMemOperand *MMO : MI.memoperands()) {
    if (const PseudoSourceValue *PSV = MMO->getPseudoValue()) {
      if (const auto *FS = dyn_cast<FixedStackPseudoSourceValue>(PSV)) {
        return FS->getFrameIndex();
      }
    }
  }
  return -1;
}

static int64_t getMemOpByteSize(StringRef Op) {
  if (Op.endswith("_i8") || Op.endswith("_s8") || Op.endswith("_u8")) return 1;
  if (Op.endswith("_i16") || Op.endswith("_s16") || Op.endswith("_u16") || Op.endswith("_f16")) return 2;
  if (Op.endswith("_i32") || Op.endswith("_s32") || Op.endswith("_u32") || Op.endswith("_f32")) return 4;
  if (Op.endswith("_i64") || Op.endswith("_v2i32") || Op.endswith("_v2f32")) return 8;
  if (Op.endswith("_i96") || Op.endswith("_v3i32") || Op.endswith("_v3f32")) return 12;
  if (Op.endswith("_i128") || Op.endswith("_v4i32") || Op.endswith("_v4f32")) return 16;
  return 4;
}

/// Extract [offset, offset + size) for a post-MaliFIElimination $threadlocalpointer
/// stack spill/reload (STORE_* / LOAD_*), returning false if not a stack access.
static bool getThreadLocalStackRange(const MachineInstr &MI, StringRef Op,
                                     const ValhallRegisterInfo &TRI,
                                     int64_t &OutStart, int64_t &OutEnd) {
  if (!Op.startswith("STORE_") && !Op.startswith("LOAD_")) return false;
  for (unsigned i = 0, e = MI.getNumOperands(); i < e; ++i) {
    const MachineOperand &MO = MI.getOperand(i);
    if (MO.isReg() && MO.getReg().isPhysical() &&
        StringRef(TRI.getPhysRegName(MO.getReg())) == "$threadlocalpointer") {
      // Operands after base reg are: base_mod_imm (i+1), offset_imm (i+2).
      if (i + 2 < e && MI.getOperand(i + 2).isImm()) {
        int64_t off = MI.getOperand(i + 2).getImm();
        OutStart = off;
        OutEnd = off + getMemOpByteSize(Op);
        return true;
      }
    }
  }
  return false;
}

static bool mayMemAlias(const MachineInstr &StoreMI, StringRef StoreOp,
                        const MachineInstr &LoadMI, StringRef LoadOp,
                        const ValhallRegisterInfo &TRI,
                        bool crossBB = false) {
  if (LoadOp == "BARRIER") return true;
  if (!isMemDependencyOp(LoadOp)) return false;
  if (StoreMI.memoperands_empty() || LoadMI.memoperands_empty()) return false;
  if (LoadOp.startswith("LD_PKA_") || LoadOp.startswith("LD_VAR_")) return false;
  if (StoreOp.startswith("ST_CVT_")) {
    // Intra-BB ValhallClauseDepAnalysis calls MachineInstr::mayAlias(AA), which
    // proves NoAlias for ST_CVT vs LD_ATTR/LOAD/ST_CVT on distinct scopes.
    // Cross-BB propagation uses coarse 6-bit LocBitSet memory bits (0x81..0x86)
    // without AA, so cross-BB ST_CVT aliases LD_ATTR and ST_CVT.
    if (!crossBB) {
      if (LoadOp.startswith("LD_ATTR_") || LoadOp.startswith("LOAD_") ||
          LoadOp.startswith("ST_CVT_")) {
        return false;
      }
    } else {
      if (LoadOp.startswith("LOAD_")) return false;
    }
  }
  if (!crossBB) {
    bool allInvariant = true;
    for (const MachineMemOperand *MMO : LoadMI.memoperands()) {
      if (!MMO->isInvariant()) { allInvariant = false; break; }
    }
    if (allInvariant) return false;
  }
  int64_t sStart = 0, sEnd = 0, lStart = 0, lEnd = 0;
  bool sIsStack = getThreadLocalStackRange(StoreMI, StoreOp, TRI, sStart, sEnd);
  bool lIsStack = getThreadLocalStackRange(LoadMI, LoadOp, TRI, lStart, lEnd);
  if (sIsStack || lIsStack) {
    if (!(sIsStack && lIsStack)) return false;
    return sStart < lEnd && lStart < sEnd;
  }
  int storeFI = getFixedStackIndex(StoreMI);
  int loadFI = getFixedStackIndex(LoadMI);
  if (storeFI >= 0 || loadFI >= 0) {
    return storeFI >= 0 && storeFI == loadFI;
  }
  unsigned storeAS = (*StoreMI.memoperands_begin())->getAddrSpace();
  unsigned loadAS = (*LoadMI.memoperands_begin())->getAddrSpace();
  if (storeAS != loadAS) return false;
  return true;
}

struct LRSegment {
  uint32_t Start;
  uint32_t End;
  bool StartIsDef;
  bool EndIsWait;
};

struct MergeCost {
  uint32_t OverlapBeforeWait = 0;
  uint32_t DelayAfterWait = 0;
  uint32_t MaxInFlight = 0;
};

struct ValhallLiveRange {
  SmallVector<LRSegment, 4> Segs;

  uint32_t beginIndex() const {
    return Segs.empty() ? 0 : Segs.front().Start;
  }

  uint32_t totalLength() const {
    uint32_t len = 0;
    for (const auto &S : Segs) {
      if (S.End > S.Start) {
        len += ((S.End & ~3u) - (S.Start & ~3u)) >> 2;
      }
    }
    return len;
  }

  /// Mirrors Mali::LiveRange::getMergeCost (libGLES_mali.so 0x23fc9a0).
  MergeCost getMergeCost(const ValhallLiveRange &Other) const {
    MergeCost MC;
    if (Segs.empty() || Other.Segs.empty()) return MC;

    uint32_t OtherBegin = Other.Segs.front().Start;
    uint32_t OtherEnd = Other.Segs.back().End;
    uint32_t ThisBegin = Segs.front().Start;
    uint32_t ThisEnd = Segs.back().End;

    if (!(OtherBegin < ThisEnd && ThisBegin < OtherEnd)) {
      return MC;
    }

    size_t i = 0;
    while (i < Segs.size() && Segs[i].End <= OtherBegin) ++i;
    if (i == Segs.size()) return MC;

    uint32_t FirstThisStart = Segs[i].Start;
    if (FirstThisStart >= OtherEnd) return MC;

    size_t j = 0;
    while (j < Other.Segs.size() &&
           !(Other.Segs[j].Start > FirstThisStart && Other.Segs[j].EndIsWait)) {
      ++j;
    }
    uint32_t OtherWait =
        (j < Other.Segs.size()) ? Other.Segs[j].End : Other.Segs.back().End;

    size_t k = i;
    while (k < Segs.size() && !Segs[k].EndIsWait && Segs[k].End < OtherWait) {
      ++k;
    }
    uint32_t ThisWait =
        (k < Segs.size()) ? Segs[k].End : Segs.back().End;

    uint32_t FirstWait = std::min(OtherWait, ThisWait);
    uint32_t LastWait = std::max(ThisWait, OtherEnd);

    uint32_t StartRef = OtherBegin;
    if (FirstWait == OtherWait) {
      uint32_t PrevDef = Segs.front().Start;
      for (size_t p = Segs.size(); p > 0; --p) {
        if (Segs[p - 1].StartIsDef && Segs[p - 1].Start < OtherWait) {
          PrevDef = Segs[p - 1].Start;
          break;
        }
      }
      StartRef = std::max(PrevDef, OtherBegin);
    }

    int32_t DiffBefore = static_cast<int32_t>(FirstWait) - static_cast<int32_t>(StartRef);
    int32_t DiffAfter = static_cast<int32_t>(LastWait) - static_cast<int32_t>(FirstWait);
    MC.OverlapBeforeWait = static_cast<uint32_t>(DiffBefore >= 0 ? (DiffBefore >> 4) : 0);
    MC.DelayAfterWait = static_cast<uint32_t>(DiffAfter >= 0 ? (DiffAfter >> 4) : 0);

    uint32_t cur = 0;
    uint32_t maxCur = 0;
    for (const auto &S : Segs) {
      if (S.End <= OtherBegin) continue;
      if (S.Start >= OtherEnd) break;
      if (S.StartIsDef) ++cur;
      if (S.EndIsWait) {
        if (cur > maxCur) maxCur = cur;
        cur = 0;
      }
    }
    if (cur > maxCur) maxCur = cur;
    MC.MaxInFlight = maxCur;
    return MC;
  }

  void trim() {
    SmallVector<LRSegment, 8> out;
    bool prevEndedWithWait = false;
    uint32_t prevEnd = 0;
    for (const auto &S : Segs) {
      if (S.Start >= S.End) continue;
      if (prevEndedWithWait && (S.Start & ~3u) == (prevEnd & ~3u) && !S.StartIsDef) {
        // Continuation right after a wait without a new def is dead.
        prevEndedWithWait = S.EndIsWait;
        prevEnd = S.End;
        continue;
      }
      out.push_back(S);
      prevEndedWithWait = S.EndIsWait;
      prevEnd = S.End;
    }
    Segs = std::move(out);
  }

  /// Mirrors Mali::LiveRange::merge (libGLES_mali.so 0x023fdf30).
  void merge(const ValhallLiveRange &OtherIn) {
    if (OtherIn.Segs.empty()) return;
    if (Segs.empty()) {
      Segs = OtherIn.Segs;
      return;
    }
    ValhallLiveRange Other = OtherIn;
    // Step 1: Truncate segments in Other that cross a wait in *this.
    bool truncatedOther = false;
    for (const auto &S1 : Segs) {
      if (!S1.EndIsWait) continue;
      for (auto &S2 : Other.Segs) {
        if (S2.Start < S1.End && S1.End < S2.End) {
          S2.End = S1.End;
          S2.EndIsWait = true;
          truncatedOther = true;
          break;
        }
      }
    }
    if (truncatedOther) Other.trim();

    // Step 2: Two-pointer sweep-line merge producing disjoint sorted segments.
    SmallVector<LRSegment, 8> out;
    size_t ia = 0, ib = 0;
    auto A = Segs;
    auto B = Other.Segs;
    bool anySplit = false;
    while (ia < A.size() && ib < B.size()) {
      LRSegment *P = &A[ia];
      LRSegment *Q = &B[ib];
      bool pIsA = true;
      if (Q->Start < P->Start) {
        std::swap(P, Q);
        pIsA = false;
      }
      if (Q->Start >= P->End) {
        out.push_back(*P);
        if (pIsA) ++ia; else ++ib;
      } else {
        if ((P->Start & ~3u) != (Q->Start & ~3u)) {
          // Mali::LiveRange::merge (0x023fdf30 lines 189-193): split prefix ends
          // at Q->Start.getBaseIndex() (Slot_Block, stripping |2) so getMergeCost
          // does not mistake the split boundary for a wait at Q->Start.
          out.push_back({P->Start, Q->Start & ~3u, P->StartIsDef, false});
          P->Start = Q->Start;
          P->StartIsDef = Q->StartIsDef;
        }
        // Now P->Start and Q->Start are on the same instruction.
        LRSegment *Short = P;
        LRSegment *Long = Q;
        bool shortIsA = pIsA;
        if (Q->End < P->End) {
          Short = Q;
          Long = P;
          shortIsA = !pIsA;
        }
        if ((Short->End & ~3u) == (Long->End & ~3u)) {
          // Mali::LiveRange::merge (0x023fdf30 lines 221-228): same-instruction
          // ends coalesce keeping the higher SlotIndex (preserving EndIsWait).
          Long->Start = Q->Start;
          Long->StartIsDef = Long->StartIsDef || Short->StartIsDef;
          if (Short->End > Long->End) Long->End = Short->End;
          Long->EndIsWait = Long->EndIsWait || Short->EndIsWait;
          if (shortIsA) ++ia; else ++ib;
        } else {
          out.push_back({Short->Start, Short->End,
                         Short->StartIsDef || Long->StartIsDef,
                         Short->EndIsWait});
          // Mali::LiveRange::merge (0x023fdf30 line 242): suffix starts at
          // Short->End.getBaseIndex() (Slot_Block, stripping |2).
          Long->Start = Short->End & ~3u;
          Long->StartIsDef = false;
          if (shortIsA) ++ia; else ++ib;
        }
        anySplit = true;
      }
    }
    while (ia < A.size()) out.push_back(A[ia++]);
    while (ib < B.size()) out.push_back(B[ib++]);
    Segs = std::move(out);
    if (anySplit) trim();
  }
};

struct DepSlotCandidate {
  uint32_t DepId;
  MachineInstr *Producer;
  ValhallLiveRange LR;
};

static void collectRegUnits(const MachineOperand &MO,
                            const ValhallRegisterInfo &TRI,
                            SmallVectorImpl<unsigned> &Units) {
  if (!MO.isReg() || !MO.getReg().isPhysical()) return;
  if (StringRef(TRI.getPhysRegName(MO.getReg())).contains("hiddenreg")) return;
  for (MCRegUnitIterator UI(MO.getReg(), &TRI); UI.isValid(); ++UI) {
    Units.push_back(*UI);
  }
}

static bool hasOverlap(ArrayRef<unsigned> A, ArrayRef<unsigned> B) {
  for (unsigned u : A) {
    if (std::find(B.begin(), B.end(), u) != B.end()) return true;
  }
  return false;
}

static bool runValhallFinalize(MachineFunction &MF) {
  const auto &TII = *static_cast<const ValhallInstrInfo *>(
      MF.getSubtarget().getInstrInfo());
  const auto &TRI = *static_cast<const ValhallRegisterInfo *>(
      MF.getSubtarget().getRegisterInfo());

  bool hasAtestImmedBeforeBlend = false;
  for (const MachineBasicBlock &MBB : MF) {
    for (auto It = MBB.begin(), End = MBB.end(); It != End; ++It) {
      if (StringRef(TII.getOpcodeName(It->getOpcode())).startswith("ATEST")) {
        auto Nxt = std::next(It);
        if (Nxt != End &&
            StringRef(TII.getOpcodeName(Nxt->getOpcode()))
                .startswith("BLEND_FRAG_TERM_")) {
          hasAtestImmedBeforeBlend = true;
        }
      }
    }
  }

  // 2. Assign sequential SlotIndex positions across MF for LiveRange construction.
  DenseMap<const MachineInstr *, uint32_t> InstrPos;
  DenseMap<const MachineBasicBlock *, std::pair<uint32_t, uint32_t>> BBPos;
  uint32_t curPos = 16;
  for (MachineBasicBlock &MBB : MF) {
    uint32_t bbStart = curPos;
    for (MachineInstr &MI : MBB) {
      InstrPos[&MI] = curPos;
      curPos += 16;
    }
    BBPos[&MBB] = {bbStart, curPos};
  }

  // 3. Collect async producers and build their Mali::LiveRanges across the CFG.
  SmallVector<DepSlotCandidate, 64> Candidates;
  DenseMap<const MachineInstr *, uint32_t> AssignedSlot;
  std::array<ValhallLiveRange, 4> SlotRanges;
  DenseMap<const MachineInstr *, SmallVector<const MachineInstr *, 4>> ConsumerDeps;

  uint32_t nextDepId = 0;
  for (MachineBasicBlock &MBB : MF) {
    for (auto It = MBB.begin(), End = MBB.end(); It != End; ++It) {
      MachineInstr &MI = *It;
      StringRef Op = TII.getOpcodeName(MI.getOpcode());
      if (!isAsyncProducerOp(Op)) continue;

      SmallVector<unsigned, 16> DefUnits;
      bool touchesHiddenReg = false;
      for (const MachineOperand &MO : MI.operands()) {
        if (!MO.isReg() || !MO.getReg().isPhysical()) continue;
        if (StringRef(TRI.getPhysRegName(MO.getReg())).contains("hiddenreg")) {
          // ValhallClauseDepAnalysis (0x1e53f9c): any async op referencing
          // $hiddenreg (def or use) holds a hiddenreg resource that collides
          // with subsequent $hiddenreg defs (WAW/WAR, not RAW).
          touchesHiddenReg = true;
          continue;
        }
        if (MO.isDef()) {
          collectRegUnits(MO, TRI, DefUnits);
        }
      }

      uint32_t defPos = InstrPos[&MI];
      ValhallLiveRange LR;

      bool isStore = isStoreAsyncOp(Op);
      bool hasMemDep = isStore && !MI.memoperands_empty();
      bool killedInBB = false;
      for (auto Scan = std::next(It); Scan != End; ++Scan) {
        MachineInstr &UseMI = *Scan;
        StringRef UseOp = TII.getOpcodeName(UseMI.getOpcode());
        bool usesDef = false;
        if (!DefUnits.empty() || touchesHiddenReg) {
          SmallVector<unsigned, 16> UseUnits;
          SmallVector<unsigned, 16> RedefUnits;
          bool redefsHiddenReg = false;
          for (const MachineOperand &MO : UseMI.operands()) {
            if (!MO.isReg() || !MO.getReg().isPhysical()) continue;
            if (StringRef(TRI.getPhysRegName(MO.getReg())).contains("hiddenreg")) {
              if (MO.isDef()) redefsHiddenReg = true;
              continue;
            }
            if (MO.isUse()) collectRegUnits(MO, TRI, UseUnits);
            if (MO.isDef()) collectRegUnits(MO, TRI, RedefUnits);
          }
          if (hasOverlap(DefUnits, UseUnits) || hasOverlap(DefUnits, RedefUnits) ||
              (touchesHiddenReg && redefsHiddenReg)) {
            usesDef = true;
          }
        }
        if (hasMemDep && mayMemAlias(MI, Op, UseMI, UseOp, TRI)) {
          usesDef = true;
        }
        if (UseOp == "BARRIER") usesDef = true;
        if (usesDef) {
          uint32_t usePos = InstrPos[&UseMI];
          LR.Segs.push_back({defPos | 2u, usePos | 2u, true, true});
          ConsumerDeps[&UseMI].push_back(&MI);
          killedInBB = true;
          break;
        }
      }

      if (!killedInBB && (!DefUnits.empty() || hasMemDep)) {
        LR.Segs.push_back({defPos | 2u, BBPos[&MBB].second, true, false});
        bool anyFoundCrossBB = false;
        SmallPtrSet<const MachineBasicBlock *, 16> Visited;
        SmallVector<MachineBasicBlock *, 8> Worklist;
        for (MachineBasicBlock *Succ : MBB.successors()) {
          if (Visited.insert(Succ).second) Worklist.push_back(Succ);
        }
        while (!Worklist.empty()) {
          MachineBasicBlock *CurBB = Worklist.pop_back_val();
          bool foundInCur = false;
          for (MachineInstr &UseMI : *CurBB) {
            StringRef UseOp = TII.getOpcodeName(UseMI.getOpcode());
            bool usesDef = false;
            if (!DefUnits.empty() || touchesHiddenReg) {
              SmallVector<unsigned, 16> UseUnits;
              bool redefsHiddenReg = false;
              for (const MachineOperand &MO : UseMI.operands()) {
                if (!MO.isReg() || !MO.getReg().isPhysical()) continue;
                if (StringRef(TRI.getPhysRegName(MO.getReg())).contains("hiddenreg")) {
                  if (MO.isDef()) redefsHiddenReg = true;
                  continue;
                }
                collectRegUnits(MO, TRI, UseUnits);
              }
              if (hasOverlap(DefUnits, UseUnits) ||
                  (touchesHiddenReg && redefsHiddenReg)) {
                usesDef = true;
              }
            }
            if (hasMemDep && mayMemAlias(MI, Op, UseMI, UseOp, TRI, /*crossBB=*/true)) {
              usesDef = true;
            }
            if (usesDef) {
              uint32_t usePos = InstrPos[&UseMI];
              LR.Segs.push_back({BBPos[CurBB].first, usePos | 2u, false, true});
              ConsumerDeps[&UseMI].push_back(&MI);
              foundInCur = true;
              anyFoundCrossBB = true;
              break;
            }
          }
          if (!foundInCur) {
            LR.Segs.push_back({BBPos[CurBB].first, BBPos[CurBB].second, false, false});
            for (MachineBasicBlock *Succ : CurBB->successors()) {
              if (Visited.insert(Succ).second) Worklist.push_back(Succ);
            }
          }
        }
        (void)anyFoundCrossBB;
        std::sort(LR.Segs.begin(), LR.Segs.end(),
                  [](const LRSegment &A, const LRSegment &B) {
                    return A.Start < B.Start;
                  });
      } else if (!killedInBB) {
        LR.Segs.push_back({defPos | 2u, BBPos[&MBB].second, true, false});
      }

      if (isFixedSlot0Op(Op)) {
        AssignedSlot[&MI] = 0;
        SlotRanges[0].merge(LR);
      } else if (isFixedBarrierOp(Op)) {
        AssignedSlot[&MI] = 3;
        SlotRanges[3].merge(LR);
      } else {
        Candidates.push_back({nextDepId++, &MI, std::move(LR)});
      }
    }
  }

  const char *dbgEnv = std::getenv("PYLLVM_FINALIZE_DEBUG");
  const bool debugFinalize = dbgEnv && dbgEnv[0] != '\0' && dbgEnv[0] != '0';

  // 4. doGreedySlotAllocation (exact mirror of 0x1e6bc10 lines 451-578).
  std::sort(Candidates.begin(), Candidates.end(),
            [](const DepSlotCandidate &A, const DepSlotCandidate &B) {
              uint32_t la = A.LR.totalLength();
              uint32_t lb = B.LR.totalLength();
              if (la != lb) return la < lb;
              uint32_t sa = A.LR.beginIndex();
              uint32_t sb = B.LR.beginIndex();
              if (sa != sb) return sa < sb;
              return A.DepId < B.DepId;
            });

  for (const DepSlotCandidate &Cand : Candidates) {
    if (debugFinalize) {
      errs() << "[VF] cand DepId=" << Cand.DepId
             << " op=" << TII.getOpcodeName(Cand.Producer->getOpcode())
             << " pos=" << (InstrPos[Cand.Producer] >> 4)
             << " len=" << Cand.LR.totalLength() << " segs=";
      for (const auto &S : Cand.LR.Segs) {
        errs() << "[" << (S.Start >> 4) << "|" << (S.Start & 3)
               << "," << (S.End >> 4) << "|" << (S.End & 3)
               << (S.EndIsWait ? "W" : "") << "]";
      }
      errs() << "\n";
    }
    bool mergedFast = false;
    SmallVector<std::pair<MergeCost, uint32_t>, 3> Costs;
    for (uint32_t s = 0; s < 3; ++s) {
      MergeCost MC = SlotRanges[s].getMergeCost(Cand.LR);
      if (MC.DelayAfterWait == 0 && MC.OverlapBeforeWait != 0 &&
          MC.MaxInFlight < kMaxMsgsPerSlot) {
        SlotRanges[s].merge(Cand.LR);
        AssignedSlot[Cand.Producer] = s;
        if (debugFinalize) {
          errs() << "  -> FAST slot=" << s
                 << " ov=" << MC.OverlapBeforeWait
                 << " del=" << MC.DelayAfterWait
                 << " inF=" << MC.MaxInFlight << "\n";
        }
        mergedFast = true;
        break;
      }
      Costs.push_back({MC, s});
    }
    if (!mergedFast) {
      std::sort(Costs.begin(), Costs.end(),
                [](const std::pair<MergeCost, uint32_t> &A,
                   const std::pair<MergeCost, uint32_t> &B) {
                  float ra = static_cast<float>(std::min(A.first.DelayAfterWait, kMsgLatency)) /
                             static_cast<float>(A.first.OverlapBeforeWait + 1);
                  float rb = static_cast<float>(std::min(B.first.DelayAfterWait, kMsgLatency)) /
                             static_cast<float>(B.first.OverlapBeforeWait + 1);
                  if (ra != rb) return ra < rb;
                  if (A.first.MaxInFlight != B.first.MaxInFlight) {
                    return A.first.MaxInFlight < B.first.MaxInFlight;
                  }
                  return A.second < B.second;
                });
      uint32_t bestSlot = Costs[0].second;
      for (const auto &P : Costs) {
        if (P.first.MaxInFlight < kMaxMsgsPerSlot) {
          bestSlot = P.second;
          break;
        }
      }
      SlotRanges[bestSlot].merge(Cand.LR);
      AssignedSlot[Cand.Producer] = bestSlot;
      if (debugFinalize) {
        errs() << "  -> SLOW slot=" << bestSlot << " costs:";
        for (const auto &P : Costs) {
          errs() << " s" << P.second << "(ov=" << P.first.OverlapBeforeWait
                 << ",del=" << P.first.DelayAfterWait
                 << ",inF=" << P.first.MaxInFlight << ")";
        }
        errs() << "\n";
      }
    }
  }

  // 1. Strip C_EOS -> MOD_FLOW_END (0x5b), insert NOP 87041 after ATEST if needed.
  DebugLoc DL;
  unsigned nopOpc = TII.getNopOpcode();
  for (MachineBasicBlock &MBB : MF) {
    for (auto It = MBB.begin(), End = MBB.end(); It != End;) {
      MachineInstr &MI = *It;
      auto NextIt = std::next(It);
      StringRef Op = TII.getOpcodeName(MI.getOpcode());
      if (Op == "C_EOS") {
        if (It == MBB.begin()) {
          if (nopOpc) {
            uint32_t m = MOD_FLOW_END;
            BuildMI(MBB, It, DL, TII.get(nopOpc)).addImm(packMods64(m));
          }
        } else {
          setFlowMod(*std::prev(It), MOD_FLOW_END);
        }
        MI.eraseFromParent();
      } else if (Op == "ATEST" && NextIt != End &&
                 !StringRef(TII.getOpcodeName(NextIt->getOpcode()))
                      .startswith("BLEND_FRAG_TERM_")) {
        if (nopOpc) {
          uint32_t m = MOD_FLOW_SKIP;
          BuildMI(MBB, NextIt, DL, TII.get(nopOpc)).addImm(packMods64(m));
        }
      }
      It = NextIt;
    }
    if (hasAtestImmedBeforeBlend && !MBB.empty()) {
      MachineInstr &First = MBB.front();
      if (StringRef(TII.getOpcodeName(First.getOpcode())) == "MOV_i32" &&
          First.getNumOperands() >= 2 && First.getOperand(1).isReg() &&
          StringRef(TRI.getPhysRegName(First.getOperand(1).getReg())).contains("threadlocalpointerw0")) {
        setFlowMod(First, MOD_FLOW_SKIP);
      }
    }
  }

  // 5a. MOD_FLOW_RECONVERGE (0x10d) on merge-block predecessors & branch blocks.
  // Run before wait placement (mirroring libGLES_mali.so 0x1e6b320 lines 1551-1606)
  // so BB-entry waits know when Pred->back() already occupies the 4-bit flow field.
  auto markReconvergeEnd = [&](MachineBasicBlock &TargetBB) {
    if (TargetBB.empty()) return;
    MachineInstr &Last = TargetBB.back();
    if (isBlendOp(TII.getOpcodeName(Last.getOpcode()))) return;
    setFlowMod(Last, MOD_FLOW_RECONVERGE);
    if (TargetBB.size() >= 2) {
      auto PrevIt = std::prev(TargetBB.end(), 2);
      if (PrevIt->isTerminator()) {
        setFlowMod(*PrevIt, MOD_FLOW_RECONVERGE);
      }
    }
  };

  for (MachineBasicBlock &MBB : MF) {
    if (MBB.pred_size() > 1) {
      bool anyBlend = false;
      for (const MachineBasicBlock *Pred : MBB.predecessors()) {
        if (!Pred->empty() &&
            isBlendOp(TII.getOpcodeName(Pred->back().getOpcode()))) {
          anyBlend = true;
          break;
        }
      }
      if (!anyBlend) {
        for (MachineBasicBlock *Pred : MBB.predecessors()) {
          markReconvergeEnd(*Pred);
        }
      }
    }
    if (MBB.succ_size() > 1) {
      markReconvergeEnd(MBB);
    }
  }

  // 5b. Emit slot modifiers and record per-producer wait sites.
  bool hasAnyDiscard = false;
  for (const MachineBasicBlock &MBB : MF) {
    for (const MachineInstr &MI : MBB) {
      if (StringRef(TII.getOpcodeName(MI.getOpcode())).startswith("DISCARD_")) {
        hasAnyDiscard = true;
        break;
      }
    }
    if (hasAnyDiscard) break;
  }

  DenseMap<const MachineInstr *, SmallVector<const MachineInstr *, 4>> WaitProds;
  DenseMap<const MachineBasicBlock *, SmallVector<const MachineInstr *, 4>> EntryWaitProds;
  SmallPtrSet<const MachineInstr *, 16> ForceWaitAll;
  SmallPtrSet<const MachineInstr *, 16> ForceWaitDiscard;
  SmallPtrSet<const MachineBasicBlock *, 8> EntryWaitDiscard;
  for (MachineBasicBlock &MBB : MF) {
    for (auto It = MBB.begin(), End = MBB.end(); It != End; ++It) {
      MachineInstr &MI = *It;
      StringRef Op = TII.getOpcodeName(MI.getOpcode());
      auto SIt = AssignedSlot.find(&MI);
      if (SIt != AssignedSlot.end()) {
        uint32_t slot = SIt->second;
        uint32_t slotMod = (slot == 0) ? MOD_SLOT0
                         : (slot == 1) ? MOD_SLOT1
                         : (slot == 2) ? MOD_SLOT2
                                       : MOD_SLOT_BARRIER;
        appendMod(MI, slotMod);
        if (Op == "BARRIER") {
          setWaitMod(MI, MOD_WAIT_ALL);
        } else if (Op.startswith("ATEST")) {
          auto Nxt = std::next(It);
          if (Nxt != End &&
              StringRef(TII.getOpcodeName(Nxt->getOpcode()))
                  .startswith("BLEND_FRAG_TERM_")) {
            setWaitMod(MI, MOD_WAIT_ALL);
          } else {
            setWaitMod(MI, MOD_WAIT0);
          }
          if (hasAnyDiscard) {
            if (It != MBB.begin()) {
              ForceWaitDiscard.insert(&*std::prev(It));
            } else {
              EntryWaitDiscard.insert(&MBB);
            }
          }
        }
      } else if (Op == "CALL_NOSTACK_NORET_BLEND" || Op == "CALL_NOSTACK") {
        setWaitMod(MI, MOD_WAIT0);
      }
      if (Op.startswith("BLEND_FRAG_TERM_") && It != MBB.begin()) {
        auto PrevIt = std::prev(It);
        if (!StringRef(TII.getOpcodeName(PrevIt->getOpcode())).startswith("ATEST")) {
          ForceWaitAll.insert(&*PrevIt);
        }
      }

      auto DIt = ConsumerDeps.find(&MI);
      if (DIt != ConsumerDeps.end()) {
        for (const MachineInstr *Prod : DIt->second) {
          auto PS = AssignedSlot.find(Prod);
          if (PS == AssignedSlot.end() || PS->second >= 3) continue;
          if (It != MBB.begin()) {
            WaitProds[&*std::prev(It)].push_back(Prod);
          } else {
            // Check whether all predecessors can hoist the wait onto Pred->back().
            bool canHoist = !MBB.pred_empty();
            for (const MachineBasicBlock *Pred : MBB.predecessors()) {
              if (Pred->empty() || Pred->succ_size() > 1) {
                canHoist = false;
                break;
              }
              const MachineInstr &Back = Pred->back();
              StringRef BackOp = TII.getOpcodeName(Back.getOpcode());
              if (hasAnyFlowMod(Back) || BackOp.startswith("ATEST") || BackOp == "BARRIER" ||
                  isBlendOp(BackOp) || Back.isTerminator()) {
                canHoist = false;
                break;
              }
            }
            if (canHoist) {
              for (MachineBasicBlock *Pred : MBB.predecessors()) {
                WaitProds[&Pred->back()].push_back(Prod);
              }
            } else {
              EntryWaitProds[&MBB].push_back(Prod);
            }
          }
        }
      }
    }
  }

  // 6. removeDeadWaits: exact per-producer forward dataflow tracking in-flight ops.
  auto drainMask = [&](SmallPtrSetImpl<const MachineInstr *> &InFlight, uint32_t mask) {
    if (mask == 0) return;
    if (mask == 0xFFFFFFFFu) {
      InFlight.clear();
      return;
    }
    SmallVector<const MachineInstr *, 8> toErase;
    for (const MachineInstr *P : InFlight) {
      auto PS = AssignedSlot.find(P);
      if (PS != AssignedSlot.end() && PS->second < 3 && (mask & (1u << PS->second))) {
        toErase.push_back(P);
      }
    }
    for (const MachineInstr *P : toErase) InFlight.erase(P);
  };

  DenseMap<const MachineBasicBlock *, SmallPtrSet<const MachineInstr *, 16>> LiveInProds;
  DenseMap<const MachineBasicBlock *, SmallPtrSet<const MachineInstr *, 16>> LiveOutProds;
  bool dfChanged = true;
  while (dfChanged) {
    dfChanged = false;
    for (MachineBasicBlock &MBB : MF) {
      SmallPtrSet<const MachineInstr *, 16> inFlight;
      for (const MachineBasicBlock *Pred : MBB.predecessors()) {
        for (const MachineInstr *P : LiveOutProds[Pred]) inFlight.insert(P);
      }
      LiveInProds[&MBB] = inFlight;
      auto EWIt = EntryWaitProds.find(&MBB);
      if (EWIt != EntryWaitProds.end()) {
        uint32_t eff = 0;
        for (const MachineInstr *Prod : EWIt->second) {
          if (inFlight.count(Prod)) {
            eff |= (1u << AssignedSlot[Prod]);
          }
        }
        drainMask(inFlight, eff);
      }
      for (const MachineInstr &MI : MBB) {
        StringRef Op = TII.getOpcodeName(MI.getOpcode());
        if (Op == "BARRIER") {
          inFlight.clear();
        } else if (Op.startswith("ATEST")) {
          auto Nxt = std::next(MI.getIterator());
          if (Nxt != MBB.end() &&
              StringRef(TII.getOpcodeName(Nxt->getOpcode())).startswith("BLEND_FRAG_TERM_")) {
            inFlight.clear();
          } else {
            drainMask(inFlight, 1u);
          }
        }
        auto SIt = AssignedSlot.find(&MI);
        if (SIt != AssignedSlot.end() && SIt->second < 3) {
          inFlight.insert(&MI);
        }
        if (ForceWaitAll.count(&MI)) {
          inFlight.clear();
        } else {
          auto WIt = WaitProds.find(&MI);
          if (WIt != WaitProds.end()) {
            uint32_t eff = 0;
            for (const MachineInstr *Prod : WIt->second) {
              if (inFlight.count(Prod)) {
                eff |= (1u << AssignedSlot[Prod]);
              }
            }
            drainMask(inFlight, eff);
          }
        }
      }
      auto &PrevOut = LiveOutProds[&MBB];
      bool changed = (inFlight.size() != PrevOut.size());
      if (!changed) {
        for (const MachineInstr *P : inFlight) {
          if (!PrevOut.count(P)) { changed = true; break; }
        }
      }
      if (changed) {
        PrevOut = std::move(inFlight);
        dfChanged = true;
      }
    }
  }

  for (MachineBasicBlock &MBB : MF) {
    SmallPtrSet<const MachineInstr *, 16> inFlight = LiveInProds[&MBB];
    bool hasNonBlendInFlight = false;
    for (const MachineInstr *P : inFlight) {
      if (!StringRef(TII.getOpcodeName(P->getOpcode())).startswith("BLEND_FRAG_TERM_")) {
        hasNonBlendInFlight = true;
        break;
      }
    }
    if (!MBB.empty() &&
        StringRef(TII.getOpcodeName(MBB.front().getOpcode())).startswith("BLEND_FRAG_TERM_") &&
        hasNonBlendInFlight && nopOpc) {
      BuildMI(MBB, MBB.begin(), DL, TII.get(nopOpc))
          .addImm(packMods64(MOD_WAIT_ALL));
      inFlight.clear();
    } else if (EntryWaitDiscard.count(&MBB) && nopOpc) {
      BuildMI(MBB, MBB.begin(), DL, TII.get(nopOpc))
          .addImm(packMods64(MOD_WAIT_DISCARD));
      inFlight.clear();
    }
    auto EWIt = EntryWaitProds.find(&MBB);
    if (EWIt != EntryWaitProds.end()) {
      uint32_t eff = 0;
      for (const MachineInstr *Prod : EWIt->second) {
        if (inFlight.count(Prod)) {
          eff |= (1u << AssignedSlot[Prod]);
        }
      }
      if (eff != 0 && nopOpc) {
        BuildMI(MBB, MBB.begin(), DL, TII.get(nopOpc))
            .addImm(packMods64(waitMaskToMod(eff)));
        drainMask(inFlight, eff);
      }
    }
    for (MachineInstr &MI : MBB) {
      StringRef Op = TII.getOpcodeName(MI.getOpcode());
      if (Op == "BARRIER") {
        inFlight.clear();
      } else if (Op.startswith("ATEST")) {
        auto Nxt = std::next(MI.getIterator());
        if (Nxt != MBB.end() &&
            StringRef(TII.getOpcodeName(Nxt->getOpcode())).startswith("BLEND_FRAG_TERM_")) {
          inFlight.clear();
        } else {
          drainMask(inFlight, 1u);
        }
      }
      auto SIt = AssignedSlot.find(&MI);
      if (SIt != AssignedSlot.end() && SIt->second < 3) {
        inFlight.insert(&MI);
      }
      if (ForceWaitAll.count(&MI)) {
        setWaitMod(MI, MOD_WAIT_ALL);
        inFlight.clear();
      } else if (ForceWaitDiscard.count(&MI)) {
        setWaitMod(MI, MOD_WAIT_DISCARD);
        inFlight.clear();
      } else if (!Op.startswith("ATEST") && Op != "BARRIER") {
        auto WIt = WaitProds.find(&MI);
        if (WIt != WaitProds.end()) {
          uint32_t eff = 0;
          for (const MachineInstr *Prod : WIt->second) {
            if (inFlight.count(Prod)) {
              eff |= (1u << AssignedSlot[Prod]);
            }
          }
          if (eff != 0) {
            setWaitMod(MI, waitMaskToMod(eff));
            drainMask(inFlight, eff);
          }
        }
      }
    }
  }

  // 7. Fragment shader helper-invocation termination (MOD_FLOW_SKIP = 85) and
  //    IsChangeableToComputedForceDelta (MOD_TEX_LOD_COMPUTED 71 -> 74).
  bool isFragmentShader = false;
  for (const MachineBasicBlock &MBB : MF) {
    for (const MachineInstr &MI : MBB) {
      StringRef Op = TII.getOpcodeName(MI.getOpcode());
      if (Op.startswith("LD_VAR_") || Op.startswith("BLEND_FRAG_TERM_") ||
          Op.startswith("ATEST") || Op.startswith("DISCARD_") ||
          Op == "CALL_NOSTACK_NORET_BLEND") {
        isFragmentShader = true;
        break;
      }
    }
    if (isFragmentShader) break;
  }
  if (isFragmentShader && !MF.empty() && !MF.front().empty()) {
    bool hasNonEntryCrossLane = false;
    SmallVector<MachineInstr *, 8> EntryCrossLane;

    for (MachineBasicBlock &MBB : MF) {
      bool isEntry = (&MBB == &MF.front());
      for (MachineInstr &MI : MBB) {
        StringRef Op = TII.getOpcodeName(MI.getOpcode());
        if (Op.startswith("DFDX") || Op.startswith("DFDY") ||
            Op.startswith("TEX_GRADIENT_")) {
          if (!isEntry) hasNonEntryCrossLane = true;
          else EntryCrossLane.push_back(&MI);
        } else if (Op.startswith("TEX_")) {
          if (hasMod(MI, MOD_TEX_LOD_COMPUTED)) {
            if (!isEntry) hasNonEntryCrossLane = true;
            else EntryCrossLane.push_back(&MI);
          }
        }
      }
    }

    MachineBasicBlock &EntryBB = MF.front();
    MachineInstr *LastCrossLane = EntryCrossLane.empty() ? nullptr : EntryCrossLane.back();

    auto isChangeableTex = [&](const MachineInstr &MI) -> bool {
      StringRef Op = TII.getOpcodeName(MI.getOpcode());
      return Op.startswith("TEX_") && hasMod(MI, MOD_TEX_LOD_COMPUTED) &&
             hasMod(MI, MOD_TEX_SKIP);
    };

    if (!hasNonEntryCrossLane) {
      if (!LastCrossLane) {
        if (!hasAnyFlowMod(EntryBB.front())) {
          setFlowMod(EntryBB.front(), MOD_FLOW_SKIP);
        }
      } else if (isChangeableTex(*LastCrossLane)) {
        // Assign ordinal positions in EntryBB so we can bound the backward walk:
        // a trailing changeable TEX can only be converted to FORCE_DELTA (74) if
        // it occurs strictly AFTER the last coordinate def of all later converted
        // TEX ops (once MOD_FLOW_SKIP terminates helper lanes, no new coordinates
        // for FORCE_DELTA can be computed).
        DenseMap<const MachineInstr *, uint32_t> EntryOrd;
        uint32_t ord = 0;
        for (const MachineInstr &MI : EntryBB) EntryOrd[&MI] = ord++;

        auto findLastCoordDef = [&](const MachineInstr *TexMI) -> MachineInstr * {
          // Per ValhallFinalize (0x1e6ffa0-0x1e70120): only the first numCoordWords
          // 32-bit coordinate words (1D=1, 2D/Cube 0x4f/0x148=2, 3D 0x149=3) participate
          // in derivative computation; trailing array-layer words do not block FORCE_DELTA.
          unsigned numCoordWords = 1;
          if (hasMod(*TexMI, 0x149)) numCoordWords = 3;
          else if (hasMod(*TexMI, 0x148) || hasMod(*TexMI, 0x4f)) numCoordWords = 2;
          SmallVector<unsigned, 16> Units;
          for (const MachineOperand &MO : TexMI->operands()) {
            if (MO.isReg() && MO.isUse() && MO.getReg().isPhysical()) {
              collectRegUnits(MO, TRI, Units);
              // Each 32-bit $r word has 2 reg units ($h_lo, $h_hi).
              unsigned maxUnits = numCoordWords * 2;
              if (Units.size() > maxUnits) Units.resize(maxUnits);
              break;
            }
          }
          MachineInstr *Def = nullptr;
          for (MachineInstr &MI : EntryBB) {
            if (&MI == TexMI) break;
            SmallVector<unsigned, 8> Defs;
            for (const MachineOperand &MO : MI.operands()) {
              if (MO.isReg() && MO.isDef() && MO.getReg().isPhysical()) {
                collectRegUnits(MO, TRI, Defs);
              }
            }
            if (hasOverlap(Defs, Units)) Def = &MI;
          }
          return Def;
        };

        size_t firstConvIdx = EntryCrossLane.size() - 1;
        MachineInstr *CutDef = findLastCoordDef(EntryCrossLane[firstConvIdx]);
        while (firstConvIdx > 0 && isChangeableTex(*EntryCrossLane[firstConvIdx - 1])) {
          MachineInstr *Cand = EntryCrossLane[firstConvIdx - 1];
          if (CutDef && EntryOrd[Cand] <= EntryOrd[CutDef]) break;
          MachineInstr *CandDef = findLastCoordDef(Cand);
          if (CandDef && (!CutDef || EntryOrd[CandDef] > EntryOrd[CutDef])) {
            CutDef = CandDef;
          }
          --firstConvIdx;
        }
        MachineInstr *EarliestConv = EntryCrossLane[firstConvIdx];
        MachineInstr *PrevCrossLane =
            (firstConvIdx > 0) ? EntryCrossLane[firstConvIdx - 1] : nullptr;
        if (PrevCrossLane && CutDef && EntryOrd[CutDef] <= EntryOrd[PrevCrossLane]) {
          CutDef = nullptr;
        }

        for (size_t ci = firstConvIdx; ci < EntryCrossLane.size(); ++ci) {
          replaceMod(*EntryCrossLane[ci], MOD_TEX_LOD_COMPUTED,
                     MOD_TEX_LOD_COMPUTED_FORCE_DELTA);
        }
        if (CutDef && !hasAnyFlowMod(*CutDef)) {
          setFlowMod(*CutDef, MOD_FLOW_SKIP);
        } else if (!hasAnyFlowMod(*EarliestConv)) {
          setFlowMod(*EarliestConv, MOD_FLOW_SKIP);
        }
        LastCrossLane = EarliestConv;
      } else {
        if (!hasAnyFlowMod(*LastCrossLane)) {
          setFlowMod(*LastCrossLane, MOD_FLOW_SKIP);
        } else {
          auto It = std::next(LastCrossLane->getIterator());
          while (It != EntryBB.end() && hasAnyFlowMod(*It)) {
            ++It;
          }
          if (It != EntryBB.end()) {
            setFlowMod(*It, MOD_FLOW_SKIP);
          }
        }
      }

      // Per ValhallFinalize (0x1e6bc10 lines 3901-3908): after the last cross-lane
      // op, ATEST (base op 8) and DISCARD (base op 0x28) call setFlow(MI, MOD_FLOW_SKIP).
      // Since ATEST already carries a wait mod (WAIT0 / WAIT_ALL), setFlow places
      // MOD_FLOW_SKIP on std::next(MI); DISCARD gets MOD_FLOW_SKIP directly if it
      // does not already carry a flow/wait mod (e.g. WAIT_DISCARD before ATEST).
      for (MachineBasicBlock &MBB : MF) {
        bool pastCrossLane = (&MBB != &EntryBB) || (LastCrossLane == nullptr);
        for (auto It = MBB.begin(), End = MBB.end(); It != End; ++It) {
          if (!pastCrossLane) {
            if (&*It == LastCrossLane) pastCrossLane = true;
            continue;
          }
          StringRef Op = TII.getOpcodeName(It->getOpcode());
          if (Op.startswith("ATEST")) {
            auto NextIt = std::next(It);
            if (NextIt != End && !hasAnyFlowMod(*NextIt)) {
              setFlowMod(*NextIt, MOD_FLOW_SKIP);
            }
          } else if (Op.startswith("DISCARD_")) {
            if (!hasAnyFlowMod(*It)) {
              setFlowMod(*It, MOD_FLOW_SKIP);
            }
          }
        }
      }
    }
  }

  // Per ValhallFinalize (0x1e7324c): any DISCARD_ instruction without a flow or
  // wait modifier receives MOD_WAIT0 (0x162).
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB) {
      StringRef Op = TII.getOpcodeName(MI.getOpcode());
      if (Op.startswith("DISCARD_") && !hasAnyFlowMod(MI)) {
        setWaitMod(MI, MOD_WAIT0);
      }
    }
  }

  // 8. Compute final `killed` flags backward from LivePhysRegs::addLiveOuts.
  LivePhysRegs LiveRegs(TRI);
  for (MachineBasicBlock &MBB : MF) {
    LiveRegs.init(TRI);
    LiveRegs.addLiveOuts(MBB);
    for (auto It = MBB.rbegin(), End = MBB.rend(); It != End; ++It) {
      MachineInstr &MI = *It;
      LiveRegs.removeDefs(MI);
      StringRef Op = TII.getOpcodeName(MI.getOpcode());
      bool skipKill = Op.startswith("JUMP");
      bool markImplicit = (Op == "CALL_NOSTACK_NORET_BLEND" || Op == "CALL_NOSTACK");
      if (!skipKill) {
        for (MachineOperand &MO : MI.operands()) {
          if (!MO.isReg() || !MO.isUse() || MO.isUndef() || MO.isTied()) {
            continue;
          }
          if (MO.isImplicit() && !markImplicit) {
            continue;
          }
          Register Reg = MO.getReg();
          if (!Reg.isPhysical() || TRI.isConstantPhysReg(Reg) ||
              MF.getRegInfo().isReserved(Reg)) {
            continue;
          }
          bool liveAfter = !LiveRegs.available(MF.getRegInfo(), Reg);
          MO.setIsKill(!liveAfter);
        }
      }
      LiveRegs.addUses(MI);
    }
  }

  return true;
}

class ValhallFinalizePass final : public MachineFunctionPass {
public:
  static char ID;
  ValhallFinalizePass() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return "PyLLVM ValhallFinalize"; }

  bool runOnMachineFunction(MachineFunction &MF) override {
    return runValhallFinalize(MF);
  }
};

char ValhallFinalizePass::ID = 0;

}  // namespace

MachineFunctionPass *createValhallFinalizePass() {
  return new ValhallFinalizePass();
}

}  // namespace pyllvm
