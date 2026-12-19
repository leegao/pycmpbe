#include "valhall_target.h"

#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineScheduler.h"
#include "llvm/CodeGen/TargetOpcodes.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCInstrItineraries.h"
#include "llvm/MC/MCSchedule.h"
#include "llvm/MC/TargetRegistry.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <mutex>
#include <string>

using namespace llvm;

namespace pyllvm {

namespace {

// ============================================================================
// Immutable process-global Valhall MCRegisterInfo & TargetRegisterClass tables
// ============================================================================

struct ValhallRegTables {
  std::vector<MCRegisterDesc> reg_descs;
  std::vector<MCPhysReg> diff_lists;
  std::vector<LaneBitmask> reg_unit_lane_masks;
  std::vector<std::array<MCPhysReg, 2>> reg_unit_roots;
  std::string reg_names_blob;
  std::string class_names_blob;
  std::vector<uint16_t> sub_reg_indices;
  std::vector<MCRegisterInfo::SubRegCoveredBits> sub_idx_ranges;
  std::vector<uint16_t> reg_encoding_table;

  // TargetRegisterInfoDesc backing arrays
  std::vector<uint8_t> cost_per_use;
  std::vector<uint8_t> in_allocatable_class_u8;  // converted to bool*
  std::unique_ptr<bool[]> in_allocatable_class;
  TargetRegisterInfoDesc tri_desc{};

  // Per-class backing storage
  std::array<std::vector<MCPhysReg>, RC_COUNT> rc_regs;
  std::array<std::vector<uint8_t>, RC_COUNT> rc_bitsets;
  // Per-class SubClassMask table: entry 0 = subclass mask of RC itself;
  // entry k+1 = bitmask of super-classes projecting into RC via rc_super_indices[rc][k].
  std::array<std::vector<uint32_t>, RC_COUNT> rc_subclass_masks;
  std::array<std::vector<uint16_t>, RC_COUNT> rc_super_indices;
  std::array<std::vector<const TargetRegisterClass *>, RC_COUNT> rc_super_classes;

  std::vector<MCRegisterClass> mc_classes;
  std::vector<TargetRegisterClass> target_classes;
  std::array<const TargetRegisterClass *, RC_COUNT> rc_ptrs{};
  std::array<TargetRegisterInfo::RegClassInfo, RC_COUNT> rc_infos{};
  std::array<RegClassWeight, RC_COUNT> rc_weights{};

  // Subregister index tables (index 0 unused in TargetRegisterInfo arrays)
  std::array<const char *, SubReg_COUNT - 1> sri_names{};
  std::array<LaneBitmask, SubReg_COUNT> sri_lane_masks{};
  std::array<unsigned, SubReg_COUNT> sri_shifts{};
  std::array<unsigned, SubReg_COUNT> sri_widths{};

  // Lookup maps
  std::unordered_map<std::string, unsigned> name_to_physreg;
  std::unordered_map<std::string, const TargetRegisterClass *> name_to_rc;
  std::unordered_map<std::string, unsigned> name_to_subreg;

  unsigned first_reserved_reg = 0;
  unsigned first_reserved_unit = kNumGP16Units;
  unsigned total_regs = 0;
  unsigned total_units = 0;
  unsigned hidden_frame_reg = 0;

  static const int kPSetGP16[2];
  static const int kPSetEmpty[1];

  uint32_t appendString(std::string &blob, const std::string &s) {
    uint32_t off = static_cast<uint32_t>(blob.size());
    blob.append(s);
    blob.push_back('\0');
    return off;
  }

  uint32_t appendDiffList(const std::vector<unsigned> &units) {
    // Use Scale = 0 in RegUnits field: first entry is absolute unit id,
    // subsequent entries are positive deltas, terminated by 0.
    uint32_t off = static_cast<uint32_t>(diff_lists.size());
    if (units.empty()) {
      diff_lists.push_back(0);
      return off << 4;
    }
    diff_lists.push_back(static_cast<MCPhysReg>(units[0]));
    for (size_t i = 1; i < units.size(); ++i) {
      diff_lists.push_back(static_cast<MCPhysReg>(units[i] - units[i - 1]));
    }
    diff_lists.push_back(0);
    return off << 4;
  }

  uint16_t appendUnitLaneMasks(unsigned n_units) {
    uint16_t off = static_cast<uint16_t>(reg_unit_lane_masks.size());
    for (unsigned i = 0; i < n_units; ++i) {
      reg_unit_lane_masks.push_back(LaneBitmask::getLane(i));
    }
    reg_unit_lane_masks.push_back(LaneBitmask::getNone());
    return off;
  }

  unsigned addPhysReg(const std::string &name,
                      const std::vector<unsigned> &units,
                      bool allocatable) {
    unsigned id = static_cast<unsigned>(reg_descs.size());
    MCRegisterDesc d{};
    d.Name = appendString(reg_names_blob, name);
    d.SubRegs = 0;
    d.SuperRegs = 0;
    d.SubRegIndices = 0;
    d.RegUnits = appendDiffList(units);
    d.RegUnitLaneMasks = appendUnitLaneMasks(static_cast<unsigned>(units.size()));
    reg_descs.push_back(d);
    reg_encoding_table.push_back(static_cast<uint16_t>(id));
    cost_per_use.push_back(0);
    in_allocatable_class_u8.push_back(allocatable ? 1 : 0);
    name_to_physreg[name] = id;
    name_to_physreg["$" + name] = id;
    return id;
  }

  ValhallRegTables() {
    // 0-offset sentinel in diff_lists (empty list)
    diff_lists.push_back(0);
    reg_unit_lane_masks.push_back(LaneBitmask::getNone());
    sub_reg_indices.push_back(0);

    // Reg 0: NoRegister
    {
      MCRegisterDesc none{};
      none.Name = appendString(reg_names_blob, "NoRegister");
      reg_descs.push_back(none);
      reg_encoding_table.push_back(0);
      cost_per_use.push_back(0);
      in_allocatable_class_u8.push_back(0);
    }

    // 1) $h0 .. $h127 (128 16-bit halfregs, RegUnits 0..127)
    for (unsigned i = 0; i < kNumGP16Units; ++i) {
      unsigned r = addPhysReg("h" + std::to_string(i), {i}, true);
      reg_unit_roots.push_back({static_cast<MCPhysReg>(r), 0});
      rc_regs[RC_gp16regs].push_back(static_cast<MCPhysReg>(r));
      if ((i & 1u) == 0)
        rc_regs[RC_gp16loregs].push_back(static_cast<MCPhysReg>(r));
      else
        rc_regs[RC_gp16hiregs].push_back(static_cast<MCPhysReg>(r));
    }

    // 2) $r0 .. $r63 (64 32-bit GP regs, RegUnits {2i, 2i+1})
    for (unsigned i = 0; i < kNumGP32Regs; ++i) {
      unsigned r = addPhysReg("r" + std::to_string(i), {2 * i, 2 * i + 1}, true);
      rc_regs[RC_gpregs].push_back(static_cast<MCPhysReg>(r));
    }

    // 3) gp48regs (3 halfregs)
    for (unsigned i = 0; i + 3 <= kNumGP16Units && i < 96; ++i) {
      unsigned r = addPhysReg("w3_" + std::to_string(i), {i, i + 1, i + 2}, true);
      rc_regs[RC_gp48regs].push_back(static_cast<MCPhysReg>(r));
    }

    // 4) $d0 .. $d62 (64-bit GP pairs, 4 halfregs each)
    for (unsigned i = 0; i + 2 <= kNumGP32Regs; ++i) {
      unsigned r = addPhysReg(
          "d" + std::to_string(i),
          {2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3}, true);
      rc_regs[RC_gp64regs].push_back(static_cast<MCPhysReg>(r));
    }

    // 5) $t0 .. $t61 (96-bit GP triples, 6 halfregs each)
    for (unsigned i = 0; i + 3 <= kNumGP32Regs; ++i) {
      std::vector<unsigned> u;
      for (unsigned k = 0; k < 6; ++k) u.push_back(2 * i + k);
      unsigned r = addPhysReg("t" + std::to_string(i), u, true);
      rc_regs[RC_gp96regs].push_back(static_cast<MCPhysReg>(r));
    }

    // 6) $q0 .. $q60 (128-bit GP quads, 8 halfregs each)
    for (unsigned i = 0; i + 4 <= kNumGP32Regs; ++i) {
      std::vector<unsigned> u;
      for (unsigned k = 0; k < 8; ++k) u.push_back(2 * i + k);
      unsigned r = addPhysReg("q" + std::to_string(i), u, true);
      rc_regs[RC_gp128regs].push_back(static_cast<MCPhysReg>(r));
    }

    // 7) 160/192/224/256-bit GP tuples (5..8 32-bit regs)
    auto addWideTuple = [&](ValhallRCId rc, const char *pfx, unsigned n32) {
      for (unsigned i = 0; i + n32 <= kNumGP32Regs; ++i) {
        std::vector<unsigned> u;
        for (unsigned k = 0; k < 2 * n32; ++k) u.push_back(2 * i + k);
        unsigned r = addPhysReg(std::string(pfx) + std::to_string(i), u, true);
        rc_regs[rc].push_back(static_cast<MCPhysReg>(r));
      }
    };
    addWideTuple(RC_gp160regs, "p", 5);
    addWideTuple(RC_gp192regs, "s", 6);
    addWideTuple(RC_gp224regs, "sep", 7);
    addWideTuple(RC_gp256regs, "o", 8);

    // 8) Reserved uniform & special physical registers (weight 0, empty PSet)
    first_reserved_reg = static_cast<unsigned>(reg_descs.size());
    first_reserved_unit = static_cast<unsigned>(reg_unit_roots.size());

    auto addReserved = [&](const std::string &name) -> unsigned {
      unsigned unit = static_cast<unsigned>(reg_unit_roots.size());
      unsigned r = addPhysReg(name, {unit}, false);
      reg_unit_roots.push_back({static_cast<MCPhysReg>(r), 0});
      return r;
    };

    for (unsigned i = 0; i < 128; ++i) addReserved("ur" + std::to_string(i));
    for (unsigned i = 0; i < 256; ++i) addReserved("uh" + std::to_string(i));
    for (unsigned i = 0; i < 64; ++i)  addReserved("ud" + std::to_string(i));
    for (unsigned i = 0; i < 32; ++i)  addReserved("uq" + std::to_string(i));

    addReserved("threadlocalpointer");
    addReserved("workgrouplocalpointer");
    addReserved("wls_base");
    addReserved("fau_zero");
    for (unsigned i = 0; i < 16; ++i) {
      addReserved("blenddescriptor" + std::to_string(i));
      addReserved("blenddescriptor" + std::to_string(i) + "w1");
    }
    // Mutable reserved physregs (NOT constant: must preserve RAW/WAR/WAW DAG edges,
    // e.g. VARYING_MODE_UPDATE -> LD_VAR_* via $hiddenreg!)
    hidden_frame_reg = addReserved("hiddenreg");
    addReserved("sample");
    addReserved("atestdatumw0");

    total_regs = static_cast<unsigned>(reg_descs.size());
    total_units = static_cast<unsigned>(reg_unit_roots.size());

    in_allocatable_class = std::make_unique<bool[]>(total_regs);
    for (unsigned i = 0; i < total_regs; ++i) {
      in_allocatable_class[i] = (in_allocatable_class_u8[i] != 0);
    }
    tri_desc.CostPerUse = cost_per_use.data();
    tri_desc.NumCosts = 1;
    tri_desc.InAllocatableClass = in_allocatable_class.get();

    // Build SubReg tables (1-based)
    static const char *kHalfNames[16] = {
      "halfreg_0", "halfreg_1", "halfreg_2", "halfreg_3",
      "halfreg_4", "halfreg_5", "halfreg_6", "halfreg_7",
      "halfreg_8", "halfreg_9", "halfreg_10", "halfreg_11",
      "halfreg_12", "halfreg_13", "halfreg_14", "halfreg_15"
    };
    static const char *kSub1Names[8] = {
      "subreg_0", "subreg_1", "subreg_2", "subreg_3",
      "subreg_4", "subreg_5", "subreg_6", "subreg_7"
    };
    static const char *kSub2Names[7] = {
      "subreg_01", "subreg_12", "subreg_23", "subreg_34",
      "subreg_45", "subreg_56", "subreg_67"
    };
    static const char *kSub3Names[5] = {
      "subreg_012", "subreg_123", "subreg_234", "subreg_345", "subreg_456"
    };
    static const char *kSub4Names[5] = {
      "subreg_0123", "subreg_1234", "subreg_2345", "subreg_3456", "subreg_4567"
    };

    sub_idx_ranges.resize(SubReg_COUNT, {0, 0});
    sri_lane_masks[0] = LaneBitmask::getAll();
    auto regSub = [&](unsigned idx, const char *name, unsigned shift_h,
                      unsigned width_h) {
      sri_names[idx - 1] = name;
      uint64_t m = ((1ULL << width_h) - 1ULL) << shift_h;
      sri_lane_masks[idx] = LaneBitmask(m);
      sri_shifts[idx] = shift_h;
      sri_widths[idx] = width_h;
      sub_idx_ranges[idx] = {static_cast<uint16_t>(shift_h * 16),
                             static_cast<uint16_t>(width_h * 16)};
      name_to_subreg[name] = idx;
    };
    for (unsigned i = 0; i < 16; ++i) regSub(SubReg_halfreg_0 + i, kHalfNames[i], i, 1);
    for (unsigned i = 0; i < 8; ++i)  regSub(SubReg_subreg_0 + i, kSub1Names[i], 2 * i, 2);
    for (unsigned i = 0; i < 7; ++i)  regSub(SubReg_subreg_01 + i, kSub2Names[i], 2 * i, 4);
    for (unsigned i = 0; i < 5; ++i)  regSub(SubReg_subreg_012 + i, kSub3Names[i], 2 * i, 6);
    for (unsigned i = 0; i < 5; ++i)  regSub(SubReg_subreg_0123 + i, kSub4Names[i], 2 * i, 8);

    // Also accept underscore variants as aliases (e.g., subreg_0_1 -> subreg_01)
    name_to_subreg["subreg_h0"] = SubReg_halfreg_0;
    name_to_subreg["subreg_h1"] = SubReg_halfreg_0 + 1;
    name_to_subreg["subreg_0_1"] = SubReg_subreg_01;
    name_to_subreg["subreg_1_2"] = SubReg_subreg_01 + 1;
    name_to_subreg["subreg_2_3"] = SubReg_subreg_01 + 2;
    name_to_subreg["subreg_0_1_2"] = SubReg_subreg_012;
    name_to_subreg["subreg_1_2_3"] = SubReg_subreg_012 + 1;

    // Build MCRegisterClass & TargetRegisterClass descriptors
    struct RCSpec {
      ValhallRCId id;
      const char *name;
      unsigned halfregs;
      uint16_t bits;
    };
    static const RCSpec kSpecs[RC_COUNT] = {
      {RC_gp16regs,   "gp16regs",    1,  16},
      {RC_gp16loregs, "gp16loregs",  1,  16},
      {RC_gp16hiregs, "gp16hiregs",  1,  16},
      {RC_gpregs,     "gpregs",      2,  32},
      {RC_gp48regs,   "gp48regs",    3,  48},
      {RC_gp64regs,   "gp64regs",    4,  64},
      {RC_gp96regs,   "gp96regs",    6,  96},
      {RC_gp128regs,  "gp128regs",   8, 128},
      {RC_gp160regs,  "gp160regs",  10, 160},
      {RC_gp192regs,  "gp192regs",  12, 192},
      {RC_gp224regs,  "gp224regs",  14, 224},
      {RC_gp256regs,  "gp256regs",  16, 256},
    };

    unsigned bitset_bytes = (total_regs + 7) / 8;
    mc_classes.reserve(RC_COUNT);
    target_classes.reserve(RC_COUNT);

    for (unsigned i = 0; i < RC_COUNT; ++i) {
      const auto &sp = kSpecs[i];
      rc_bitsets[i].assign(bitset_bytes, 0);
      for (MCPhysReg r : rc_regs[i]) {
        rc_bitsets[i][r / 8] |= static_cast<uint8_t>(1u << (r % 8));
      }
      uint32_t name_off = appendString(class_names_blob, sp.name);
      mc_classes.push_back(MCRegisterClass{
          rc_regs[i].data(),
          rc_bitsets[i].data(),
          name_off,
          static_cast<uint16_t>(rc_regs[i].size()),
          static_cast<uint16_t>(rc_bitsets[i].size()),
          static_cast<uint16_t>(sp.id),
          sp.bits,
          /*CopyCost=*/1,
          /*Allocatable=*/true,
      });

      uint32_t self_mask = (1u << i);
      if (i == RC_gp16regs) {
        self_mask |= (1u << RC_gp16loregs) | (1u << RC_gp16hiregs);
      }
      rc_subclass_masks[i].push_back(self_mask);
      // Populate SuperRegIndices & per-index SuperRC bitmasks for
      // TargetRegisterInfo::getMatchingSuperRegClass(A, B, Idx).
      // Verified against libGLES_mali.so strings: multi-word Valhall subreg
      // indices (64/96/128-bit) are strictly 64-bit-pair-aligned (sh % 4 == 0:
      // subreg_01/23/45/67, subreg_012/234/456, subreg_0123/2345/4567).
      // Odd-word multi-word indices (subreg_12, subreg_123, subreg_1234, etc.)
      // do not exist in ValhallGenRegisterInfo.inc.
      for (unsigned idx = 1; idx < SubReg_COUNT; ++idx) {
        unsigned w = sri_widths[idx];
        unsigned sh = sri_shifts[idx];
        if (w != sp.halfregs) continue;
        if (w >= 4 && (sh & 3u) != 0) continue;
        if (i == RC_gp16loregs && (sh & 1u) != 0) continue;
        if (i == RC_gp16hiregs && (sh & 1u) != 1) continue;
        uint32_t super_mask = 0;
        for (unsigned j = 0; j < RC_COUNT; ++j) {
          if (kSpecs[j].halfregs > sp.halfregs &&
              sh + w <= kSpecs[j].halfregs) {
            super_mask |= (1u << j);
          }
        }
        if (super_mask != 0) {
          rc_super_indices[i].push_back(static_cast<uint16_t>(idx));
          rc_subclass_masks[i].push_back(super_mask);
        }
      }
      rc_super_indices[i].push_back(0);
      // Reserve SuperClasses (populated after target_classes vector is complete).
      rc_super_classes[i].assign(2, nullptr);

      uint64_t lmask = (sp.halfregs >= 64) ? ~0ULL : ((1ULL << sp.halfregs) - 1ULL);
      target_classes.push_back(TargetRegisterClass{
          &mc_classes[i],
          rc_subclass_masks[i].data(),
          rc_super_indices[i].data(),
          LaneBitmask(lmask),
          /*AllocationPriority=*/0,
          /*TSFlags=*/0,
          /*HasDisjunctSubRegs=*/(sp.halfregs > 1),
          /*CoveredBySubRegs=*/(sp.halfregs > 1),
          rc_super_classes[i].data(),
          /*OrderFunc=*/nullptr,
      });
      rc_ptrs[i] = &target_classes[i];
      static const MVT::SimpleValueType kVTs16[] = {MVT::i16, MVT::f16, MVT::Other};
      static const MVT::SimpleValueType kVTs32[] = {MVT::i32, MVT::f32, MVT::Other};
      static const MVT::SimpleValueType kVTs64[] = {MVT::i64, MVT::f64, MVT::Other};
      static const MVT::SimpleValueType kVTsEmpty[] = {MVT::Other};
      const MVT::SimpleValueType *vts = kVTsEmpty;
      if (sp.bits == 16) vts = kVTs16;
      else if (sp.bits == 32) vts = kVTs32;
      else if (sp.bits == 64) vts = kVTs64;
      rc_infos[i] = {sp.bits, sp.bits, static_cast<unsigned>(sp.bits / 8), vts};
      rc_weights[i] = {sp.halfregs, kNumGP16Units};
      name_to_rc[sp.name] = &target_classes[i];
    }
    rc_super_classes[RC_gp16loregs][0] = rc_ptrs[RC_gp16regs];
    rc_super_classes[RC_gp16hiregs][0] = rc_ptrs[RC_gp16regs];

    // 32-bit GP sub-register-class aliases (all have identical 2-halfreg GP16 weight)
    name_to_rc["gp32regs"] = rc_ptrs[RC_gpregs];
    name_to_rc["gploregs"] = rc_ptrs[RC_gpregs];
    name_to_rc["gphiregs"] = rc_ptrs[RC_gpregs];
    name_to_rc["gp16even32regs"] = rc_ptrs[RC_gpregs];
  }
};

const int ValhallRegTables::kPSetGP16[2] = {0, -1};
const int ValhallRegTables::kPSetEmpty[1] = {-1};

const ValhallRegTables &getRegTables() {
  static const ValhallRegTables tables;
  return tables;
}

// Dummy LLVM Target instance for LLVMTargetMachine constructor
Target &getValhallLLVMTarget() {
  static Target T;
  return T;
}

// Exact ValhallItineraries from libGLES_mali.so @ 0x53665e + 0x302ff50
static const InstrStage kValhallStages[] = {
  {0, 0, 0, InstrStage::Required},
  {1, 0, 0, InstrStage::Required},
  {1, 0, 0, InstrStage::Required},
};

static const InstrItinerary kValhallItineraries[] = {
  {0, 0, 0, 0, 0},
  {0, 0, 0, 0, 0},
  {1, 1, 2, 0, 0},
  {1, 2, 3, 0, 0},
  {0, 0xffff, 0xffff, 0xffff, 0xffff},
};

// Default Valhall MCSchedModel (0x302ff50)
const MCSchedModel &getValhallSchedModel() {
  static const MCSchedModel M = []() {
    MCSchedModel m = MCSchedModel::GetDefaultSchedModel();
    m.IssueWidth = 1;
    m.MicroOpBufferSize = 0;      // Buffered in-order (no Pending queue / no bumpNode jump, matching libGLES_mali.so)
    m.LoopMicroOpBufferSize = 0;
    m.LoadLatency = 1;            // Exact LoadLatency=1 from libGLES_mali.so @ 0x302ff50
    m.HighLatency = 10;
    m.MispredictPenalty = 10;
    m.PostRAScheduler = true;
    m.CompleteModel = false;
    m.ProcID = 1;
    m.ProcResourceTable = nullptr;
    m.SchedClassTable = nullptr;
    m.NumProcResourceKinds = 0;
    m.NumSchedClasses = 0;
    m.InstrItineraries = kValhallItineraries;
    return m;
  }();
  return M;
}

const SubtargetSubTypeKV *getValhallSubTypeKV() {
  static const SubtargetSubTypeKV kSubtypes[1] = {
      {"valhall", FeatureBitArray({0, 0, 0, 0}), FeatureBitArray({0, 0, 0, 0}), &getValhallSchedModel()},
  };
  return kSubtypes;
}

}  // namespace

// ============================================================================
// ValhallRegisterInfo
// ============================================================================

ValhallRegisterInfo::ValhallRegisterInfo(unsigned rp_limit)
    : TargetRegisterInfo(&getRegTables().tri_desc,
                         getRegTables().rc_ptrs.data(),
                         getRegTables().rc_ptrs.data() + RC_COUNT,
                         getRegTables().sri_names.data(),
                         getRegTables().sri_lane_masks.data(),
                         LaneBitmask(0xFFFFULL),
                         getRegTables().rc_infos.data(),
                         /*Mode=*/0),
      rp_limit_(rp_limit ? rp_limit : 128) {
  const auto &T = getRegTables();
  InitMCRegisterInfo(T.reg_descs.data(),
                     T.total_regs,
                     /*RA=*/0,
                     /*PC=*/0,
                     T.mc_classes.data(),
                     RC_COUNT,
                     reinterpret_cast<const MCPhysReg (*)[2]>(T.reg_unit_roots.data()),
                     T.total_units,
                     T.diff_lists.data(),
                     T.reg_unit_lane_masks.data(),
                     T.reg_names_blob.c_str(),
                     T.class_names_blob.c_str(),
                     T.sub_reg_indices.data(),
                     SubReg_COUNT,
                     T.sub_idx_ranges.data(),
                     T.reg_encoding_table.data());
}

const TargetRegisterClass *
ValhallRegisterInfo::lookupRegClass(const char *name) const {
  if (!name) return nullptr;
  const auto &m = getRegTables().name_to_rc;
  auto it = m.find(name);
  return (it != m.end()) ? it->second : nullptr;
}

unsigned ValhallRegisterInfo::lookupSubReg(const char *name) const {
  if (!name || name[0] == '\0') return NoSubReg;
  const auto &m = getRegTables().name_to_subreg;
  auto it = m.find(name);
  return (it != m.end()) ? it->second : ~0u;
}

MCRegister ValhallRegisterInfo::lookupPhysReg(const char *name) const {
  if (!name || name[0] == '\0') return MCRegister();
  const auto &m = getRegTables().name_to_physreg;
  auto it = m.find(name);
  return (it != m.end()) ? MCRegister(it->second) : MCRegister();
}

unsigned ValhallRegisterInfo::getRegClassHalfregWeight(
    const TargetRegisterClass *RC) const {
  return getRegClassWeight(RC).RegWeight;
}

const char *ValhallRegisterInfo::getRegClassName(
    const TargetRegisterClass *RC) const {
  if (!RC) return "gpregs";
  return TargetRegisterInfo::getRegClassName(RC);
}

const char *ValhallRegisterInfo::getSubRegName(unsigned Idx) const {
  if (Idx == NoSubReg || Idx >= SubReg_COUNT) return "";
  return getRegTables().sri_names[Idx - 1];
}

const TargetRegisterClass *
ValhallRegisterInfo::getRegClassForSubReg(unsigned Idx) const {
  if (Idx == NoSubReg || Idx >= SubReg_COUNT) return nullptr;
  const auto &T = getRegTables();
  switch (T.sri_widths[Idx]) {
    case 1:  return T.rc_ptrs[RC_gp16regs];
    case 2:  return T.rc_ptrs[RC_gpregs];
    case 3:  return T.rc_ptrs[RC_gp48regs];
    case 4:  return T.rc_ptrs[RC_gp64regs];
    case 6:  return T.rc_ptrs[RC_gp96regs];
    case 8:  return T.rc_ptrs[RC_gp128regs];
    case 10: return T.rc_ptrs[RC_gp160regs];
    case 12: return T.rc_ptrs[RC_gp192regs];
    case 14: return T.rc_ptrs[RC_gp224regs];
    case 16: return T.rc_ptrs[RC_gp256regs];
    default: return nullptr;
  }
}

const TargetRegisterClass *
ValhallRegisterInfo::getMinimalRegClassForPhysReg(MCRegister Reg) const {
  if (!Reg.isValid()) return nullptr;
  const auto &T = getRegTables();
  static const ValhallRCId kOrder[] = {
      RC_gp16regs, RC_gpregs, RC_gp48regs, RC_gp64regs, RC_gp96regs,
      RC_gp128regs, RC_gp160regs, RC_gp192regs, RC_gp224regs, RC_gp256regs};
  for (ValhallRCId id : kOrder) {
    if (T.rc_ptrs[id]->contains(Reg)) return T.rc_ptrs[id];
  }
  return nullptr;
}

std::string ValhallRegisterInfo::getPhysRegName(MCRegister PhysReg) const {
  if (!PhysReg.isValid()) return "";
  const char *raw = getName(PhysReg);
  if (!raw || raw[0] == '\0') return "";
  if (raw[0] == '$') return std::string(raw);
  return std::string("$") + raw;
}

const MCPhysReg *
ValhallRegisterInfo::getCalleeSavedRegs(const MachineFunction *) const {
  static const MCPhysReg kEmpty[] = {0};
  return kEmpty;
}

const uint32_t *
ValhallRegisterInfo::getCallPreservedMask(const MachineFunction &,
                                          CallingConv::ID) const {
  return getNoPreservedMask();
}

const uint32_t *ValhallRegisterInfo::getNoPreservedMask() const {
  static std::vector<uint32_t> mask((getRegTables().total_regs + 31) / 32, 0);
  return mask.data();
}

ArrayRef<const uint32_t *> ValhallRegisterInfo::getRegMasks() const {
  return None;
}

ArrayRef<const char *> ValhallRegisterInfo::getRegMaskNames() const {
  return None;
}

BitVector ValhallRegisterInfo::getReservedRegs(const MachineFunction &) const {
  const auto &T = getRegTables();
  BitVector reserved(T.total_regs, false);
  for (unsigned r = T.first_reserved_reg; r < T.total_regs; ++r) {
    reserved.set(r);
  }
  return reserved;
}

bool ValhallRegisterInfo::isConstantPhysReg(MCRegister PhysReg) const {
  const auto &T = getRegTables();
  return PhysReg.id() >= T.first_reserved_reg && PhysReg.id() < T.hidden_frame_reg;
}

const RegClassWeight &
ValhallRegisterInfo::getRegClassWeight(const TargetRegisterClass *RC) const {
  return getRegTables().rc_weights[RC->getID()];
}

unsigned ValhallRegisterInfo::getRegUnitWeight(unsigned RegUnit) const {
  return (RegUnit < kNumGP16Units) ? 1u : 0u;
}

const char *ValhallRegisterInfo::getRegPressureSetName(unsigned Idx) const {
  return (Idx == 0) ? "GP16Regs" : "";
}

unsigned ValhallRegisterInfo::getRegPressureSetLimit(const MachineFunction &,
                                                     unsigned Idx) const {
  return (Idx == 0) ? rp_limit_ : 0u;
}

const int *ValhallRegisterInfo::getRegClassPressureSets(
    const TargetRegisterClass *) const {
  return ValhallRegTables::kPSetGP16;
}

const int *ValhallRegisterInfo::getRegUnitPressureSets(unsigned RegUnit) const {
  return (RegUnit < kNumGP16Units) ? ValhallRegTables::kPSetGP16
                                   : ValhallRegTables::kPSetEmpty;
}

Register ValhallRegisterInfo::getFrameRegister(const MachineFunction &) const {
  return Register(getRegTables().hidden_frame_reg);
}

void ValhallRegisterInfo::eliminateFrameIndex(MachineBasicBlock::iterator, int,
                                              unsigned, RegScavenger *) const {}

LaneBitmask ValhallRegisterInfo::composeSubRegIndexLaneMaskImpl(
    unsigned IdxA, LaneBitmask Mask) const {
  if (IdxA == NoSubReg || IdxA >= SubReg_COUNT) return Mask;
  const auto &T = getRegTables();
  unsigned shift = T.sri_shifts[IdxA];
  LaneBitmask sub_mask = T.sri_lane_masks[IdxA];
  return LaneBitmask(Mask.getAsInteger() << shift) & sub_mask;
}

LaneBitmask ValhallRegisterInfo::reverseComposeSubRegIndexLaneMaskImpl(
    unsigned IdxA, LaneBitmask Mask) const {
  if (IdxA == NoSubReg || IdxA >= SubReg_COUNT) return Mask;
  const auto &T = getRegTables();
  unsigned shift = T.sri_shifts[IdxA];
  LaneBitmask sub_mask = T.sri_lane_masks[IdxA];
  return LaneBitmask((Mask & sub_mask).getAsInteger() >> shift);
}

unsigned ValhallRegisterInfo::composeSubRegIndicesImpl(unsigned IdxA,
                                                       unsigned IdxB) const {
  if (IdxA == NoSubReg) return IdxB;
  if (IdxB == NoSubReg) return IdxA;
  if (IdxA >= SubReg_COUNT || IdxB >= SubReg_COUNT) return NoSubReg;
  const auto &T = getRegTables();
  unsigned shift = T.sri_shifts[IdxA] + T.sri_shifts[IdxB];
  unsigned width = T.sri_widths[IdxB];
  for (unsigned idx = 1; idx < SubReg_COUNT; ++idx) {
    if (T.sri_shifts[idx] == shift && T.sri_widths[idx] == width) {
      return idx;
    }
  }
  return NoSubReg;
}

const TargetRegisterClass *ValhallRegisterInfo::getLargestLegalSuperClass(
    const TargetRegisterClass *RC, const MachineFunction &) const {
  if (!RC) return nullptr;
  if (RC->getID() == RC_gp16loregs || RC->getID() == RC_gp16hiregs) {
    return getRegTables().rc_ptrs[RC_gp16regs];
  }
  return RC;
}

const TargetRegisterClass *
ValhallRegisterInfo::getSubClassWithSubReg(const TargetRegisterClass *RC,
                                           unsigned Idx) const {
  if (!RC || Idx == NoSubReg) return RC;
  if (Idx >= SubReg_COUNT) return nullptr;
  LaneBitmask needed = getRegTables().sri_lane_masks[Idx];
  if ((RC->LaneMask & needed) == needed) return RC;
  return nullptr;
}

const TargetRegisterClass *
ValhallRegisterInfo::getCommonSubClass(const TargetRegisterClass *A,
                                       const TargetRegisterClass *B) const {
  if (!A || !B) return nullptr;
  if (A == B) return A;
  if (A->getID() == RC_gp16regs &&
      (B->getID() == RC_gp16loregs || B->getID() == RC_gp16hiregs))
    return B;
  if (B->getID() == RC_gp16regs &&
      (A->getID() == RC_gp16loregs || A->getID() == RC_gp16hiregs))
    return A;
  return nullptr;
}

// ============================================================================
// ValhallInstrInfo
// ============================================================================

ValhallInstrInfo::ValhallInstrInfo() : TargetInstrInfo() {}

void ValhallInstrInfo::setOpcodeDef0RegClass(unsigned llvm_op, int16_t rc_id) {
  if (llvm_op <= TargetOpcode::GENERIC_OP_END || llvm_op >= desc_table_.size())
    return;
  if (rc_id < 0 || rc_id >= RC_COUNT) return;
  MCInstrDesc &d = desc_table_[llvm_op];
  if (d.NumDefs == 0 || !d.OpInfo) return;
  auto *oi = const_cast<MCOperandInfo *>(d.OpInfo);
  int16_t cur = oi[0].RegClass;
  if (cur < 0) {
    oi[0].RegClass = rc_id;
  } else if (cur != rc_id) {
    bool cur16 = (cur == RC_gp16regs || cur == RC_gp16loregs || cur == RC_gp16hiregs);
    bool new16 = (rc_id == RC_gp16regs || rc_id == RC_gp16loregs || rc_id == RC_gp16hiregs);
    if (cur16 && new16) {
      oi[0].RegClass = RC_gp16regs;
    }
  }
  if (d.NumOperands >= 2 && oi[1].Constraints != 0) {
    oi[1].RegClass = oi[0].RegClass;
  }
}

std::vector<unsigned>
ValhallInstrInfo::registerOpcodes(const PyLLVMOpcodeDesc *descs,
                                  uint32_t count) {
  constexpr unsigned kBaseEnd = TargetOpcode::GENERIC_OP_END + 1;
  desc_table_.clear();
  op_info_pool_.clear();
  meta_.clear();

  // Pre-allocate standard generic opcode table slots [0..kBaseEnd-1]
  desc_table_.resize(kBaseEnd + count);
  for (unsigned op = 0; op < kBaseEnd; ++op) {
    MCInstrDesc &d = desc_table_[op];
    std::memset(&d, 0, sizeof(d));
    d.Opcode = static_cast<unsigned short>(op);
    d.Flags = (1ULL << MCID::Pseudo) | (1ULL << MCID::Variadic);
  }
  // Configure key standard opcodes accurately
  desc_table_[TargetOpcode::COPY].NumDefs = 1;
  desc_table_[TargetOpcode::COPY].NumOperands = 2;
  desc_table_[TargetOpcode::COPY].Flags =
      (1ULL << MCID::Pseudo) | (1ULL << MCID::CheapAsAMove);

  desc_table_[TargetOpcode::IMPLICIT_DEF].NumDefs = 1;
  desc_table_[TargetOpcode::IMPLICIT_DEF].NumOperands = 1;
  desc_table_[TargetOpcode::IMPLICIT_DEF].Flags = (1ULL << MCID::Pseudo);

  desc_table_[TargetOpcode::KILL].NumDefs = 0;
  desc_table_[TargetOpcode::KILL].NumOperands = 0;
  desc_table_[TargetOpcode::KILL].Flags =
      (1ULL << MCID::Pseudo) | (1ULL << MCID::Variadic);

  desc_table_[TargetOpcode::PHI].NumDefs = 1;
  desc_table_[TargetOpcode::PHI].NumOperands = 1;
  desc_table_[TargetOpcode::PHI].Flags =
      (1ULL << MCID::Pseudo) | (1ULL << MCID::Variadic);

  desc_table_[TargetOpcode::REG_SEQUENCE].NumDefs = 1;
  desc_table_[TargetOpcode::REG_SEQUENCE].NumOperands = 1;
  desc_table_[TargetOpcode::REG_SEQUENCE].Flags =
      (1ULL << MCID::Pseudo) | (1ULL << MCID::Variadic);

  desc_table_[TargetOpcode::SUBREG_TO_REG].NumDefs = 1;
  desc_table_[TargetOpcode::SUBREG_TO_REG].NumOperands = 4;
  desc_table_[TargetOpcode::SUBREG_TO_REG].Flags =
      (1ULL << MCID::Pseudo) | (1ULL << MCID::Variadic);

  desc_table_[TargetOpcode::INSERT_SUBREG].NumDefs = 1;
  desc_table_[TargetOpcode::INSERT_SUBREG].NumOperands = 4;
  desc_table_[TargetOpcode::INSERT_SUBREG].Flags =
      (1ULL << MCID::Pseudo) | (1ULL << MCID::Variadic);

  desc_table_[TargetOpcode::EXTRACT_SUBREG].NumDefs = 1;
  desc_table_[TargetOpcode::EXTRACT_SUBREG].NumOperands = 3;
  desc_table_[TargetOpcode::EXTRACT_SUBREG].Flags =
      (1ULL << MCID::Pseudo) | (1ULL << MCID::Variadic);

  std::vector<unsigned> mapped(count, 0);
  // Reserve enough MCOperandInfo slots so vector never reallocates
  size_t total_op_infos = 4;  // for COPY / SUBREG_TO_REG / INSERT_SUBREG
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t min_ops = std::max<uint32_t>(descs[i].num_defs, 1u);
    if (descs[i].flags & PYLLVM_OPF_TIED_USE1_TO_DEF0) {
      min_ops = std::max<uint32_t>(min_ops, 2u);
    }
    total_op_infos += min_ops;
  }
  op_info_pool_.resize(total_op_infos);
  for (auto &oi : op_info_pool_) {
    oi.RegClass = -1;  // unconstrained (0 would be RC_gp16regs!)
    oi.Flags = 0;
    oi.OperandType = MCOI::OPERAND_UNKNOWN;
    oi.Constraints = 0;
  }
  desc_table_[TargetOpcode::COPY].OpInfo = &op_info_pool_[0];
  desc_table_[TargetOpcode::IMPLICIT_DEF].OpInfo = &op_info_pool_[0];
  desc_table_[TargetOpcode::PHI].OpInfo = &op_info_pool_[0];
  desc_table_[TargetOpcode::REG_SEQUENCE].OpInfo = &op_info_pool_[0];
  desc_table_[TargetOpcode::SUBREG_TO_REG].OpInfo = &op_info_pool_[0];
  desc_table_[TargetOpcode::INSERT_SUBREG].OpInfo = &op_info_pool_[0];
  desc_table_[TargetOpcode::EXTRACT_SUBREG].OpInfo = &op_info_pool_[0];

  size_t pool_cursor = 4;
  for (uint32_t i = 0; i < count; ++i) {
    const PyLLVMOpcodeDesc &src = descs[i];
    unsigned llvm_op = kBaseEnd + i;
    if (src.flags & PYLLVM_OPF_IS_COPY) {
      llvm_op = TargetOpcode::COPY;
    } else if (src.flags & PYLLVM_OPF_IS_PHI) {
      llvm_op = TargetOpcode::PHI;
    } else if (src.flags & PYLLVM_OPF_IS_IMPLICIT_DEF) {
      llvm_op = TargetOpcode::IMPLICIT_DEF;
    } else if (src.flags & PYLLVM_OPF_IS_KILL) {
      llvm_op = TargetOpcode::KILL;
    } else if (src.flags & PYLLVM_OPF_IS_REG_SEQ) {
      llvm_op = TargetOpcode::REG_SEQUENCE;
    } else if (src.flags & PYLLVM_OPF_IS_SUBREG_TO_REG) {
      llvm_op = TargetOpcode::SUBREG_TO_REG;
    } else if (src.flags & PYLLVM_OPF_IS_INSERT_SUBREG) {
      llvm_op = TargetOpcode::INSERT_SUBREG;
    } else if (src.flags & PYLLVM_OPF_IS_EXTRACT_SUBREG) {
      llvm_op = TargetOpcode::EXTRACT_SUBREG;
    } else {
      MCInstrDesc &d = desc_table_[llvm_op];
      std::memset(&d, 0, sizeof(d));
      d.Opcode = static_cast<unsigned short>(llvm_op);
      d.SchedClass = 2;
      d.NumDefs = static_cast<unsigned char>(std::min<uint32_t>(src.num_defs, 255));
      unsigned min_ops = d.NumDefs;
      if ((src.flags & PYLLVM_OPF_TIED_USE1_TO_DEF0) && d.NumDefs >= 1) {
        min_ops = std::max<unsigned>(min_ops, 2u);
      }
      d.NumOperands = static_cast<unsigned char>(min_ops);
      d.OpInfo = (min_ops > 0) ? &op_info_pool_[pool_cursor] : nullptr;
      if ((src.flags & PYLLVM_OPF_TIED_USE1_TO_DEF0) && min_ops >= 2) {
        // Tie operand 1 to def 0 in MCInstrDesc so MachineVerifier validates explicit tied use.
        op_info_pool_[pool_cursor + 1].Constraints =
            static_cast<uint16_t>((1u << MCOI::TIED_TO) | (0u << 4));
      }
      pool_cursor += min_ops;

      uint64_t f = (1ULL << MCID::Variadic);
      if (src.flags & PYLLVM_OPF_MAY_LOAD)     f |= (1ULL << MCID::MayLoad);
      if (src.flags & PYLLVM_OPF_MAY_STORE)    f |= (1ULL << MCID::MayStore);
      if (src.flags & PYLLVM_OPF_SIDE_EFFECTS) f |= (1ULL << MCID::UnmodeledSideEffects);
      if (src.flags & PYLLVM_OPF_TERMINATOR)   f |= (1ULL << MCID::Terminator);
      if (src.flags & PYLLVM_OPF_BRANCH)       f |= (1ULL << MCID::Branch);
      if (src.flags & PYLLVM_OPF_RETURN)       f |= (1ULL << MCID::Return);
      if (src.flags & PYLLVM_OPF_BARRIER)          f |= (1ULL << MCID::Barrier);
      if (src.flags & PYLLVM_OPF_CONVERGENT)       f |= (1ULL << MCID::Convergent);
      if (src.flags & PYLLVM_OPF_CALL)             f |= (1ULL << MCID::Call);
      if (src.flags & PYLLVM_OPF_INDIRECT_BRANCH)  f |= (1ULL << MCID::IndirectBranch);
      if (src.flags & PYLLVM_OPF_CHEAP_AS_MOVE)    f |= (1ULL << MCID::CheapAsAMove);
      if (src.flags & PYLLVM_OPF_REMATERIALIZABLE) f |= (1ULL << MCID::Rematerializable);
      d.Flags = f;
    }

    mapped[i] = llvm_op;
    meta_[llvm_op] = ValhallOpcodeMeta{
        src.name ? std::string(src.name) : std::string(),
        src.flags,
        src.latency >= 0 ? src.latency : 1,
    };
  }

  InitMCInstrInfo(desc_table_.data(), nullptr, nullptr, nullptr, nullptr,
                  static_cast<unsigned>(desc_table_.size()));
  return mapped;
}

const ValhallOpcodeMeta *
ValhallInstrInfo::getOpcodeMeta(unsigned llvm_opcode) const {
  auto it = meta_.find(llvm_opcode);
  return (it != meta_.end()) ? &it->second : nullptr;
}

const char *ValhallInstrInfo::getOpcodeName(unsigned llvm_opcode) const {
  if (const auto *m = getOpcodeMeta(llvm_opcode)) {
    if (!m->name.empty()) return m->name.c_str();
  }
  switch (llvm_opcode) {
    case TargetOpcode::COPY:           return "COPY";
    case TargetOpcode::PHI:            return "PHI";
    case TargetOpcode::IMPLICIT_DEF:   return "IMPLICIT_DEF";
    case TargetOpcode::KILL:           return "KILL";
    case TargetOpcode::REG_SEQUENCE:   return "REG_SEQUENCE";
    case TargetOpcode::SUBREG_TO_REG:  return "SUBREG_TO_REG";
    case TargetOpcode::INSERT_SUBREG:  return "INSERT_SUBREG";
    case TargetOpcode::EXTRACT_SUBREG: return "EXTRACT_SUBREG";
    default:                           return "UNKNOWN";
  }
}

int32_t ValhallInstrInfo::getValhallLatency(unsigned llvm_opcode) const {
  if (const auto *m = getOpcodeMeta(llvm_opcode)) return m->latency;
  return 1;
}

bool ValhallInstrInfo::isSchedulingBoundary(const MachineInstr &MI,
                                            const MachineBasicBlock *MBB,
                                            const MachineFunction &MF) const {
  if (MI.isTerminator() || MI.isPosition() || MI.isInlineAsm() || MI.isCall())
    return true;
  if (const auto *m = getOpcodeMeta(MI.getOpcode())) {
    if (m->flags & (PYLLVM_OPF_TERMINATOR | PYLLVM_OPF_BARRIER |
                    PYLLVM_OPF_RETURN | PYLLVM_OPF_CALL))
      return true;
  }
  return false;
}

unsigned ValhallInstrInfo::getInstrLatency(const InstrItineraryData *,
                                           const MachineInstr &MI,
                                           unsigned *) const {
  int32_t lat = getValhallLatency(MI.getOpcode());
  return lat >= 0 ? static_cast<unsigned>(lat) : 1u;
}

// ============================================================================
// ValhallSubtarget & ValhallTargetMachine
// ============================================================================

bool ValhallInstrInfo::areMemAccessesTriviallyDisjoint(
    const MachineInstr &MIa, const MachineInstr &MIb) const {
  if (!MIa.hasOneMemOperand() || !MIb.hasOneMemOperand()) return false;
  const MachineMemOperand *MMOa = *MIa.memoperands_begin();
  const MachineMemOperand *MMOb = *MIb.memoperands_begin();
  // Grounded in ValhallInstrInfo::areMemAccessesDisjoint (0x1efe010):
  // invariant loads are always disjoint from other accesses.
  if (MMOa->isInvariant() || MMOb->isInvariant()) return true;
  const AAMDNodes AAa = MMOa->getAAInfo();
  const AAMDNodes AAb = MMOb->getAAInfo();
  if (AAa.TBAA && AAb.TBAA && AAa.TBAA != AAb.TBAA) return true;
  return false;
}

ValhallTargetLowering::ValhallTargetLowering(const TargetMachine &TM,
                                             const ValhallRegisterInfo *TRI)
    : TargetLowering(TM) {
  // Register legal scalar types so GenericScheduler::initPolicy (0x27cdb10)
  // computes ShouldTrackPressure = (NumRegionInstrs > getNumAllocatableRegs(i32) / 2),
  // matching libGLES_mali.so (64 GP32 regs / 2 = 32 instructions).
  addRegisterClass(MVT::i32, getRegTables().rc_ptrs[RC_gpregs]);
  addRegisterClass(MVT::i64, getRegTables().rc_ptrs[RC_gp64regs]);
  addRegisterClass(MVT::f16, getRegTables().rc_ptrs[RC_gp16regs]);
  addRegisterClass(MVT::f32, getRegTables().rc_ptrs[RC_gpregs]);
  addRegisterClass(MVT::f64, getRegTables().rc_ptrs[RC_gp64regs]);
  computeRegisterProperties(TRI);
}

ValhallSubtarget::ValhallSubtarget(const Triple &TT, const TargetMachine &TM, unsigned rp_limit)
    : TargetSubtargetInfo(TT, "valhall", "valhall", "",
                          ArrayRef<SubtargetFeatureKV>(),
                          ArrayRef<SubtargetSubTypeKV>(getValhallSubTypeKV(), 1),
                          nullptr, nullptr, nullptr, kValhallStages, nullptr, nullptr),
      TRI_(rp_limit),
      TII_(),
      TFL_(),
      TLI_(TM, &TRI_),
      SchedModel_(getValhallSchedModel()) {}

void ValhallSubtarget::overrideSchedPolicy(MachineSchedPolicy &Policy,
                                           unsigned) const {
  // Enable lane mask tracking so ScheduleDAGInstrs does not add false
  // SDep::Output (lat=1) edges between disjoint subregister writes of the same vreg.
  Policy.ShouldTrackLaneMasks = true;
}

static const char *kValhallDataLayout =
    "e-m:e-i8:8-i16:16-i32:32-i64:64-f32:32-f64:64-v16:16-v32:32-v64:64-v128:128-n16:32:64";

class ValhallMCAsmInfo final : public MCAsmInfo {
public:
  ValhallMCAsmInfo() : MCAsmInfo() {}
};

ValhallTargetMachine::ValhallTargetMachine(unsigned rp_limit)
    : LLVMTargetMachine(getValhallLLVMTarget(),
                        kValhallDataLayout,
                        Triple("aarch64-unknown-unknown"),
                        "valhall",
                        "",
                        TargetOptions(),
                        Reloc::Static,
                        CodeModel::Small,
                        CodeGenOpt::Default),
      Subtarget_(Triple("aarch64-unknown-unknown"), *this, rp_limit) {
  AsmInfo = std::make_unique<ValhallMCAsmInfo>();
  // Borrow MC base pointers from Subtarget_ (released in ~ValhallTargetMachine
  // because MCRegisterInfo/MCInstrInfo/MCSubtargetInfo lack virtual dtors).
  MRI.reset(static_cast<const MCRegisterInfo *>(Subtarget_.getRegisterInfo()));
  MII.reset(static_cast<const MCInstrInfo *>(Subtarget_.getInstrInfo()));
  STI.reset(static_cast<const MCSubtargetInfo *>(&Subtarget_));
}

ValhallTargetMachine::~ValhallTargetMachine() {
  MRI.release();
  MII.release();
  STI.release();
}

}  // namespace pyllvm
