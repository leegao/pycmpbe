#include "llvm/Analysis/MemoryLocation.h"
#include "valhall_target.h"

#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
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
  std::vector<uint16_t> mid_bank_regs;  // Bank 2 GP regs overlapping r16..r47 (h32..h95)
  std::vector<uint8_t> is_mid_bank;     // O(1) lookup by physreg ID
  std::vector<uint8_t> is_even_quad;    // O(1) lookup for 4-word-aligned gp128regs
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

  explicit ValhallRegTables(bool enable_alloc_prio) {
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

    // Track GP physical register halfreg spans [start_h, width_h) for SubReg/SuperReg diff lists.
    struct GPPhysSpan {
      unsigned reg_id;
      unsigned start_h;
      unsigned width_h;
      bool is_standard;  // false for synthetic w3_* (no 48-bit subreg index)
    };
    std::vector<GPPhysSpan> gp_spans;

    // 1) $h0 .. $h127 (128 16-bit halfregs, RegUnits 0..127)
    for (unsigned i = 0; i < kNumGP16Units; ++i) {
      unsigned r = addPhysReg("h" + std::to_string(i), {i}, true);
      gp_spans.push_back({r, i, 1, true});
      reg_unit_roots.push_back({static_cast<MCPhysReg>(r), 0});
      rc_regs[RC_gp16regs].push_back(static_cast<MCPhysReg>(r));
      if ((i & 1u) == 0)
        rc_regs[RC_gp16loregs].push_back(static_cast<MCPhysReg>(r));
      else
        rc_regs[RC_gp16hiregs].push_back(static_cast<MCPhysReg>(r));
      // gp16even32regs: 16-bit halfregs belonging to even 32-bit GP regs
      // ($h0, $h1, $h4, $h5, ... i.e. (i & 2) == 0).
      if ((i & 2u) == 0)
        rc_regs[RC_gp16even32regs].push_back(static_cast<MCPhysReg>(r));
    }

    // 2) $r0 .. $r63 (64 32-bit GP regs, RegUnits {2i, 2i+1})
    //    gploregs = even 32-bit GP regs ($r0, $r2, ..., $r62: subreg_0 of $d0..$d31)
    //    gphiregs = odd  32-bit GP regs ($r1, $r3, ..., $r63: subreg_1 of $d0..$d31)
    for (unsigned i = 0; i < kNumGP32Regs; ++i) {
      unsigned r = addPhysReg("r" + std::to_string(i), {2 * i, 2 * i + 1}, true);
      gp_spans.push_back({r, 2 * i, 2, true});
      rc_regs[RC_gpregs].push_back(static_cast<MCPhysReg>(r));
      if ((i & 1u) == 0)
        rc_regs[RC_gploregs].push_back(static_cast<MCPhysReg>(r));
      else
        rc_regs[RC_gphiregs].push_back(static_cast<MCPhysReg>(r));
    }

    // 3) gp48regs ($hp0..$hp31) added after wide tuples to match libGLES_mali.so SubRegs order.

    // 4..7) All multi-word GP tuples (>= 64-bit) are 64-bit-pair-aligned:
    // index i starts at $r{2*i} (halfreg 4*i) and covers n32 consecutive 32-bit regs.
    //   $d0..$d31   (gp64regs,  2 words: $r{2i}..$r{2i+1})
    //   $p0..$p30   (gp96regs,  3 words: $r{2i}..$r{2i+2})
    //   $q0..$q30   (gp128regs, 4 words: $r{2i}..$r{2i+3})
    //   $t0..$t29   (gp160regs, 5 words: $r{2i}..$r{2i+4})
    //   $s0..$s29   (gp192regs, 6 words: $r{2i}..$r{2i+5})
    //   $sep0..$sep28 (gp224regs, 7 words: $r{2i}..$r{2i+6})
    //   $o0..$o28   (gp256regs, 8 words: $r{2i}..$r{2i+7})
    auto addWideTuple = [&](ValhallRCId rc, const char *pfx, unsigned n32) {
      for (unsigned i = 0; 2 * i + n32 <= kNumGP32Regs; ++i) {
        unsigned start_h = 4 * i;
        std::vector<unsigned> u;
        u.reserve(2 * n32);
        for (unsigned k = 0; k < 2 * n32; ++k) u.push_back(start_h + k);
        unsigned r = addPhysReg(std::string(pfx) + std::to_string(i), u, true);
        gp_spans.push_back({r, start_h, 2 * n32, true});
        rc_regs[rc].push_back(static_cast<MCPhysReg>(r));
      }
    };
    addWideTuple(RC_gp64regs,  "d",   2);
    addWideTuple(RC_gp96regs,  "p",   3);
    addWideTuple(RC_gp128regs, "q",   4);
    addWideTuple(RC_gp160regs, "t",   5);
    addWideTuple(RC_gp192regs, "s",   6);
    addWideTuple(RC_gp224regs, "sep", 7);
    addWideTuple(RC_gp256regs, "o",   8);

    // 48-bit HP registers ($hp0..$hp31: 3 halfregs starting at 4*i, covering
    // $h{4i}, $h{4i+1}, $h{4i+2} and $r{2i}), matching ValhallRegDesc in libGLES_mali.so.
    for (unsigned i = 0; i < 32; ++i) {
      unsigned start_h = 4 * i;
      unsigned r = addPhysReg("hp" + std::to_string(i), {start_h, start_h + 1, start_h + 2}, true);
      gp_spans.push_back({r, start_h, 3, true});
      rc_regs[RC_gp48regs].push_back(static_cast<MCPhysReg>(r));
    }

    // Record Bank 2 GP registers (any GP reg overlapping $r16..$r47 = $h32..$h95)
    // so 32-reg mode (ValhallRegisterInfo::getReservedRegs @ 0x1ff1810) reserves them.
    for (const auto &sp : gp_spans) {
      if (sp.start_h < 96 && sp.start_h + sp.width_h > 32) {
        mid_bank_regs.push_back(static_cast<uint16_t>(sp.reg_id));
      }
    }

    // 7a) Order each GP register class's raw allocation order to match Valhall
    // hardware bank order:
    //   Bank 0: r0..r15  (halfregs 0..31)   — 32-reg-mode lo bank
    //   Bank 1: r48..r59 (halfregs 96..119) — 32-reg-mode hi bank
    //   Bank 2: r16..r47 (halfregs 32..95)  — 64-reg-mode mid bank
    //   Bank 3: r60..r63 (halfregs 120..127) — ABI/live-in bank
    // For gp128regs ($q), additionally prioritize 4-word-aligned (even) quads
    // ($q0,$q2,$q4,$q6, $q24,$q26,$q28, $q8..$q22, $q30) before odd quads
    // (matching ValhallRegisterInfo::getDynamicOrder @ 0x1ff26c0).
    {
      std::unordered_map<unsigned, std::pair<unsigned, unsigned>> id_to_span;
      id_to_span.reserve(gp_spans.size());
      for (const auto &sp : gp_spans) {
        id_to_span[sp.reg_id] = {sp.start_h, sp.width_h};
      }
      auto bankOf = [](unsigned start_h, unsigned width_h) -> unsigned {
        unsigned end_h = start_h + width_h;
        if (end_h <= 32) return 0;                   // purely in r0..r15
        if (start_h >= 96 && end_h <= 128) return 1; // purely in r48..r63 (Order[1] @ 0x48d0a0)
        return 2;                                    // r16..r47 or straddling banks
      };
      for (unsigned rc = 0; rc < RC_COUNT; ++rc) {
        // Match libGLES_mali.so 0x48d460 bank-interleaved raw order
        // ([q0..q6, q24..q30, q7..q23] for gp128regs); Pass 1 even-quad
        // filtering is applied in buildAllocationOrder (getDynamicOrder 0x1ff26c0).
        std::stable_sort(rc_regs[rc].begin(), rc_regs[rc].end(),
                         [&](MCPhysReg a, MCPhysReg b) {
                           auto sa = id_to_span[a];
                           auto sb = id_to_span[b];
                           unsigned ba = bankOf(sa.first, sa.second);
                           unsigned bb = bankOf(sb.first, sb.second);
                           if (ba != bb) return ba < bb;
                           return sa.first < sb.first;
                         });
      }
    }

    // 7b) Populate MCRegisterDesc::SubRegs, SuperRegs, and SubRegIndices diff lists
    // for all GP physical registers so MCSubRegIterator / MCSuperRegIterator /
    // getSubReg() / LivePhysRegs / post-RA MachineVerifier work natively.
    auto lookupSubRegIdxForSpan = [](unsigned delta_h, unsigned width_h) -> uint16_t {
      if (width_h == 1 && delta_h < 16)
        return static_cast<uint16_t>(SubReg_halfreg_0 + delta_h);
      if (width_h == 3 && (delta_h & 3u) == 0 && (delta_h >> 2) < 4)
        return static_cast<uint16_t>(SubReg_hp0 + (delta_h >> 2));
      if ((delta_h & 1u) != 0) return 0;
      unsigned w_off = delta_h >> 1;
      if (width_h == 2 && w_off < 8)
        return static_cast<uint16_t>(SubReg_subreg_0 + w_off);
      if (width_h == 4 && w_off < 7)
        return static_cast<uint16_t>(SubReg_subreg_01 + w_off);
      if (width_h == 6 && w_off < 5)
        return static_cast<uint16_t>(SubReg_subreg_012 + w_off);
      if (width_h == 8 && w_off < 5)
        return static_cast<uint16_t>(SubReg_subreg_0123 + w_off);
      if (width_h == 10 && w_off < 4)
        return static_cast<uint16_t>(SubReg_subreg_01234 + w_off);
      if (width_h == 12 && w_off < 3)
        return static_cast<uint16_t>(SubReg_subreg_012345 + w_off);
      if (width_h == 14 && w_off < 2)
        return static_cast<uint16_t>(SubReg_subreg_0123456 + w_off);
      return 0;
    };

    auto appendRegDiffList = [&](unsigned init_reg,
                                 const std::vector<MCPhysReg> &targets) -> uint32_t {
      if (targets.empty()) return 0;
      uint32_t off = static_cast<uint32_t>(diff_lists.size());
      uint16_t cur = static_cast<uint16_t>(init_reg);
      for (MCPhysReg t : targets) {
        uint16_t d = static_cast<uint16_t>(t - cur);
        diff_lists.push_back(d);
        cur = t;
      }
      diff_lists.push_back(0);
      return off;
    };

    std::vector<std::vector<MCPhysReg>> super_lists(reg_descs.size());
    for (const auto &parent : gp_spans) {
      std::vector<MCPhysReg> subs;
      std::vector<uint16_t> sidxs;
      for (const auto &child : gp_spans) {
        if (!child.is_standard) continue;
        if (child.width_h >= parent.width_h) continue;
        if (child.start_h < parent.start_h) continue;
        if (child.start_h + child.width_h > parent.start_h + parent.width_h) continue;
        uint16_t sidx = lookupSubRegIdxForSpan(child.start_h - parent.start_h, child.width_h);
        if (sidx == 0) continue;
        subs.push_back(static_cast<MCPhysReg>(child.reg_id));
        sidxs.push_back(sidx);
        super_lists[child.reg_id].push_back(static_cast<MCPhysReg>(parent.reg_id));
      }
      if (!subs.empty()) {
        reg_descs[parent.reg_id].SubRegs = appendRegDiffList(parent.reg_id, subs);
        uint32_t si_off = static_cast<uint32_t>(sub_reg_indices.size());
        for (uint16_t sidx : sidxs) sub_reg_indices.push_back(sidx);
        sub_reg_indices.push_back(0);
        reg_descs[parent.reg_id].SubRegIndices = si_off;
      }
    }
    // Sort each SuperRegs list to match libGLES_mali.so ValhallRegDiffLists:
    // 32-bit R regs first, then ascending (end_h, width_h). This ensures
    // LivePhysRegs::removeReg (SparseSet swap-with-back) matches LLVM TableGen order.
    std::unordered_map<unsigned, std::pair<unsigned, unsigned>> span_by_id;
    span_by_id.reserve(gp_spans.size());
    for (const auto &sp : gp_spans) {
      span_by_id[sp.reg_id] = {sp.start_h, sp.width_h};
    }
    for (const auto &sp : gp_spans) {
      auto &supers = super_lists[sp.reg_id];
      if (!supers.empty()) {
        // Exact TableGen ValhallRegDiffLists SuperRegs order (verified 436/436 vs
        // libGLES_mali.so 0x51a418): R32 first, then registers within the initial
        // O0 span (end_h <= 16) ordered by (width_h, start_h), then remaining
        // super-registers ordered by (end_h, width_h, start_h).
        std::sort(supers.begin(), supers.end(), [&](MCPhysReg a, MCPhysReg b) {
          auto sa = span_by_id[a];
          auto sb = span_by_id[b];
          bool a_r32 = (sa.second == 2);
          bool b_r32 = (sb.second == 2);
          if (a_r32 != b_r32) return a_r32;
          unsigned end_a = sa.first + sa.second;
          unsigned end_b = sb.first + sb.second;
          bool a_lo = (end_a <= 16);
          bool b_lo = (end_b <= 16);
          if (a_lo != b_lo) return a_lo;
          if (a_lo) {
            if (sa.second != sb.second) return sa.second < sb.second;
            if (sa.first != sb.first) return sa.first < sb.first;
            return a < b;
          }
          if (end_a != end_b) return end_a < end_b;
          if (sa.second != sb.second) return sa.second < sb.second;
          if (sa.first != sb.first) return sa.first < sb.first;
          return a < b;
        });
        reg_descs[sp.reg_id].SuperRegs = appendRegDiffList(sp.reg_id, supers);
      }
    }

    // 8) Reserved uniform & special physical registers (weight 0, empty PSet)
    first_reserved_reg = static_cast<unsigned>(reg_descs.size());
    first_reserved_unit = static_cast<unsigned>(reg_unit_roots.size());

    auto addReservedLeaf = [&](const std::string &name) -> unsigned {
      unsigned unit = static_cast<unsigned>(reg_unit_roots.size());
      unsigned r = addPhysReg(name, {unit}, false);
      reg_unit_roots.push_back({static_cast<MCPhysReg>(r), 0});
      return r;
    };

    auto setSubSuper = [&](unsigned parent,
                           const std::vector<MCPhysReg> &subs,
                           const std::vector<uint16_t> &sidxs) {
      reg_descs[parent].SubRegs = appendRegDiffList(parent, subs);
      uint32_t si_off = static_cast<uint32_t>(sub_reg_indices.size());
      for (uint16_t sidx : sidxs) sub_reg_indices.push_back(sidx);
      sub_reg_indices.push_back(0);
      reg_descs[parent].SubRegIndices = si_off;
    };

    // Uniform register hierarchy matching libGLES_mali.so ValhallRegDesc (0x51a418):
    //   UH0..UH255 (leaf 16-bit), UR0..UR127 (SubRegs=[UH2i, UH2i+1]),
    //   UD0..UD63 (SubRegs=[UH4i..UH4i+3, UR2i, UR2i+1]).
    // Exact SubRegs/SuperRegs counts are required so LivePhysRegs::addUses /
    // SparseSet swap-with-back in BranchFolderPass matches Oracle liveins order.
    std::vector<unsigned> uh_ids(256), uh_units(256);
    for (unsigned i = 0; i < 256; ++i) {
      uh_units[i] = static_cast<unsigned>(reg_unit_roots.size());
      uh_ids[i] = addReservedLeaf("uh" + std::to_string(i));
    }
    std::vector<unsigned> ur_ids(128);
    for (unsigned i = 0; i < 128; ++i) {
      ur_ids[i] = addPhysReg("ur" + std::to_string(i),
                             {uh_units[2 * i], uh_units[2 * i + 1]}, false);
      setSubSuper(ur_ids[i],
                  {static_cast<MCPhysReg>(uh_ids[2 * i]),
                   static_cast<MCPhysReg>(uh_ids[2 * i + 1])},
                  {SubReg_halfreg_0, static_cast<uint16_t>(SubReg_halfreg_0 + 1)});
    }
    std::vector<unsigned> ud_ids(64);
    for (unsigned i = 0; i < 64; ++i) {
      ud_ids[i] = addPhysReg("ud" + std::to_string(i),
                             {uh_units[4 * i], uh_units[4 * i + 1],
                              uh_units[4 * i + 2], uh_units[4 * i + 3]}, false);
      setSubSuper(ud_ids[i],
                  {static_cast<MCPhysReg>(uh_ids[4 * i]),
                   static_cast<MCPhysReg>(uh_ids[4 * i + 1]),
                   static_cast<MCPhysReg>(uh_ids[4 * i + 2]),
                   static_cast<MCPhysReg>(uh_ids[4 * i + 3]),
                   static_cast<MCPhysReg>(ur_ids[2 * i]),
                   static_cast<MCPhysReg>(ur_ids[2 * i + 1])},
                  {SubReg_halfreg_0, static_cast<uint16_t>(SubReg_halfreg_0 + 1),
                   static_cast<uint16_t>(SubReg_halfreg_0 + 2), static_cast<uint16_t>(SubReg_halfreg_0 + 3),
                   SubReg_subreg_0, static_cast<uint16_t>(SubReg_subreg_0 + 1)});
      reg_descs[ur_ids[2 * i]].SuperRegs =
          appendRegDiffList(ur_ids[2 * i], {static_cast<MCPhysReg>(ud_ids[i])});
      reg_descs[ur_ids[2 * i + 1]].SuperRegs =
          appendRegDiffList(ur_ids[2 * i + 1], {static_cast<MCPhysReg>(ud_ids[i])});
      for (unsigned k = 0; k < 4; ++k) {
        reg_descs[uh_ids[4 * i + k]].SuperRegs =
            appendRegDiffList(uh_ids[4 * i + k],
                              {static_cast<MCPhysReg>(ur_ids[2 * i + (k >> 1)]),
                               static_cast<MCPhysReg>(ud_ids[i])});
      }
    }
    for (unsigned i = 0; i < 32; ++i) addReservedLeaf("uq" + std::to_string(i));

    // 64-bit special registers with H0..H3 and W0..W1 sub-registers
    // (matching libGLES_mali.so ValhallRegDesc 0x51a418).
    auto addSpecial64 = [&](const std::string &base) {
      unsigned hu[4], hr[4];
      for (unsigned k = 0; k < 4; ++k) {
        hu[k] = static_cast<unsigned>(reg_unit_roots.size());
        hr[k] = addReservedLeaf(base + "h" + std::to_string(k));
      }
      unsigned w0 = addPhysReg(base + "w0", {hu[0], hu[1]}, false);
      unsigned w1 = addPhysReg(base + "w1", {hu[2], hu[3]}, false);
      unsigned full = addPhysReg(base, {hu[0], hu[1], hu[2], hu[3]}, false);
      setSubSuper(w0, {static_cast<MCPhysReg>(hr[0]), static_cast<MCPhysReg>(hr[1])},
                  {SubReg_halfreg_0, static_cast<uint16_t>(SubReg_halfreg_0 + 1)});
      setSubSuper(w1, {static_cast<MCPhysReg>(hr[2]), static_cast<MCPhysReg>(hr[3])},
                  {SubReg_halfreg_0, static_cast<uint16_t>(SubReg_halfreg_0 + 1)});
      setSubSuper(full,
                  {static_cast<MCPhysReg>(hr[0]), static_cast<MCPhysReg>(hr[1]),
                   static_cast<MCPhysReg>(hr[2]), static_cast<MCPhysReg>(hr[3]),
                   static_cast<MCPhysReg>(w0), static_cast<MCPhysReg>(w1)},
                  {SubReg_halfreg_0, static_cast<uint16_t>(SubReg_halfreg_0 + 1),
                   static_cast<uint16_t>(SubReg_halfreg_0 + 2), static_cast<uint16_t>(SubReg_halfreg_0 + 3),
                   SubReg_subreg_0, static_cast<uint16_t>(SubReg_subreg_0 + 1)});
      reg_descs[w0].SuperRegs = appendRegDiffList(w0, {static_cast<MCPhysReg>(full)});
      reg_descs[w1].SuperRegs = appendRegDiffList(w1, {static_cast<MCPhysReg>(full)});
      for (unsigned k = 0; k < 4; ++k) {
        reg_descs[hr[k]].SuperRegs =
            appendRegDiffList(hr[k], {static_cast<MCPhysReg>(k < 2 ? w0 : w1),
                                      static_cast<MCPhysReg>(full)});
      }
    };

    addSpecial64("threadlocalpointer");
    addSpecial64("workgrouplocalpointer");
    addReservedLeaf("wls_base");
    addSpecial64("pc");
    addReservedLeaf("fau_zero");
    for (unsigned i = 0; i < 16; ++i) {
      addSpecial64("blenddescriptor" + std::to_string(i));
    }
    // Mutable reserved physregs (NOT constant: must preserve RAW/WAR/WAW DAG edges,
    // e.g. VARYING_MODE_UPDATE -> LD_VAR_* via $hiddenreg!)
    {
      unsigned u0 = static_cast<unsigned>(reg_unit_roots.size());
      unsigned h0 = addReservedLeaf("haux0");
      unsigned u1 = static_cast<unsigned>(reg_unit_roots.size());
      unsigned h1 = addReservedLeaf("haux1");
      hidden_frame_reg = addPhysReg("hiddenreg", {u0, u1}, false);
      setSubSuper(hidden_frame_reg,
                  {static_cast<MCPhysReg>(h0), static_cast<MCPhysReg>(h1)},
                  {SubReg_halfreg_0, static_cast<uint16_t>(SubReg_halfreg_0 + 1)});
      reg_descs[h0].SuperRegs =
          appendRegDiffList(h0, {static_cast<MCPhysReg>(hidden_frame_reg)});
      reg_descs[h1].SuperRegs =
          appendRegDiffList(h1, {static_cast<MCPhysReg>(hidden_frame_reg)});
    }
    addSpecial64("sample");
    addSpecial64("atestdatum");

    total_regs = static_cast<unsigned>(reg_descs.size());
    is_mid_bank.assign(total_regs, 0);
    for (uint16_t r : mid_bank_regs) {
      if (r < total_regs) is_mid_bank[r] = 1;
    }
    is_even_quad.assign(total_regs, 0);
    for (const auto &sp : gp_spans) {
      if (sp.width_h == 8 && ((sp.start_h / 4u) & 1u) == 0 && sp.reg_id < total_regs) {
        is_even_quad[sp.reg_id] = 1;
      }
    }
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
    static const char *const kHPNames[4] = {
      "halfreg_012", "halfreg_456", "halfreg_8910", "halfreg_121314"
    };
    for (unsigned i = 0; i < 4; ++i)  regSub(SubReg_hp0 + i, kHPNames[i], 4 * i, 3);
    static const char *const kSub5Names[4] = {
      "subreg_01234", "subreg_12345", "subreg_23456", "subreg_34567"
    };
    static const char *const kSub6Names[3] = {
      "subreg_012345", "subreg_123456", "subreg_234567"
    };
    static const char *const kSub7Names[2] = {
      "subreg_0123456", "subreg_1234567"
    };
    for (unsigned i = 0; i < 4; ++i)  regSub(SubReg_subreg_01234 + i, kSub5Names[i], 2 * i, 10);
    for (unsigned i = 0; i < 3; ++i)  regSub(SubReg_subreg_012345 + i, kSub6Names[i], 2 * i, 12);
    for (unsigned i = 0; i < 2; ++i)  regSub(SubReg_subreg_0123456 + i, kSub7Names[i], 2 * i, 14);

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
      {RC_gp16regs,       "gp16regs",        1,  16},
      {RC_gp16loregs,     "gp16loregs",      1,  16},
      {RC_gp16hiregs,     "gp16hiregs",      1,  16},
      {RC_gp16even32regs, "gp16even32regs",  1,  16},
      {RC_gpregs,         "gpregs",          2,  32},
      {RC_gploregs,       "gploregs",        2,  32},
      {RC_gphiregs,       "gphiregs",        2,  32},
      {RC_gp48regs,       "gp48regs",        3,  48},
      {RC_gp64regs,       "gp64regs",        4,  64},
      {RC_gp96regs,       "gp96regs",        6,  96},
      {RC_gp128regs,      "gp128regs",       8, 128},
      {RC_gp160regs,      "gp160regs",      10, 160},
      {RC_gp192regs,      "gp192regs",      12, 192},
      {RC_gp224regs,      "gp224regs",      14, 224},
      {RC_gp256regs,      "gp256regs",      16, 256},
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
          /*CopyCost=*/static_cast<int8_t>((sp.bits + 31u) / 32u),
          /*Allocatable=*/true,
      });

      uint32_t self_mask = (1u << i);
      if (i == RC_gp16regs) {
        self_mask |= (1u << RC_gp16loregs) | (1u << RC_gp16hiregs) |
                     (1u << RC_gp16even32regs);
      } else if (i == RC_gpregs) {
        self_mask |= (1u << RC_gploregs) | (1u << RC_gphiregs);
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
        if (i == RC_gp16even32regs) {
          // Even-32-bit halfregs: halfreg_0/1 of gploregs, or halfreg_{4k,4k+1} of any >=64-bit tuple.
          if ((sh & 2u) == 0) {
            if (sh < 2) super_mask |= (1u << RC_gploregs);
            for (unsigned j = 0; j < RC_COUNT; ++j) {
              if (kSpecs[j].halfregs >= 4 && sh + w <= kSpecs[j].halfregs)
                super_mask |= (1u << j);
            }
          }
        } else if (i == RC_gploregs) {
          // Even 32-bit regs: subreg_0, subreg_2, subreg_4, subreg_6 (sh % 4 == 0) of any >=64-bit tuple.
          if ((sh & 3u) == 0) {
            for (unsigned j = 0; j < RC_COUNT; ++j) {
              if (kSpecs[j].halfregs >= 4 && sh + w <= kSpecs[j].halfregs)
                super_mask |= (1u << j);
            }
          }
        } else if (i == RC_gphiregs) {
          // Odd 32-bit regs: subreg_1, subreg_3, subreg_5, subreg_7 (sh % 4 == 2) of any >=64-bit tuple.
          if ((sh & 3u) == 2) {
            for (unsigned j = 0; j < RC_COUNT; ++j) {
              if (kSpecs[j].halfregs >= 4 && sh + w <= kSpecs[j].halfregs)
                super_mask |= (1u << j);
            }
          }
        } else {
          for (unsigned j = 0; j < RC_COUNT; ++j) {
            if (j == RC_gploregs || j == RC_gphiregs) {
              // gploregs/gphiregs are super-classes of gp16regs/gp16lo/gp16hi via halfreg_0/1
              if (sp.halfregs == 1 && sh < 2) super_mask |= (1u << j);
              continue;
            }
            if (kSpecs[j].halfregs > sp.halfregs &&
                sh + w <= kSpecs[j].halfregs) {
              super_mask |= (1u << j);
            }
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
          /*AllocationPriority=*/static_cast<uint8_t>(
              enable_alloc_prio
                  ? (sp.bits <= 16 ? 1u : sp.bits <= 32 ? 2u : sp.bits <= 48 ? 3u : (2u + sp.bits / 32u))
                  : 0u),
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
      // TargetRegisterInfo::getSpillAlign() divides SpillAlignment by 8 (it is stored in bits).
      // Verified against oracle StackSlotColoring: 16b->2B, 32b->4B, 64b->8B, >=96b->16B (128b).
      unsigned spill_align_bits =
          (sp.bits <= 16) ? 16u : (sp.bits <= 32) ? 32u : (sp.bits <= 64) ? 64u : 128u;
      rc_infos[i] = {sp.bits, sp.bits, spill_align_bits, vts};
      rc_weights[i] = {sp.halfregs, kNumGP16Units};
      name_to_rc[sp.name] = &target_classes[i];
    }
    rc_super_classes[RC_gp16loregs][0] = rc_ptrs[RC_gp16regs];
    rc_super_classes[RC_gp16hiregs][0] = rc_ptrs[RC_gp16regs];
    rc_super_classes[RC_gp16even32regs][0] = rc_ptrs[RC_gp16regs];
    rc_super_classes[RC_gploregs][0] = rc_ptrs[RC_gpregs];
    rc_super_classes[RC_gphiregs][0] = rc_ptrs[RC_gpregs];

    // Alias for legacy gp32regs spelling
    name_to_rc["gp32regs"] = rc_ptrs[RC_gpregs];
  }
};

const int ValhallRegTables::kPSetGP16[2] = {0, -1};
const int ValhallRegTables::kPSetEmpty[1] = {-1};

const ValhallRegTables &getRegTables(bool enable_alloc_prio = false) {
  static const ValhallRegTables tables_no_prio(false);
  static const ValhallRegTables tables_with_prio(true);
  return enable_alloc_prio ? tables_with_prio : tables_no_prio;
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

ValhallRegisterInfo::ValhallRegisterInfo(unsigned rp_limit, bool enable_alloc_prio, bool reserve_mid_bank)
    : TargetRegisterInfo(&getRegTables(enable_alloc_prio).tri_desc,
                         getRegTables(enable_alloc_prio).rc_ptrs.data(),
                         getRegTables(enable_alloc_prio).rc_ptrs.data() + RC_COUNT,
                         getRegTables(enable_alloc_prio).sri_names.data(),
                         getRegTables(enable_alloc_prio).sri_lane_masks.data(),
                         LaneBitmask(0xFFFFULL),
                         getRegTables(enable_alloc_prio).rc_infos.data(),
                         /*Mode=*/0),
      rp_limit_(rp_limit ? rp_limit : 128),
      enable_alloc_prio_(enable_alloc_prio),
      reserve_mid_bank_(reserve_mid_bank) {
  const auto &T = getRegTables(enable_alloc_prio_);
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
  const auto &m = getRegTables(enable_alloc_prio_).name_to_rc;
  auto it = m.find(name);
  return (it != m.end()) ? it->second : nullptr;
}

unsigned ValhallRegisterInfo::lookupSubReg(const char *name) const {
  if (!name || name[0] == '\0') return NoSubReg;
  const auto &m = getRegTables(enable_alloc_prio_).name_to_subreg;
  auto it = m.find(name);
  return (it != m.end()) ? it->second : ~0u;
}

MCRegister ValhallRegisterInfo::lookupPhysReg(const char *name) const {
  if (!name || name[0] == '\0') return MCRegister();
  const auto &m = getRegTables(enable_alloc_prio_).name_to_physreg;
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
  return getRegTables(enable_alloc_prio_).sri_names[Idx - 1];
}

const TargetRegisterClass *
ValhallRegisterInfo::getRegClassForSubReg(unsigned Idx) const {
  if (Idx == NoSubReg || Idx >= SubReg_COUNT) return nullptr;
  const auto &T = getRegTables(enable_alloc_prio_);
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
  const auto &T = getRegTables(enable_alloc_prio_);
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
  static std::vector<uint32_t> mask((getRegTables(enable_alloc_prio_).total_regs + 31) / 32, 0);
  return mask.data();
}

ArrayRef<const uint32_t *> ValhallRegisterInfo::getRegMasks() const {
  return None;
}

ArrayRef<const char *> ValhallRegisterInfo::getRegMaskNames() const {
  return None;
}

unsigned ValhallRegisterInfo::getNumRegsToCoverRegFile(
    const TargetRegisterClass *RC) const {
  if (!RC) return 0;
  unsigned n = RC->getNumRegs();
  // Mali 0x1ff2680: gp128regs returns (RegsSize >> 1) + 1 = 16; all others
  // return static MC->RegsSize (never shrunk in 32-reg mode).
  if (RC->getID() == RC_gp128regs) {
    return (n >> 1) + 1u;
  }
  return n;
}

bool ValhallRegisterInfo::isMidBankReg(MCRegister PhysReg) const {
  const auto &T = getRegTables(enable_alloc_prio_);
  unsigned id = PhysReg.id();
  return id < T.is_mid_bank.size() && T.is_mid_bank[id] != 0;
}

bool ValhallRegisterInfo::isEvenQuadReg(MCRegister PhysReg) const {
  const auto &T = getRegTables(enable_alloc_prio_);
  unsigned id = PhysReg.id();
  return id < T.is_even_quad.size() && T.is_even_quad[id] != 0;
}

BitVector ValhallRegisterInfo::getReservedRegs(const MachineFunction &) const {
  const auto &T = getRegTables(enable_alloc_prio_);
  BitVector reserved(T.total_regs, false);
  for (unsigned r = T.first_reserved_reg; r < T.total_regs; ++r) {
    reserved.set(r);
  }
  // 32-reg mode (ValhallRegisterInfo::getReservedRegs @ 0x1ff1810): reserve Bank 2 ($r16..$r47).
  if (reserve_mid_bank_) {
    for (uint16_t r : T.mid_bank_regs) {
      reserved.set(r);
    }
  }
  return reserved;
}

bool ValhallRegisterInfo::isConstantPhysReg(MCRegister PhysReg) const {
  const auto &T = getRegTables(enable_alloc_prio_);
  return PhysReg.id() >= T.first_reserved_reg && PhysReg.id() < T.hidden_frame_reg;
}

const RegClassWeight &
ValhallRegisterInfo::getRegClassWeight(const TargetRegisterClass *RC) const {
  return getRegTables(enable_alloc_prio_).rc_weights[RC->getID()];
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
  return Register(getRegTables(enable_alloc_prio_).hidden_frame_reg);
}

void ValhallRegisterInfo::eliminateFrameIndex(MachineBasicBlock::iterator II,
                                              int SPAdj, unsigned FIOperandNum,
                                              RegScavenger *) const {
  MachineInstr &MI = *II;
  const MachineFunction &MF = *MI.getParent()->getParent();
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  int FI = MI.getOperand(FIOperandNum).getIndex();
  int64_t Offset = MFI.getObjectOffset(FI) + SPAdj;
  MCRegister BaseReg = lookupPhysReg("threadlocalpointer");
  MI.getOperand(FIOperandNum).ChangeToRegister(BaseReg, /*isDef=*/false);
  if (FIOperandNum + 2 < MI.getNumOperands() &&
      MI.getOperand(FIOperandNum + 2).isImm()) {
    MI.getOperand(FIOperandNum + 2)
        .setImm(MI.getOperand(FIOperandNum + 2).getImm() + Offset);
  } else if (FIOperandNum + 1 < MI.getNumOperands() &&
             MI.getOperand(FIOperandNum + 1).isImm()) {
    MI.getOperand(FIOperandNum + 1)
        .setImm(MI.getOperand(FIOperandNum + 1).getImm() + Offset);
  }
}

LaneBitmask ValhallRegisterInfo::composeSubRegIndexLaneMaskImpl(
    unsigned IdxA, LaneBitmask Mask) const {
  if (IdxA == NoSubReg || IdxA >= SubReg_COUNT) return Mask;
  const auto &T = getRegTables(enable_alloc_prio_);
  unsigned shift = T.sri_shifts[IdxA];
  LaneBitmask sub_mask = T.sri_lane_masks[IdxA];
  return LaneBitmask(Mask.getAsInteger() << shift) & sub_mask;
}

LaneBitmask ValhallRegisterInfo::reverseComposeSubRegIndexLaneMaskImpl(
    unsigned IdxA, LaneBitmask Mask) const {
  if (IdxA == NoSubReg || IdxA >= SubReg_COUNT) return Mask;
  const auto &T = getRegTables(enable_alloc_prio_);
  unsigned shift = T.sri_shifts[IdxA];
  LaneBitmask sub_mask = T.sri_lane_masks[IdxA];
  return LaneBitmask((Mask & sub_mask).getAsInteger() >> shift);
}

unsigned ValhallRegisterInfo::composeSubRegIndicesImpl(unsigned IdxA,
                                                       unsigned IdxB) const {
  if (IdxA == NoSubReg) return IdxB;
  if (IdxB == NoSubReg) return IdxA;
  if (IdxA >= SubReg_COUNT || IdxB >= SubReg_COUNT) return NoSubReg;
  const auto &T = getRegTables(enable_alloc_prio_);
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
  unsigned id = RC->getID();
  // Keep gp16 sub-classes (gp16loregs / gp16hiregs / gp16even32regs) intact:
  // non-generic Valhall MCInstrDescs are variadic with OpInfo only for defs,
  // so widening here would drop hardware hi/lo half-reg constraints on use
  // operands (e.g. LD_VAR_IMM_W_XHXX_*, BLEND_FRAG_TERM_XXXH_*) during
  // SplitKit/InlineSpiller recomputeRegClass().
  if (id == RC_gp16loregs || id == RC_gp16hiregs || id == RC_gp16even32regs) {
    return RC;
  }
  if (id == RC_gploregs || id == RC_gphiregs) {
    return getRegTables(enable_alloc_prio_).rc_ptrs[RC_gpregs];
  }
  return RC;
}

const TargetRegisterClass *
ValhallRegisterInfo::getSubClassWithSubReg(const TargetRegisterClass *RC,
                                           unsigned Idx) const {
  if (!RC || Idx == NoSubReg) return RC;
  if (Idx >= SubReg_COUNT) return nullptr;
  const auto &T = getRegTables(enable_alloc_prio_);
  // Multi-word subregisters (>32-bit, i.e. width_h > 2) only exist at even
  // 32-bit word offsets (shift_h % 4 == 0) because all Valhall multi-word
  // physical tuples ($d, $p, $q, ...) are 64-bit-pair aligned. Rejecting
  // odd-word multi-word indices (subreg_12, subreg_34, subreg_123, ...) forces
  // SplitKit/getCoveringSubRegIndexes to decompose them into legal 32-bit
  // subreg COPY bundles (matching libGLES_mali.so).
  if (T.sri_widths[Idx] > 2 && (T.sri_shifts[Idx] & 3u) != 0) return nullptr;
  LaneBitmask needed = T.sri_lane_masks[Idx];
  if ((RC->LaneMask & needed) == needed) return RC;
  return nullptr;
}

const TargetRegisterClass *
ValhallRegisterInfo::getCommonSubClass(const TargetRegisterClass *A,
                                       const TargetRegisterClass *B) const {
  if (!A || !B) return nullptr;
  if (A == B) return A;
  unsigned a = A->getID(), b = B->getID();
  if (a == RC_gp16regs &&
      (b == RC_gp16loregs || b == RC_gp16hiregs || b == RC_gp16even32regs))
    return B;
  if (b == RC_gp16regs &&
      (a == RC_gp16loregs || a == RC_gp16hiregs || a == RC_gp16even32regs))
    return A;
  if (a == RC_gpregs && (b == RC_gploregs || b == RC_gphiregs))
    return B;
  if (b == RC_gpregs && (a == RC_gploregs || a == RC_gphiregs))
    return A;
  return nullptr;
}

// ============================================================================
// ValhallInstrInfo
// ============================================================================

ValhallInstrInfo::ValhallInstrInfo() : TargetInstrInfo() {}

void ValhallInstrInfo::populatePostRAOperandRegClasses(
    const MachineFunction &MF, const ValhallRegisterInfo *TRI) {
  // For post-RA passes (e.g., MachineCopyPropagation::forwardUses @ 0x278e710),
  // MachineInstr::getRegClassConstraint(OpIdx, TII, TRI) returns nullptr when
  // OpIdx >= Desc.NumOperands or OpInfo[OpIdx].RegClass < 0, blocking copy
  // forwarding into variadic Valhall instructions. Populate per-opcode
  // MCOperandInfo::RegClass from the observed physical register operands.
  std::unordered_map<unsigned, std::vector<int16_t>> op_rcs;
  for (const MachineBasicBlock &MBB : MF) {
    for (const MachineInstr &MI : MBB) {
      unsigned opc = MI.getOpcode();
      if (opc < TargetOpcode::GENERIC_OP_END || opc >= desc_table_.size()) continue;
      unsigned n_exp = MI.getNumExplicitOperands();
      auto &vec = op_rcs[opc];
      if (vec.size() < n_exp) vec.resize(n_exp, -1);
      for (unsigned oi = 0; oi < n_exp; ++oi) {
        const MachineOperand &MO = MI.getOperand(oi);
        if (!MO.isReg() || !MO.getReg().isPhysical()) continue;
        const TargetRegisterClass *RC = TRI->getMinimalRegClassForPhysReg(MO.getReg());
        if (!RC) continue;
        int16_t rcid = static_cast<int16_t>(RC->getID());
        if (vec[oi] == -1) {
          vec[oi] = rcid;
        } else if (vec[oi] != rcid) {
          const TargetRegisterClass *prev = TRI->getRegClass(static_cast<unsigned>(vec[oi]));
          if (TRI->getRegSizeInBits(*prev) == TRI->getRegSizeInBits(*RC)) {
            if (TRI->getRegSizeInBits(*RC) == 16) vec[oi] = RC_gp16regs;
            else if (TRI->getRegSizeInBits(*RC) == 32) vec[oi] = RC_gpregs;
          }
        }
      }
    }
  }
  if (op_rcs.empty()) return;
  size_t extra = 0;
  for (const auto &kv : op_rcs) extra += kv.second.size();
  std::vector<intptr_t> old_offsets(desc_table_.size(), -1);
  const MCOperandInfo *old_base = op_info_pool_.data();
  for (size_t i = 0; i < desc_table_.size(); ++i) {
    if (desc_table_[i].OpInfo) {
      old_offsets[i] = desc_table_[i].OpInfo - old_base;
    }
  }
  size_t cursor = op_info_pool_.size();
  op_info_pool_.resize(cursor + extra);
  const MCOperandInfo *new_base = op_info_pool_.data();
  for (size_t i = 0; i < desc_table_.size(); ++i) {
    if (old_offsets[i] >= 0) {
      desc_table_[i].OpInfo = new_base + old_offsets[i];
    }
  }
  for (const auto &kv : op_rcs) {
    unsigned opc = kv.first;
    const auto &rcs = kv.second;
    MCInstrDesc &d = desc_table_[opc];
    MCOperandInfo *dst = &op_info_pool_[cursor];
    for (size_t k = 0; k < rcs.size(); ++k) {
      dst[k].RegClass = rcs[k];
      dst[k].Flags = 0;
      dst[k].OperandType = (rcs[k] >= 0) ? MCOI::OPERAND_REGISTER : MCOI::OPERAND_UNKNOWN;
      dst[k].Constraints = 0;
    }
    d.OpInfo = dst;
    d.NumOperands = static_cast<unsigned short>(rcs.size());
    cursor += rcs.size();
  }
  InitMCInstrInfo(desc_table_.data(), nullptr, nullptr, nullptr, nullptr,
                  static_cast<unsigned>(desc_table_.size()));
}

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
    bool cur16 = (cur == RC_gp16regs || cur == RC_gp16loregs ||
                  cur == RC_gp16hiregs || cur == RC_gp16even32regs);
    bool new16 = (rc_id == RC_gp16regs || rc_id == RC_gp16loregs ||
                  rc_id == RC_gp16hiregs || rc_id == RC_gp16even32regs);
    bool cur32 = (cur == RC_gpregs || cur == RC_gploregs || cur == RC_gphiregs);
    bool new32 = (rc_id == RC_gpregs || rc_id == RC_gploregs || rc_id == RC_gphiregs);
    if (cur16 && new16) {
      oi[0].RegClass = RC_gp16regs;
    } else if (cur32 && new32) {
      oi[0].RegClass = RC_gpregs;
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
      // Grounded in libGLES_mali.so ValhallInsts @ 0x300fd18:
      // SchedClass 1 ({0,0,0,0,0}, NumMicroOps=0) applies to IMM_SEQUENCE_i96/i128,
      // ALLOCATE_FAU_i32/i64, C_CALL_*, and non-call/jump PSEUDO_* instructions.
      unsigned sc = 2;
      if (src.name) {
        llvm::StringRef nm(src.name);
        if (nm.startswith("IMM_SEQUENCE_") || nm.startswith("ALLOCATE_FAU_") ||
            nm.startswith("C_CALL_") ||
            (nm.startswith("PSEUDO_") && !nm.startswith("PSEUDO_CALL") &&
             !nm.startswith("PSEUDO_JUMP") && nm != "PSEUDO_RET")) {
          sc = 1;
        }
      }
      d.SchedClass = static_cast<unsigned short>(sc);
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

  // Ensure standard Valhall spill load/store opcodes exist for RAGreedy/InlineSpiller.
  spill_load_by_bytes_.clear();
  spill_store_by_bytes_.clear();
  spill_load_op_to_bytes_.clear();
  spill_store_op_to_bytes_.clear();

  std::unordered_map<std::string, unsigned> name_to_op;
  for (const auto &kv : meta_) {
    if (!kv.second.name.empty()) name_to_op[kv.second.name] = kv.first;
  }
  struct SpillSpec { unsigned bytes; const char *ld; const char *st; };
  static const SpillSpec kSpillSpecs[] = {
      {2,  "LOAD_HXX_i16",  "STORE_HXX_i16"},
      {4,  "LOAD_i32",  "STORE_i32"},
      {6,  "LOAD_i48",  "STORE_i48"},
      {8,  "LOAD_i64",  "STORE_i64"},
      {12, "LOAD_i96",  "STORE_i96"},
      {16, "LOAD_i128", "STORE_i128"},
      {20, "PSEUDO_LOAD_i160", "PSEUDO_STORE_i160"},
      {24, "PSEUDO_LOAD_i192", "PSEUDO_STORE_i192"},
      {28, "PSEUDO_LOAD_i224", "PSEUDO_STORE_i224"},
      {32, "PSEUDO_LOAD_i256", "PSEUDO_STORE_i256"},
  };
  auto ensureSpillOp = [&](const char *opname, bool is_load) -> unsigned {
    auto it = name_to_op.find(opname);
    if (it != name_to_op.end()) return it->second;
    unsigned llvm_op = static_cast<unsigned>(desc_table_.size());
    MCInstrDesc d{};
    d.Opcode = static_cast<unsigned short>(llvm_op);
    d.SchedClass = 2;
    d.NumDefs = is_load ? 1 : 0;
    d.NumOperands = is_load ? 1 : 0;
    d.OpInfo = is_load ? &op_info_pool_[0] : nullptr;
    d.Flags = (1ULL << MCID::Variadic) |
              (is_load ? (1ULL << MCID::MayLoad) : (1ULL << MCID::MayStore));
    desc_table_.push_back(d);
    meta_[llvm_op] = ValhallOpcodeMeta{
        std::string(opname),
        is_load ? PYLLVM_OPF_MAY_LOAD : PYLLVM_OPF_MAY_STORE,
        5,
    };
    name_to_op[opname] = llvm_op;
    return llvm_op;
  };
  for (const auto &sp : kSpillSpecs) {
    unsigned lop = ensureSpillOp(sp.ld, true);
    unsigned sop = ensureSpillOp(sp.st, false);
    spill_load_by_bytes_[sp.bytes] = lop;
    spill_store_by_bytes_[sp.bytes] = sop;
    spill_load_op_to_bytes_[lop] = sp.bytes;
    spill_store_op_to_bytes_[sop] = sp.bytes;
  }

  // Ensure Valhall branch opcodes exist so analyzeBranch/insertBranch can emit
  // JUMP_LOCAL / BRANCH / BRANCH_HX even if not present in the input shader.
  auto ensureBranchOp = [&](const char *opname, bool is_uncond) -> unsigned {
    auto it = name_to_op.find(opname);
    if (it != name_to_op.end()) return it->second;
    unsigned llvm_op = static_cast<unsigned>(desc_table_.size());
    MCInstrDesc d{};
    d.Opcode = static_cast<unsigned short>(llvm_op);
    d.SchedClass = 2;
    d.NumDefs = 0;
    d.NumOperands = 0;
    d.OpInfo = nullptr;
    uint64_t f = (1ULL << MCID::Variadic) | (1ULL << MCID::Terminator) |
                 (1ULL << MCID::Branch);
    if (is_uncond) f |= (1ULL << MCID::Barrier);
    d.Flags = f;
    desc_table_.push_back(d);
    uint32_t pf = PYLLVM_OPF_TERMINATOR | PYLLVM_OPF_BRANCH |
                  (is_uncond ? static_cast<uint32_t>(PYLLVM_OPF_BARRIER) : 0u);
    meta_[llvm_op] = ValhallOpcodeMeta{std::string(opname), pf, 1};
    name_to_op[opname] = llvm_op;
    return llvm_op;
  };
  jump_local_op_ = ensureBranchOp("JUMP_LOCAL", /*is_uncond=*/true);
  branch_op_     = ensureBranchOp("BRANCH",     /*is_uncond=*/false);
  branch_hx_op_  = ensureBranchOp("BRANCH_HX",  /*is_uncond=*/false);

  // Pre-register MOV_i32 and SWZ_HH_v2i16 for ValhallInstrInfo::copyPhysReg (RE 0x1efb420).
  auto ensureCopyOp = [&](const char *opname) -> unsigned {
    auto it = name_to_op.find(opname);
    if (it != name_to_op.end()) return it->second;
    unsigned llvm_op = static_cast<unsigned>(desc_table_.size());
    MCInstrDesc d{};
    d.Opcode = static_cast<unsigned short>(llvm_op);
    d.SchedClass = 2;
    d.NumDefs = 1;
    d.NumOperands = 1;
    d.OpInfo = &op_info_pool_[0];
    d.Flags = (1ULL << MCID::Variadic);
    desc_table_.push_back(d);
    meta_[llvm_op] = ValhallOpcodeMeta{std::string(opname), 0u, 1};
    name_to_op[opname] = llvm_op;
    return llvm_op;
  };
  mov_i32_op_      = ensureCopyOp("MOV_i32");
  swz_hh_v2i16_op_ = ensureCopyOp("SWZ_HH_v2i16");
  mkvec_xhh_v2i16_op_ = ensureCopyOp("MKVEC_XHH_v2i16");
  iadd_imm_i32_op_ = ensureCopyOp("IADD_IMM_i32");
  mov_imm_i32_op_  = ensureCopyOp("MOV_IMM_i32");
  auto ensureZeroDefOp = [&](const char *opname) -> unsigned {
    auto it = name_to_op.find(opname);
    if (it != name_to_op.end()) return it->second;
    unsigned llvm_op = static_cast<unsigned>(desc_table_.size());
    MCInstrDesc d{};
    d.Opcode = static_cast<unsigned short>(llvm_op);
    d.SchedClass = 2;
    d.NumDefs = 0;
    d.NumOperands = 1;
    d.OpInfo = &op_info_pool_[0];
    d.Flags = (1ULL << MCID::Variadic);
    desc_table_.push_back(d);
    meta_[llvm_op] = ValhallOpcodeMeta{std::string(opname), 0u, 1};
    name_to_op[opname] = llvm_op;
    return llvm_op;
  };
  nop_op_ = ensureZeroDefOp("NOP");

  auto ensureCallOp = [&](const char *opname) -> unsigned {
    auto it = name_to_op.find(opname);
    if (it != name_to_op.end()) return it->second;
    unsigned llvm_op = static_cast<unsigned>(desc_table_.size());
    MCInstrDesc d{};
    d.Opcode = static_cast<unsigned short>(llvm_op);
    d.SchedClass = 2;
    d.NumDefs = 0;
    d.NumOperands = 0;
    d.OpInfo = nullptr;
    d.Flags = (1ULL << MCID::Variadic) | (1ULL << MCID::Call);
    desc_table_.push_back(d);
    meta_[llvm_op] = ValhallOpcodeMeta{std::string(opname), PYLLVM_OPF_CALL, 1};
    name_to_op[opname] = llvm_op;
    return llvm_op;
  };
  call_nostack_op_             = ensureCallOp("CALL_NOSTACK");
  call_nostack_noret_blend_op_ = ensureCallOp("CALL_NOSTACK_NORET_BLEND");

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

namespace {
class ValhallDependencyPseudoSourceValue final : public llvm::PseudoSourceValue {
public:
  explicit ValhallDependencyPseudoSourceValue(const llvm::TargetMachine &TM)
      : llvm::PseudoSourceValue(llvm::PseudoSourceValue::TargetCustom, TM) {}
  bool isConstant(const llvm::MachineFrameInfo *) const override { return false; }
  bool isAliased(const llvm::MachineFrameInfo *) const override { return true; }
  bool mayAlias(const llvm::MachineFrameInfo *) const override { return true; }
  void printCustom(llvm::raw_ostream &O) const override { O << "Dependency"; }
};
} // namespace

const llvm::PseudoSourceValue *
ValhallInstrInfo::getDependencyPSV(const llvm::TargetMachine &TM) const {
  if (!dependency_psv_) {
    dependency_psv_ = std::make_unique<ValhallDependencyPseudoSourceValue>(TM);
  }
  return dependency_psv_.get();
}

bool ValhallInstrInfo::areMemAccessesTriviallyDisjoint(
    const MachineInstr &MIa, const MachineInstr &MIb) const {
  if (!MIa.hasOneMemOperand() || !MIb.hasOneMemOperand()) return false;
  const MachineMemOperand *MMOa = *MIa.memoperands_begin();
  const MachineMemOperand *MMOb = *MIb.memoperands_begin();
  // Grounded in ValhallInstrInfo::areMemAccessesDisjoint (0x1efe010):
  // invariant loads are always disjoint from other accesses.
  if (MMOa->isInvariant() || MMOb->isInvariant()) return true;
  // Distinct non-generic address spaces (e.g. addrspace 1 global vs addrspace 3
  // workgroup/shared) never alias on Valhall.
  auto getAS = [&](const MachineInstr &MI, const MachineMemOperand *MMO) -> unsigned {
    auto it = mi_addrspace_.find(&MI);
    return (it != mi_addrspace_.end()) ? it->second : MMO->getAddrSpace();
  };
  unsigned ASa = getAS(MIa, MMOa);
  unsigned ASb = getAS(MIb, MMOb);
  constexpr unsigned kDependencyAS = 999u;
  if (ASa == kDependencyAS || ASb == kDependencyAS) {
    if (ASa != ASb) {
      const MachineMemOperand *OtherMMO = (ASa == kDependencyAS) ? MMOb : MMOa;
      unsigned OtherAS = (ASa == kDependencyAS) ? ASb : ASa;
      if (OtherAS == 0 ||
          (OtherMMO->getPseudoValue() &&
           llvm::isa<llvm::FixedStackPseudoSourceValue>(OtherMMO->getPseudoValue()))) {
        return false;
      }
      return OtherMMO->isLoad() && !OtherMMO->isStore() && !OtherMMO->isVolatile();
    }
  } else if (ASa != 0 && ASb != 0 && ASa != ASb) {
    return true;
  }
  // Two DISCARD_* instructions (base opcode 0x28, store into Dependency) are
  // commutative; Mali's DiscardPathTracker + checkEarly SubDAGSize orders them
  // without a store-store chain edge.
  const auto *Ma = getOpcodeMeta(MIa.getOpcode());
  const auto *Mb = getOpcodeMeta(MIb.getOpcode());
  if (Ma && Mb && (Ma->flags & PYLLVM_OPF_DISCARD) &&
      (Mb->flags & PYLLVM_OPF_DISCARD) &&
      Ma->name.rfind("DISCARD", 0) == 0 && Mb->name.rfind("DISCARD", 0) == 0) {
    return true;
  }
  const AAMDNodes AAa = MMOa->getAAInfo();
  const AAMDNodes AAb = MMOb->getAAInfo();
  if (AAa.TBAA && AAb.TBAA && AAa.TBAA != AAb.TBAA) return true;

  // Recover BasicAA same-base constant-offset disjointness lost across the
  // synthetic MIR bridge (opaque IR pointers) for same-MBB LOAD_*/STORE_* ops.
  if (MIa.getParent() && MIa.getParent() == MIb.getParent() &&
      MMOa->getSize() != MemoryLocation::UnknownSize &&
      MMOb->getSize() != MemoryLocation::UnknownSize &&
      MMOa->getSize() > 0 && MMOb->getSize() > 0) {
    const MachineBasicBlock *MBB = MIa.getParent();
    auto getBaseOpAndImm = [&](const MachineInstr &MI, Register &BaseReg,
                               int64_t &ImmOff) -> bool {
      const auto *M = getOpcodeMeta(MI.getOpcode());
      if (!M) return false;
      StringRef N(M->name);
      if (N.startswith("LOAD_") && MI.getNumOperands() >= 4 &&
          MI.getOperand(1).isReg() && MI.getOperand(3).isImm()) {
        BaseReg = MI.getOperand(1).getReg();
        ImmOff = MI.getOperand(3).getImm();
        return BaseReg.isPhysical();
      }
      if (N.startswith("STORE_") && MI.getNumOperands() >= 5 &&
          MI.getOperand(2).isReg() && MI.getOperand(4).isImm()) {
        BaseReg = MI.getOperand(2).getReg();
        ImmOff = MI.getOperand(4).getImm();
        return BaseReg.isPhysical();
      }
      return false;
    };

    // Find the defining MI of physical register R scanning backward from Pos.
    auto findDefBefore = [&](MachineBasicBlock::const_iterator Pos,
                             Register R) -> const MachineInstr * {
      const TargetRegisterInfo *TRI =
          MBB->getParent()->getSubtarget().getRegisterInfo();
      while (Pos != MBB->begin()) {
        --Pos;
        for (const MachineOperand &MO : Pos->operands()) {
          if (!MO.isReg() || !MO.isDef() || !MO.getReg().isPhysical()) continue;
          if (MO.getReg() == R) return &*Pos;
          if (TRI && TRI->regsOverlap(MO.getReg(), R)) return nullptr;
        }
      }
      return nullptr;
    };

    struct AddrForm {
      const MachineInstr *BaseDef = nullptr; // nullptr means live-in
      Register BaseReg;
      const MachineInstr *IdxDef = nullptr;  // nullptr means no 32-bit index
      Register IdxReg;
      int64_t Offset = 0;
      uint64_t IdxAlign = 0;                 // power-of-2 alignment of IdxReg (0 = none)
    };

    auto decomposeAddr = [&](const MachineInstr &MI, AddrForm &Out) -> bool {
      Register BaseR;
      int64_t Off = 0;
      if (!getBaseOpAndImm(MI, BaseR, Off)) return false;
      Out.BaseReg = BaseR;
      Out.Offset = Off;
      auto Pos = MI.getIterator();
      const MachineInstr *BDef = findDefBefore(Pos, BaseR);
      if (!BDef) return true;
      const auto *BM = getOpcodeMeta(BDef->getOpcode());
      if (BM && StringRef(BM->name) == "IADD_XXR_u64" &&
          BDef->getNumOperands() >= 4 && BDef->getOperand(1).isReg() &&
          BDef->getOperand(3).isReg()) {
        Register B64 = BDef->getOperand(1).getReg();
        Register Idx32 = BDef->getOperand(3).getReg();
        if (!B64.isPhysical() || !Idx32.isPhysical()) return false;
        Out.BaseReg = B64;
        Out.BaseDef = findDefBefore(BDef->getIterator(), B64);
        const MachineInstr *IDef = findDefBefore(BDef->getIterator(), Idx32);
        if (IDef) {
          const auto *IM = getOpcodeMeta(IDef->getOpcode());
          if (IM && StringRef(IM->name) == "IADD_IMM_i32" &&
              IDef->getNumOperands() >= 4 && IDef->getOperand(1).isReg() &&
              IDef->getOperand(3).isImm()) {
            Register RootIdx = IDef->getOperand(1).getReg();
            if (RootIdx.isPhysical()) {
              Out.IdxReg = RootIdx;
              Out.IdxDef = findDefBefore(IDef->getIterator(), RootIdx);
              Out.Offset += IDef->getOperand(3).getImm();
              if (Out.IdxDef) {
                const auto *RM = getOpcodeMeta(Out.IdxDef->getOpcode());
                if (RM && StringRef(RM->name) == "IMUL_u32" &&
                    Out.IdxDef->getNumOperands() >= 4 &&
                    Out.IdxDef->getOperand(3).isImm()) {
                  int64_t mul = Out.IdxDef->getOperand(3).getImm();
                  if (mul > 0 && (mul & (mul - 1)) == 0) {
                    Out.IdxAlign = static_cast<uint64_t>(mul);
                  }
                } else if (RM && StringRef(RM->name) == "LSHIFT_i32" &&
                           Out.IdxDef->getNumOperands() >= 4 &&
                           Out.IdxDef->getOperand(3).isImm()) {
                  int64_t sh = Out.IdxDef->getOperand(3).getImm();
                  if (sh > 0 && sh < 31) {
                    Out.IdxAlign = 1ULL << sh;
                  }
                }
              }
              return true;
            }
          }
        }
        Out.IdxReg = Idx32;
        Out.IdxDef = IDef;
        return true;
      }
      Out.BaseDef = BDef;
      return true;
    };

    AddrForm Fa, Fb;
    if (decomposeAddr(MIa, Fa) && decomposeAddr(MIb, Fb) &&
        Fa.BaseReg == Fb.BaseReg && Fa.BaseDef == Fb.BaseDef) {
      uint64_t SzA = MMOa->getSize();
      uint64_t SzB = MMOb->getSize();
      if (!Fa.IdxReg.isValid() && !Fb.IdxReg.isValid()) {
        // Direct same-base immediate offsets (no 32-bit zext wrap possible).
        if (Fa.Offset + static_cast<int64_t>(SzA) <= Fb.Offset ||
            Fb.Offset + static_cast<int64_t>(SzB) <= Fa.Offset) {
          return true;
        }
      } else if (Fa.IdxReg.isValid() && Fa.IdxReg == Fb.IdxReg &&
                 Fa.IdxDef == Fb.IdxDef && Fa.IdxAlign >= 2) {
        // Proven power-of-2 stride alignment: modular residue is invariant
        // under 32-bit unsigned wraparound.
        uint64_t A = Fa.IdxAlign;
        uint64_t ra = static_cast<uint64_t>(Fa.Offset) & (A - 1);
        uint64_t rb = static_cast<uint64_t>(Fb.Offset) & (A - 1);
        if (ra + SzA <= A && rb + SzB <= A) {
          if (ra + SzA <= rb || rb + SzB <= ra) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

unsigned ValhallInstrInfo::isLoadFromStackSlot(const MachineInstr &MI,
                                               int &FrameIndex) const {
  if (spill_load_op_to_bytes_.find(MI.getOpcode()) == spill_load_op_to_bytes_.end())
    return 0;
  if (MI.getNumOperands() >= 2 && MI.getOperand(0).isReg() &&
      MI.getOperand(0).isDef() && MI.getOperand(1).isFI()) {
    FrameIndex = MI.getOperand(1).getIndex();
    return MI.getOperand(0).getReg();
  }
  return 0;
}

unsigned ValhallInstrInfo::isStoreToStackSlot(const MachineInstr &MI,
                                              int &FrameIndex) const {
  if (spill_store_op_to_bytes_.find(MI.getOpcode()) == spill_store_op_to_bytes_.end())
    return 0;
  if (MI.getNumOperands() >= 3 && MI.getOperand(0).isReg() &&
      MI.getOperand(2).isFI()) {
    FrameIndex = MI.getOperand(2).getIndex();
    return MI.getOperand(0).getReg();
  }
  return 0;
}

void ValhallFrameLowering::orderFrameObjects(
    const MachineFunction &MF,
    SmallVectorImpl<int> &ObjectsToAllocate) const {
  // Exact match to ValhallFrameLowering::orderFrameObjects (0x1f064f0 + 0x1f07610):
  // stable_sort descending by stack object alignment.
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  std::stable_sort(ObjectsToAllocate.begin(), ObjectsToAllocate.end(),
                   [&MFI](int A, int B) {
                     return MFI.getObjectAlign(A) > MFI.getObjectAlign(B);
                   });
}

void ValhallInstrInfo::copyPhysReg(MachineBasicBlock &MBB,
                                   MachineBasicBlock::iterator MI,
                                   const DebugLoc &DL,
                                   MCRegister DestReg, MCRegister SrcReg,
                                   bool KillSrc) const {
  // Exact match to Valhall::ValhallInstrInfo::copyPhysReg (0x1efb420 + 0x1efbc70).
  const MachineFunction &MF = *MBB.getParent();
  const auto *TRI = static_cast<const ValhallRegisterInfo *>(
      MF.getSubtarget().getRegisterInfo());

  auto emitCopy = [&](unsigned opc, MCRegister subDst, MCRegister subSrc) {
    auto MIB = BuildMI(MBB, MI, DL, get(opc), subDst)
                   .addReg(subSrc, getKillRegState(KillSrc))
                   .addImm(0)
                   .addImm(0);
    if (subDst != DestReg) {
      MIB.addReg(DestReg, RegState::ImplicitDefine);
    }
  };

  const TargetRegisterClass *SrcRC = TRI->getMinimalRegClassForPhysReg(SrcReg);
  const TargetRegisterClass *DstRC = TRI->getMinimalRegClassForPhysReg(DestReg);
  if (!SrcRC || !DstRC) {
    // 64-bit special registers (e.g. $workgrouplocalpointer, $threadlocalpointer,
    // $pc, $blenddescriptor*, $sample, $atestdatum) have no GP TargetRegisterClass
    // but expose SubReg_subreg_0 (w0) and SubReg_subreg_0+1 (w1). Split copies
    // involving them into two 32-bit MOV_i32s so MOV_i32 never defines a gp64reg.
    MCRegister sDst0 = TRI->getSubReg(DestReg, SubReg_subreg_0);
    MCRegister sDst1 = TRI->getSubReg(DestReg, SubReg_subreg_0 + 1);
    MCRegister sSrc0 = TRI->getSubReg(SrcReg, SubReg_subreg_0);
    MCRegister sSrc1 = TRI->getSubReg(SrcReg, SubReg_subreg_0 + 1);
    if (sDst0 && sDst1 && sSrc0 && sSrc1) {
      emitCopy(mov_i32_op_, sDst1, sSrc1);
      emitCopy(mov_i32_op_, sDst0, sSrc0);
      return;
    }
    emitCopy(mov_i32_op_, DestReg, SrcReg);
    return;
  }

  auto isGP16 = [](const TargetRegisterClass *RC) {
    unsigned id = RC->getID();
    return id == RC_gp16regs || id == RC_gp16loregs ||
           id == RC_gp16hiregs || id == RC_gp16even32regs;
  };
  auto isGP32 = [](const TargetRegisterClass *RC) {
    unsigned id = RC->getID();
    return id == RC_gpregs || id == RC_gploregs || id == RC_gphiregs;
  };
  auto num32SubRegs = [](const TargetRegisterClass *RC) -> unsigned {
    switch (RC->getID()) {
      case RC_gp64regs:  return 2;
      case RC_gp96regs:  return 3;
      case RC_gp128regs: return 4;
      case RC_gp160regs: return 5;
      case RC_gp192regs: return 6;
      case RC_gp224regs: return 7;
      case RC_gp256regs: return 8;
      default: return 0;
    }
  };

  if (isGP16(SrcRC) && isGP16(DstRC)) {
    emitCopy(swz_hh_v2i16_op_, DestReg, SrcReg);
    return;
  }
  if (isGP32(SrcRC) && isGP32(DstRC)) {
    emitCopy(mov_i32_op_, DestReg, SrcReg);
    return;
  }

  unsigned srcN = num32SubRegs(SrcRC);
  unsigned dstN = num32SubRegs(DstRC);

  if (SrcRC->getID() == RC_gp48regs && DstRC->getID() == RC_gp48regs &&
      !TRI->regsOverlap(DestReg, SrcReg)) {
    emitCopy(swz_hh_v2i16_op_,
             TRI->getSubReg(DestReg, SubReg_halfreg_0 + 2),
             TRI->getSubReg(SrcReg, SubReg_halfreg_0 + 2));
    emitCopy(mov_i32_op_,
             TRI->getSubReg(DestReg, SubReg_subreg_0),
             TRI->getSubReg(SrcReg, SubReg_subreg_0));
    return;
  }

  if (srcN > 0 && srcN == dstN && !TRI->regsOverlap(DestReg, SrcReg)) {
    // Non-overlapping same-width multi-32-bit copy: emit highest subreg down to 0.
    for (int k = static_cast<int>(srcN) - 1; k >= 0; --k) {
      MCRegister sDst = TRI->getSubReg(DestReg, SubReg_subreg_0 + k);
      MCRegister sSrc = TRI->getSubReg(SrcReg, SubReg_subreg_0 + k);
      emitCopy(mov_i32_op_, sDst, sSrc);
    }
    return;
  }

  // Fallback / overlapping or cross-class multi-32-bit copy (0x1efb5a0).
  auto collect32 = [&](MCRegister R, const TargetRegisterClass *RC) {
    SmallVector<MCRegister, 8> out;
    if (isGP32(RC)) {
      out.push_back(R);
    } else {
      unsigned n = num32SubRegs(RC);
      for (unsigned k = 0; k < n; ++k) {
        MCRegister s = TRI->getSubReg(R, SubReg_subreg_0 + k);
        if (s) out.push_back(s);
      }
    }
    return out;
  };
  auto dstSubs = collect32(DestReg, DstRC);
  auto srcSubs = collect32(SrcReg, SrcRC);
  unsigned n = std::min(dstSubs.size(), srcSubs.size());
  if (n == 0) {
    emitCopy(mov_i32_op_, DestReg, SrcReg);
    return;
  }
  bool backwards = TRI->regsOverlap(DestReg, SrcReg) &&
                   srcSubs[0].id() < dstSubs[0].id();
  if (backwards) {
    for (int k = static_cast<int>(n) - 1; k >= 0; --k) {
      emitCopy(mov_i32_op_, dstSubs[k], srcSubs[k]);
    }
  } else {
    for (unsigned k = 0; k < n; ++k) {
      emitCopy(mov_i32_op_, dstSubs[k], srcSubs[k]);
    }
  }
}

void ValhallInstrInfo::storeRegToStackSlot(MachineBasicBlock &MBB,
                                           MachineBasicBlock::iterator MI,
                                           Register SrcReg, bool isKill,
                                           int FrameIndex,
                                           const TargetRegisterClass *RC,
                                           const TargetRegisterInfo *TRI) const {
  MachineFunction &MF = *MBB.getParent();
  MachineFrameInfo &MFI = MF.getFrameInfo();
  unsigned bytes = TRI ? (TRI->getSpillSize(*RC)) : 4u;
  auto it = spill_store_by_bytes_.find(bytes);
  unsigned sop = (it != spill_store_by_bytes_.end()) ? it->second
                                                     : spill_store_by_bytes_.at(4u);
  Align align = TRI ? TRI->getSpillAlign(*RC) : MFI.getObjectAlign(FrameIndex);
  MachineMemOperand *MMO = MF.getMachineMemOperand(
      MachinePointerInfo::getFixedStack(MF, FrameIndex),
      MachineMemOperand::MOStore, bytes, align);
  BuildMI(MBB, MI, DebugLoc(), get(sop))
      .addReg(SrcReg, getKillRegState(isKill))
      .addImm(0)
      .addFrameIndex(FrameIndex)
      .addImm(0)
      .addImm(0)
      .addImm(0)
      .addImm(0)
      .addMemOperand(MMO);
}

void ValhallInstrInfo::loadRegFromStackSlot(MachineBasicBlock &MBB,
                                            MachineBasicBlock::iterator MI,
                                            Register DestReg, int FrameIndex,
                                            const TargetRegisterClass *RC,
                                            const TargetRegisterInfo *TRI) const {
  MachineFunction &MF = *MBB.getParent();
  MachineFrameInfo &MFI = MF.getFrameInfo();
  unsigned bytes = TRI ? (TRI->getSpillSize(*RC)) : 4u;
  auto it = spill_load_by_bytes_.find(bytes);
  unsigned lop = (it != spill_load_by_bytes_.end()) ? it->second
                                                    : spill_load_by_bytes_.at(4u);
  Align align = TRI ? TRI->getSpillAlign(*RC) : MFI.getObjectAlign(FrameIndex);
  MachineMemOperand *MMO = MF.getMachineMemOperand(
      MachinePointerInfo::getFixedStack(MF, FrameIndex),
      MachineMemOperand::MOLoad, bytes, align);
  BuildMI(MBB, MI, DebugLoc(), get(lop), DestReg)
      .addFrameIndex(FrameIndex)
      .addImm(0)
      .addImm(0)
      .addImm(0)
      .addImm(0)
      .addMemOperand(MMO);
}

bool ValhallInstrInfo::analyzeBranch(MachineBasicBlock &MBB,
                                     MachineBasicBlock *&TBB,
                                     MachineBasicBlock *&FBB,
                                     SmallVectorImpl<MachineOperand> &Cond,
                                     bool AllowModify) const {
  TBB = nullptr;
  FBB = nullptr;
  Cond.clear();

  auto isUncondBranch = [&](const MachineInstr &MI) {
    return MI.getOpcode() == jump_local_op_ && MI.getNumOperands() >= 5 &&
           MI.getOperand(2).isMBB();
  };
  auto isCondBranch = [&](const MachineInstr &MI) {
    return (MI.getOpcode() == branch_op_ || MI.getOpcode() == branch_hx_op_) &&
           MI.getNumOperands() >= 5 && MI.getOperand(0).isReg() &&
           MI.getOperand(2).isMBB() && MI.getOperand(4).isImm();
  };

  // Start from the bottom of the block and work up, examining the terminator
  // instructions (mirrors standard LLVM target analyzeBranch).
  MachineBasicBlock::iterator I = MBB.end();
  MachineBasicBlock::iterator UnCondBrIter = MBB.end();
  while (I != MBB.begin()) {
    --I;
    if (I->isDebugInstr()) continue;
    if (!isUnpredicatedTerminator(*I)) break;

    if (isUncondBranch(*I)) {
      if (AllowModify) {
        // Delete any unreachable instructions after an unconditional branch.
        auto Next = std::next(I);
        while (Next != MBB.end()) {
          auto Cur = Next++;
          if (!Cur->isDebugInstr()) Cur->eraseFromParent();
        }
        Cond.clear();
        FBB = nullptr;

        // Delete fallthrough unconditional branch to the layout successor.
        if (MBB.isLayoutSuccessor(I->getOperand(2).getMBB())) {
          TBB = nullptr;
          I->eraseFromParent();
          I = MBB.end();
          UnCondBrIter = MBB.end();
          continue;
        }
      }
      TBB = I->getOperand(2).getMBB();
      UnCondBrIter = I;
      continue;
    }

    if (isCondBranch(*I)) {
      if (!Cond.empty()) {
        // Multiple conditional branches in one block: not analyzable.
        return true;
      }
      // If we already saw an unconditional branch below, it becomes FBB.
      FBB = TBB;
      TBB = I->getOperand(2).getMBB();
      Cond.push_back(MachineOperand::CreateImm(I->getOpcode()));
      Cond.push_back(I->getOperand(0));
      Cond.push_back(I->getOperand(1));
      Cond.push_back(I->getOperand(3));
      Cond.push_back(I->getOperand(4));
      continue;
    }

    // Any other terminator (C_EOS, BLEND_FRAG_TERM_*, indirect branch, etc.).
    return true;
  }

  // If AllowModify and we have a conditional branch followed by an unconditional
  // branch whose target equals the conditional target, fold into a single
  // unconditional branch.
  if (AllowModify && !Cond.empty() && UnCondBrIter != MBB.end() && TBB == FBB) {
    // Keep it simple and conservative: return false as-is; LLVM callers handle it.
  }
  return false;
}

unsigned ValhallInstrInfo::removeBranch(MachineBasicBlock &MBB,
                                        int *BytesRemoved) const {
  unsigned Count = 0;
  MachineBasicBlock::iterator I = MBB.end();
  while (I != MBB.begin()) {
    --I;
    if (I->isDebugInstr()) continue;
    unsigned Op = I->getOpcode();
    if (Op != jump_local_op_ && Op != branch_op_ && Op != branch_hx_op_) break;
    I->eraseFromParent();
    I = MBB.end();
    ++Count;
  }
  if (BytesRemoved) *BytesRemoved = static_cast<int>(Count * 8);
  return Count;
}

unsigned ValhallInstrInfo::insertBranch(MachineBasicBlock &MBB,
                                        MachineBasicBlock *TBB,
                                        MachineBasicBlock *FBB,
                                        ArrayRef<MachineOperand> Cond,
                                        const DebugLoc &DL,
                                        int *BytesAdded) const {
  unsigned Count = 0;
  if (Cond.empty()) {
    if (TBB) {
      BuildMI(&MBB, DL, get(jump_local_op_))
          .addImm(-1)
          .addImm(0)
          .addMBB(TBB)
          .addImm(0)
          .addImm(0);
      ++Count;
    }
  } else {
    assert(Cond.size() == 5 && "Unexpected Valhall branch condition tuple");
    unsigned BrOp = static_cast<unsigned>(Cond[0].getImm());
    BuildMI(&MBB, DL, get(BrOp))
        .add(Cond[1])
        .add(Cond[2])
        .addMBB(TBB)
        .add(Cond[3])
        .add(Cond[4]);
    ++Count;
    if (FBB) {
      BuildMI(&MBB, DL, get(jump_local_op_))
          .addImm(-1)
          .addImm(0)
          .addMBB(FBB)
          .addImm(0)
          .addImm(0);
      ++Count;
    }
  }
  if (BytesAdded) *BytesAdded = static_cast<int>(Count * 8);
  return Count;
}

bool ValhallInstrInfo::reverseBranchCondition(
    SmallVectorImpl<MachineOperand> &Cond) const {
  if (Cond.size() != 5 || !Cond[4].isImm()) return true;
  int64_t mod = Cond[4].getImm();
  if (mod == 0) {
    Cond[4].setImm(237569);
    return false;
  }
  if (mod == 237569) {
    Cond[4].setImm(0);
    return false;
  }
  return true;
}

ValhallTargetLowering::ValhallTargetLowering(const TargetMachine &TM,
                                             const ValhallRegisterInfo *TRI)
    : TargetLowering(TM) {
  // Register legal scalar types so GenericScheduler::initPolicy (0x27cdb10)
  // computes ShouldTrackPressure = (NumRegionInstrs > getNumAllocatableRegs(i32) / 2),
  // matching libGLES_mali.so (64 GP32 regs / 2 = 32 instructions).
  const auto &T = getRegTables(TRI->getEnableAllocPrio());
  addRegisterClass(MVT::i32, T.rc_ptrs[RC_gpregs]);
  addRegisterClass(MVT::i64, T.rc_ptrs[RC_gp64regs]);
  addRegisterClass(MVT::f16, T.rc_ptrs[RC_gp16regs]);
  addRegisterClass(MVT::f32, T.rc_ptrs[RC_gpregs]);
  addRegisterClass(MVT::f64, T.rc_ptrs[RC_gp64regs]);
  computeRegisterProperties(TRI);
}

ValhallSubtarget::ValhallSubtarget(const Triple &TT, const TargetMachine &TM,
                                   unsigned rp_limit, bool enable_alloc_prio,
                                   bool reserve_mid_bank)
    : TargetSubtargetInfo(TT, "valhall", "valhall", "",
                          ArrayRef<SubtargetFeatureKV>(),
                          ArrayRef<SubtargetSubTypeKV>(getValhallSubTypeKV(), 1),
                          nullptr, nullptr, nullptr, kValhallStages, nullptr, nullptr),
      TRI_(rp_limit, enable_alloc_prio, reserve_mid_bank),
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

ValhallTargetMachine::ValhallTargetMachine(unsigned rp_limit, bool enable_alloc_prio,
                                           bool reserve_mid_bank)
    : LLVMTargetMachine(getValhallLLVMTarget(),
                        kValhallDataLayout,
                        Triple("aarch64-unknown-unknown"),
                        "valhall",
                        "",
                        TargetOptions(),
                        Reloc::Static,
                        CodeModel::Small,
                        CodeGenOpt::Default),
      Subtarget_(Triple("aarch64-unknown-unknown"), *this, rp_limit, enable_alloc_prio, reserve_mid_bank) {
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
