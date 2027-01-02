#ifndef PYLLVM_C_API_H
#define PYLLVM_C_API_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PYLLVM_ABI_VERSION 4u

typedef enum PyLLVMStatus {
  PYLLVM_OK                   = 0,
  PYLLVM_ERR_INVALID_INPUT    = 1,
  PYLLVM_ERR_UNKNOWN_REGCLASS = 2,
  PYLLVM_ERR_UNKNOWN_SUBREG   = 3,
  PYLLVM_ERR_UNKNOWN_PHYSREG  = 4,
  PYLLVM_ERR_INTERNAL         = 5,
  PYLLVM_ERR_VERIFIER         = 6,
} PyLLVMStatus;

typedef enum PyLLVMOperandKind {
  PYLLVM_OP_VREG    = 0,
  PYLLVM_OP_PHYSREG = 1,
  PYLLVM_OP_IMM     = 2,
  PYLLVM_OP_MBB     = 3,
  PYLLVM_OP_RAW     = 4,
  PYLLVM_OP_FI      = 5,
} PyLLVMOperandKind;

enum PyLLVMOperandFlags {
  PYLLVM_MOF_DEF           = 1u << 0,
  PYLLVM_MOF_IMPLICIT      = 1u << 1,
  PYLLVM_MOF_KILL          = 1u << 2,
  PYLLVM_MOF_DEAD          = 1u << 3,
  PYLLVM_MOF_UNDEF         = 1u << 4,
  PYLLVM_MOF_EARLY_CLOBBER = 1u << 5,
  PYLLVM_MOF_RENAMABLE     = 1u << 6,
  PYLLVM_MOF_IMPLICIT_DEF  = 1u << 7,
};

enum PyLLVMOpcodeFlags {
  PYLLVM_OPF_MAY_LOAD         = 1u << 0,
  PYLLVM_OPF_MAY_STORE        = 1u << 1,
  PYLLVM_OPF_SIDE_EFFECTS     = 1u << 2,
  PYLLVM_OPF_TERMINATOR       = 1u << 3,
  PYLLVM_OPF_BRANCH           = 1u << 4,
  PYLLVM_OPF_RETURN           = 1u << 5,
  PYLLVM_OPF_BARRIER          = 1u << 6,
  PYLLVM_OPF_CONVERGENT       = 1u << 7,
  PYLLVM_OPF_CHECK_EARLY      = 1u << 8,
  PYLLVM_OPF_TEX_EARLY        = 1u << 9,
  PYLLVM_OPF_DISCARD          = 1u << 10,
  PYLLVM_OPF_IS_COPY          = 1u << 11,
  PYLLVM_OPF_IS_PHI           = 1u << 12,
  PYLLVM_OPF_IS_IMPLICIT_DEF  = 1u << 13,
  PYLLVM_OPF_IS_KILL          = 1u << 14,
  PYLLVM_OPF_IS_REG_SEQ       = 1u << 15,
  PYLLVM_OPF_IS_TEX_OR_LD     = 1u << 16,
  PYLLVM_OPF_IS_MSG_PASS      = 1u << 17,
  PYLLVM_OPF_CALL             = 1u << 18,
  PYLLVM_OPF_INDIRECT_BRANCH  = 1u << 19,
  PYLLVM_OPF_CHEAP_AS_MOVE    = 1u << 20,
  PYLLVM_OPF_REMATERIALIZABLE = 1u << 21,
  PYLLVM_OPF_TEX_SINGLE       = 1u << 22,
  PYLLVM_OPF_BASE_LOAD        = 1u << 23,
  PYLLVM_OPF_LOAD_I128        = 1u << 24,
  PYLLVM_OPF_IS_SUBREG_TO_REG = 1u << 25,
  PYLLVM_OPF_IS_INSERT_SUBREG = 1u << 26,
  PYLLVM_OPF_IS_EXTRACT_SUBREG = 1u << 27,
  PYLLVM_OPF_TIED_USE1_TO_DEF0 = 1u << 28,
};

typedef struct PyLLVMOpcodeDesc {
  const char *name;
  uint32_t num_defs;
  uint32_t flags;
  int32_t  latency;
} PyLLVMOpcodeDesc;

typedef struct PyLLVMVRegDecl {
  uint32_t mir_vreg_id;
  const char *reg_class;
} PyLLVMVRegDecl;

typedef struct PyLLVMFrameObject {
  int32_t  frame_index;
  int64_t  size;          /* < 0 indicates dead stack object */
  uint32_t align;
  uint32_t is_spill_slot;
  uint32_t is_dead;
  int64_t  stack_offset;
  uint32_t has_stack_offset;
} PyLLVMFrameObject;

typedef struct PyLLVMOperand {
  uint32_t kind;
  uint32_t flags;
  int64_t  val;
  int32_t  tied_to;       /* -1 if not tied; else tied def operand index */
  uint32_t use_seq;       /* 0 = layout order; >0 = historical MRI use-list seq */
  const char *name;
  const char *subreg;
} PyLLVMOperand;

typedef struct PyLLVMInstr {
  uint32_t orig_index;
  uint32_t opcode_idx;
  uint32_t op_offset;
  uint32_t num_operands;
  uint32_t mem_addrspace;       /* 0xFFFFFFFFu if none */
  uint32_t mem_flags;           /* 1=load, 2=store, 4=volatile, 8=invariant */
  uint32_t mem_tbaa_id;         /* 0 if none, else !tbaa !N (N+1 encoded) */
  uint32_t mem_alias_scope_id;  /* 0 if none, else !alias.scope !N (N+1 encoded) */
  uint32_t mem_noalias_id;      /* 0 if none, else !noalias !N (N+1 encoded) */
  uint32_t mi_flags;            /* llvm::MachineInstr::MIFlag bitmask */
  uint32_t mem_size;            /* MMO access size in bytes (0 = unknown) */
  int64_t  mem_offset;          /* MMO byte offset from base (e.g. %stack.N + K) */
} PyLLVMInstr;

typedef struct PyLLVMBlock {
  uint32_t mbb_id;
  uint32_t instr_offset;
  uint32_t num_instrs;
  uint32_t succ_offset;
  uint32_t num_succs;
  uint32_t livein_offset;
  uint32_t num_liveins;
  const char *ir_block;    /* optional IR block name, e.g. "%ir-block.1056" */
} PyLLVMBlock;

typedef struct PyLLVMFunction {
  const char *name;
  uint32_t shader_stage;   /* 0=unknown, 1=vertex, 2=fragment, 3=compute */
  uint32_t rp_limit;       /* GP16Regs limit (default 128) */
  uint32_t enable_tex_sched;
  uint32_t enable_tex_early;
  uint32_t verify;         /* 1=run MachineVerifier before exporting */
  uint32_t next_vreg_id;   /* high-water MIR vreg ID (0 = derive from max live + 1) */

  const PyLLVMOpcodeDesc  *opcodes;       uint32_t num_opcodes;
  const PyLLVMVRegDecl    *vregs;         uint32_t num_vregs;
  const PyLLVMOperand     *operands;      uint32_t num_operands;
  const PyLLVMInstr       *instrs;        uint32_t num_instrs;
  const PyLLVMBlock       *blocks;        uint32_t num_blocks;
  const uint32_t          *succs;         uint32_t num_succs;
  const uint32_t          *succ_probs;    /* optional, parallel to succs (0 = unspecified) */
  const char *const       *liveins;       uint32_t num_liveins;
  const PyLLVMFrameObject *frame_objects; uint32_t num_frame_objects;
  uint64_t pei_stack_size; /* 0 = derive from frame_objects; >0 = PEI MFI.getStackSize() */
  const uint32_t *edge_order; /* optional: 2 * num_succs (bi, si) pairs preserving pred & succ order */
} PyLLVMFunction;

typedef struct PyLLVMBlockResult {
  uint32_t mbb_id;
  uint32_t instr_offset;
  uint32_t num_instrs;
  uint32_t max_gp16_pressure;
} PyLLVMBlockResult;

typedef struct PyLLVMSchedResult {
  uint32_t num_blocks;
  uint32_t total_instrs;
  PyLLVMBlockResult *blocks;
  uint32_t *ordered_orig_indices;
  uint32_t *updated_op_flags;  /* parallel to input operands[] */
  uint32_t num_operands;
} PyLLVMSchedResult;

typedef struct PyLLVMVRegLiveInfo {
  uint32_t mir_vreg_id;
  uint32_t num_segments;
  uint32_t num_subranges;
  uint64_t combined_lane_mask;
  uint32_t start_slot;
  uint32_t end_slot;
} PyLLVMVRegLiveInfo;

typedef struct PyLLVMLiveInfoResult {
  uint32_t num_vregs;
  PyLLVMVRegLiveInfo *vregs;
  uint32_t num_blocks;
  uint32_t *block_max_gp16_pressure;
} PyLLVMLiveInfoResult;

/* ABI v2: Full structural MachineFunction export for mutating passes */
typedef struct PyLLVMExportOperand {
  uint32_t kind;
  uint32_t flags;
  int64_t  val;
  int32_t  tied_to;        /* -1 if not tied; else tied def operand index */
  const char *name;        /* into string_arena */
  const char *subreg;      /* into string_arena (or NULL) */
} PyLLVMExportOperand;

typedef struct PyLLVMExportInstr {
  int32_t  orig_index;     /* -1 for newly synthesized instructions */
  const char *opcode;      /* into string_arena */
  uint32_t op_offset;
  uint32_t num_operands;
  uint32_t num_defs;
  uint32_t mem_addrspace;  /* 0xFFFFFFFFu if none */
  uint32_t mem_flags;      /* 1=load, 2=store, 4=volatile, 8=invariant */
  uint32_t mi_flags;       /* llvm::MachineInstr::MIFlag bitmask */
  int32_t  mem_stack_fi;   /* FixedStackPseudoSourceValue frame index, or -1 */
  uint32_t mem_size;       /* MMO size in bytes (0 if unknown) */
  uint32_t mem_align;      /* MMO alignment in bytes (0 if unspecified) */
  int64_t  mem_offset;     /* MMO byte offset */
} PyLLVMExportInstr;

typedef struct PyLLVMExportBlock {
  uint32_t mbb_id;
  int32_t  orig_mbb_id;    /* pre-pass input mbb_id, or -1 if newly created */
  uint32_t instr_offset;
  uint32_t num_instrs;
  uint32_t succ_offset;
  uint32_t num_succs;
  uint32_t livein_offset;
  uint32_t num_liveins;
  uint32_t pred_offset;
  uint32_t num_preds;
  const char *ir_block;    /* exported IR block name from MBB->getBasicBlock(), or NULL */
} PyLLVMExportBlock;

typedef struct PyLLVMMIRResult {
  uint32_t changed;
  char *string_arena;      /* owns all exported NUL-terminated strings */
  PyLLVMFrameObject   *frame_objects; uint32_t num_frame_objects;
  PyLLVMVRegDecl      *vregs;         uint32_t num_vregs;
  PyLLVMExportOperand *operands;      uint32_t num_operands;
  PyLLVMExportInstr   *instrs;        uint32_t num_instrs;
  PyLLVMExportBlock   *blocks;        uint32_t num_blocks;
  uint32_t            *succs;         uint32_t num_succs;
  uint32_t            *succ_probs;    /* parallel to succs: raw BranchProbability numerator */
  const char         **liveins;       uint32_t num_liveins;
  uint32_t            *preds;         uint32_t num_preds;
} PyLLVMMIRResult;

uint32_t pyllvm_abi_version(void);
const char *pyllvm_llvm_version(void);

int pyllvm_query_reg_info(const char *reg_class,
                          const char *subreg,
                          uint32_t *out_weight,
                          uint64_t *out_lane_mask,
                          char **err_out);

int pyllvm_roundtrip_mir(const PyLLVMFunction *fn,
                         PyLLVMSchedResult *out,
                         char **err_out);

int pyllvm_export_roundtrip_mir(const PyLLVMFunction *fn,
                                PyLLVMMIRResult *out,
                                char **err_out);

int pyllvm_run_live_intervals(const PyLLVMFunction *fn,
                              PyLLVMLiveInfoResult *out,
                              char **err_out);

int pyllvm_run_machine_scheduler(const PyLLVMFunction *fn,
                                 PyLLVMSchedResult *out,
                                 char **err_out);

int pyllvm_run_register_coalescer(const PyLLVMFunction *fn,
                                  PyLLVMMIRResult *out,
                                  char **err_out);

int pyllvm_run_rename_independent_subregs(const PyLLVMFunction *fn,
                                          PyLLVMMIRResult *out,
                                          char **err_out);

typedef enum PyLLVMCodeGenPass {
  PYLLVM_PASS_DETECT_DEAD_LANES = 1,
  PYLLVM_PASS_PROCESS_IMPLICIT_DEFS = 2,
  PYLLVM_PASS_UNREACHABLE_MBB_ELIM = 3,
  PYLLVM_PASS_PHI_ELIMINATION = 4,
  PYLLVM_PASS_TWO_ADDRESS_INSTRUCTION = 5,
  PYLLVM_PASS_OPTIMIZE_PHIS           = 6,
  PYLLVM_PASS_STACK_COLORING          = 7,
  PYLLVM_PASS_LOCAL_STACK_SLOT        = 8,
  PYLLVM_PASS_DEAD_MI_ELIM            = 9,
  PYLLVM_PASS_MACHINE_LICM            = 10,
  PYLLVM_PASS_MACHINE_CSE             = 11,
  PYLLVM_PASS_MACHINE_SINKING         = 12,
  PYLLVM_PASS_PEEPHOLE_OPT            = 13,
  PYLLVM_PASS_EARLY_TAIL_DUPLICATE    = 14,
  PYLLVM_PASS_MACHINE_BLOCK_PLACEMENT = 15,
  PYLLVM_PASS_POST_MACHINE_SCHEDULER  = 16,
  PYLLVM_PASS_POST_RA_MACHINE_SINKING = 17,
  PYLLVM_PASS_SHRINK_WRAP             = 18,
  PYLLVM_PASS_PEI                     = 19,
  PYLLVM_PASS_MACHINE_COPY_PROPAGATION = 20,
  PYLLVM_PASS_EXPAND_POST_RA          = 21,
  PYLLVM_PASS_BRANCH_FOLDER           = 22,
  PYLLVM_PASS_VALHALL_INSTRUCTION_PATCHER = 23,
  PYLLVM_PASS_POST_RA_TAIL_DUPLICATE  = 24,
  PYLLVM_PASS_VALHALL_SPILL_VECTORIZER = 25,
  PYLLVM_PASS_VALHALL_LEGALIZE_EMPTY_BLOCKS = 26,
  PYLLVM_PASS_VALHALL_PRE_ANTIDEP_SCHED = 27,
  PYLLVM_PASS_VALHALL_CONVERGENCE = 28,
  PYLLVM_PASS_MALI_FI_ELIMINATION = 29,
  PYLLVM_PASS_VALHALL_FINALIZE = 30,
  PYLLVM_PASS_VALHALL_POSTRA_OPTIMIZE_NODE = 31,
  PYLLVM_PASS_VALHALL_SINGLE_BACK_EDGE = 32,
  PYLLVM_PASS_VALHALL_EXPAND_VIEWPORT_TRANSFORM = 33,
  PYLLVM_PASS_VALHALL_FIXED_WAITS = 34,
  PYLLVM_PASS_VALHALL_STATIC_INSTR_COUNT = 35,
} PyLLVMCodeGenPass;

int pyllvm_run_regalloc(const PyLLVMFunction *fn,
                        PyLLVMMIRResult *out,
                        char **err_out);

int pyllvm_run_codegen_pass(const PyLLVMFunction *fn,
                            uint32_t pass_id,
                            PyLLVMMIRResult *out,
                            char **err_out);

/* Run the full LLVM 15 pass pipeline #35 (DetectDeadLanes) through #46
 * (StackSlotColoring) in a single legacy::PassManager without per-pass FFI
 * round-trips. Input must be SSA MIR (right before DetectDeadLanes). */
int pyllvm_run_pipeline_35_to_46(const PyLLVMFunction *fn,
                                 PyLLVMMIRResult *out,
                                 char **err_out);

int pyllvm_run_regalloc_with_ra_snapshot(const PyLLVMFunction *fn,
                                         PyLLVMMIRResult *ra_out,
                                         PyLLVMMIRResult *out,
                                         char **err_out);

int pyllvm_run_pipeline_35_to_46_with_ra_snapshot(const PyLLVMFunction *fn,
                                                  PyLLVMMIRResult *ra_out,
                                                  PyLLVMMIRResult *out,
                                                  char **err_out);

int pyllvm_run_regalloc_with_snapshots(const PyLLVMFunction *fn,
                                       PyLLVMMIRResult *ra_out,
                                       PyLLVMMIRResult *vr_out,
                                       PyLLVMMIRResult *out,
                                       char **err_out);

int pyllvm_run_pipeline_35_to_46_with_snapshots(const PyLLVMFunction *fn,
                                                PyLLVMMIRResult *ra_out,
                                                PyLLVMMIRResult *vr_out,
                                                PyLLVMMIRResult *out,
                                                char **err_out);

/* LLVM 15 New Pass Manager (IR-level) passes backed by libLLVM-15.so. */
typedef enum PyLLVMNewPMPass {
  PYLLVM_NEWPM_ROUNDTRIP       = 0,  /* lossless IR parse + print */
  PYLLVM_NEWPM_MALI_IC         = 1,  /* Mali::MaliIC native C++ engine */
  PYLLVM_NEWPM_MALI_IC_PRE     = 13, /* Mali::MaliIC pre-pass complexity canonicalizer */
  PYLLVM_NEWPM_MALI_IC_POST_PILOT = 14, /* Mali::MaliIC native C++ engine (after MaliPilotShader) */
  PYLLVM_NEWPM_DCE             = 2,  /* llvm::DCEPass */
  PYLLVM_NEWPM_ADCE            = 3,  /* llvm::ADCEPass */
  PYLLVM_NEWPM_EARLY_CSE       = 4,  /* llvm::EarlyCSEPass */
  PYLLVM_NEWPM_GVN             = 5,  /* llvm::GVNPass */
  PYLLVM_NEWPM_SIMPLIFY_CFG    = 6,  /* llvm::SimplifyCFGPass */
  PYLLVM_NEWPM_INST_COMBINE    = 7,  /* stock llvm::InstCombinePass */
  PYLLVM_NEWPM_DSE             = 8,  /* llvm::DSEPass */
  PYLLVM_NEWPM_SROA            = 9,  /* llvm::SROAPass */
  PYLLVM_NEWPM_JUMP_THREADING  = 10, /* llvm::JumpThreadingPass */
  PYLLVM_NEWPM_INDVAR_SIMPLIFY = 11, /* llvm::IndVarSimplifyPass */
  PYLLVM_NEWPM_LICM            = 12, /* llvm::LICMPass */
  PYLLVM_NEWPM_MALI_OPTIMIZE_DISCARD = 15, /* Mali::MaliOptimizeDiscard (0x024896f0) */
  PYLLVM_NEWPM_MALI_LATE_SIMPLIFY_CFG = 16, /* Mali::MaliLateSimplifyCFG (0x01f60e90) */
  PYLLVM_NEWPM_SIMPLIFY_CFG_STD = 17, /* llvm::SimplifyCFGPass (HoistCommonInsts=false) */
  PYLLVM_NEWPM_LOOP_SIMPLIFY_LCSSA = 18, /* llvm::LoopSimplifyPass + llvm::LCSSAPass */
  PYLLVM_NEWPM_LOOP_DELETION   = 19, /* llvm::LoopDeletionPass */
  PYLLVM_NEWPM_LOOP_UNROLL     = 20, /* llvm::LoopUnrollPass */
  PYLLVM_NEWPM_LOOP_STRENGTH_REDUCE = 21, /* llvm::LoopStrengthReducePass */
  PYLLVM_NEWPM_MALI_FIND_BEST_BLOCK = 22, /* Mali::MaliFindBestBlock (0x244fbc0) */
  PYLLVM_NEWPM_MALI_FIND_BEST_BLOCK_FRAGMENT = 23, /* Mali::MaliFindBestBlockFragment (0x244fe60) */
  PYLLVM_NEWPM_MALI_INDVAR_SIMPLIFY = 24, /* Mali::MaliIndVarSimplify (0x02464910) */
  PYLLVM_NEWPM_MALI_STORE_LOAD_FORWARDING = 25, /* Mali::MaliStoreLoadForwarding (0x024bb7d0) */
  PYLLVM_NEWPM_LOAD_STORE_VECTORIZER = 26, /* llvm::LoadStoreVectorizerPass (Mali::MaliLoadStoreVectorizer 0x02472b90) */
  PYLLVM_NEWPM_SEPARATE_CONST_OFFSET_FROM_GEP = 27, /* llvm::SeparateConstOffsetFromGEPPass */
  PYLLVM_NEWPM_MALI_SINK_EOS_INTRINSICS = 28, /* Mali::MaliSinkEOSIntrinsics (0x01f64fe0) */
  PYLLVM_NEWPM_MALI_INVARIANT_CONTRACT = 29,
  PYLLVM_NEWPM_MALI_OPTIMIZE_NODE = 30,
  PYLLVM_NEWPM_MALI_RANGE_OPTIMIZE = 31,
  PYLLVM_NEWPM_MALI_PILOT_SHADER = 32,
  PYLLVM_NEWPM_MALI_INCREASE_ALIGNMENT = 33,
  PYLLVM_NEWPM_VALHALL_PROMOTE_PRECISION = 34,
  PYLLVM_NEWPM_SINKING = 35,
  PYLLVM_NEWPM_VALHALL_SIMD_CONV = 36,
  PYLLVM_NEWPM_MALI_OPTIMIZE_BARRIER = 37, /* Mali::MaliOptimizeBarrier (0x024880f0) */
  PYLLVM_NEWPM_MALI_UNIFORM_ALLOCATION = 38, /* Mali::MaliUniformAllocation (0x02f737d0) */
  PYLLVM_NEWPM_MALI_SCALARIZER = 39, /* Mali::MaliScalarizer (0x024ae970) */
  PYLLVM_NEWPM_MALI_PRE = 40, /* Mali::MaliPRE (0x01f62700) */
  PYLLVM_NEWPM_MALI_INDEX_ALLOCATION = 41, /* Mali::MaliIndexAllocation (0x024673c0) */
  PYLLVM_NEWPM_MALI_PER_FRAGMENT = 42, /* Mali::MaliPerFragment (0x024904d0) */
  PYLLVM_NEWPM_MALI_ALPHA_INFO = 43, /* Mali::MaliAlphaInfo (0x02430850) */
  PYLLVM_NEWPM_MALI_IC_MID = 44, /* Mali::MaliIC mid-pass (h)+sink bridge (Phase 4B Batch 8) */
} PyLLVMNewPMPass;

/* Run an LLVM 15 NewPM IR pass on `ir_text` (module or bare function).
 * On success returns PYLLVM_OK, allocates `*out_ir_text` (free with
 * `pyllvm_free_string`), and sets `*out_changed` (0 or 1). */
int pyllvm_run_newpm_pass(const char *ir_text,
                          uint32_t pass_id,
                          char **out_ir_text,
                          uint32_t *out_changed,
                          char **err_out);

/* Run an LLVM 15 NewPM pass with optional single-loop targeting
 * (`loop_index >= 0` selects the Nth loop in FunctionToLoopPassAdaptor order;
 * `loop_index < 0` runs on all loops / non-loop passes). */
int pyllvm_run_newpm_loop_pass(const char *ir_text,
                               uint32_t pass_id,
                               int32_t loop_index,
                               char **out_ir_text,
                               uint32_t *out_changed,
                               char **err_out);

void pyllvm_free_sched_result(PyLLVMSchedResult *res);
void pyllvm_free_live_result(PyLLVMLiveInfoResult *res);
void pyllvm_free_mir_result(PyLLVMMIRResult *res);
void pyllvm_free_string(char *s);

#ifdef __cplusplus
}
#endif

#endif /* PYLLVM_C_API_H */
