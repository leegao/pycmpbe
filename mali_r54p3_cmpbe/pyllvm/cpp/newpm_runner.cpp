/*
 * newpm_runner.cpp — LLVM 15.0.6 New Pass Manager (IR-level) C API dispatcher.
 *
 * Modularized into:
 *   - newpm_module_bridge.cpp : textual Mali LLVM IR <-> llvm::Module bridge
 *   - mali_aa_tti.h/.cpp      : DDK-exact MaliAddrSpaceAA & MaliTTIImpl
 *   - mali_ic_native.cpp      : Native C++ MaliIC engine (pre/main/post-pilot)
 *   - newpm_runner.cpp        : PassBuilder orchestration & C API entry point
 */

#include "pyllvm_c_api.h"
#include "newpm_internal.h"
#include "mali_aa_tti.h"
#include "mali_licm.h"
#include "mali_find_best_block.h"
#include "mali_indvar_simplify.h"
#include "mali_store_load_forwarding.h"
#include "mali_lsv.h"
#include "mali_invariant_contract.h"
#include "mali_optimize_node.h"
#include "mali_range_pilot.h"
#include "mali_increase_alignment.h"
#include "valhall_promote_precision.h"
#include "valhall_simd_conv.h"
#include "mali_uniform_allocation.h"
#include "mali_scalarizer.h"
#include "mali_pre.h"
#include "mali_index_allocation.h"
#include "mali_per_fragment.h"
#include "mali_alpha_info.h"
#include "llvm/Transforms/Scalar/Sink.h"

#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Scalar/ADCE.h"
#include "llvm/Transforms/Scalar/DCE.h"
#include "llvm/Transforms/Scalar/DeadStoreElimination.h"
#include "llvm/Transforms/Scalar/EarlyCSE.h"
#include "llvm/Transforms/Scalar/GVN.h"
#include "llvm/Transforms/Scalar/IndVarSimplify.h"
#include "llvm/Transforms/Scalar/JumpThreading.h"
#include "llvm/Transforms/Scalar/LICM.h"
#include "llvm/Transforms/Scalar/SROA.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/Transforms/Scalar/LoopDeletion.h"
#include "llvm/Transforms/Scalar/LoopStrengthReduce.h"
#include "llvm/Transforms/Scalar/LoopUnrollPass.h"
#include "llvm/Transforms/Scalar/SimplifyCFG.h"
#include "llvm/Transforms/Scalar/SeparateConstOffsetFromGEP.h"
#include "llvm/Transforms/Vectorize/LoadStoreVectorizer.h"
#include "llvm/Transforms/Utils/LCSSA.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"

#include <cstdlib>
#include <mutex>
#include <cstring>
#include <set>
#include <string>
#include <tuple>
#include <vector>

using namespace pyllvm::newpm;

namespace {

static char *dup_cstr(const std::string &s) {
  char *p = static_cast<char *>(std::malloc(s.size() + 1));
  if (p) {
    std::memcpy(p, s.data(), s.size());
    p[s.size()] = '\0';
  }
  return p;
}

static void set_err(char **err_out, const std::string &msg) {
  if (err_out) {
    *err_out = dup_cstr(msg);
  }
}


/*
 * Mali::MaliOptimizeDiscard::run (libGLES_mali.so @ 0x024896f0).
 * Splits `call void @llvm.bifrost.discard(i1 (or A, B))` along single-use
 * `Instruction::Or` chains into separate discard calls in exact DDK order:
 * Conds[0] replaces the original call's operand (appearing last), while
 * Conds[1..N-1] are inserted immediately before it via IRBuilder(Call).
 */
static bool run_mali_optimize_discard(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(), End = BB.end(); It != End;) {
      llvm::Instruction *I = &*It++;
      auto *CI = llvm::dyn_cast<llvm::CallInst>(I);
      if (!CI)
        continue;
      llvm::Function *Callee = CI->getCalledFunction();
      if (!Callee || Callee->getName() != "llvm.bifrost.discard")
        continue;
      if (CI->arg_size() < 1)
        continue;
      llvm::Value *V = CI->getArgOperand(0);
      auto *OrInst = llvm::dyn_cast<llvm::BinaryOperator>(V);
      if (!OrInst || OrInst->getOpcode() != llvm::Instruction::Or ||
          OrInst->hasNUsesOrMore(2)) {
        continue;
      }

      llvm::SmallVector<llvm::Instruction *, 8> ToErase;
      llvm::SmallVector<llvm::Value *, 8> Conds;
      while (true) {
        ToErase.push_back(OrInst);
        llvm::Value *LHS = OrInst->getOperand(0);
        llvm::Value *RHS = OrInst->getOperand(1);
        auto *LHSOr = llvm::dyn_cast<llvm::BinaryOperator>(LHS);
        if (LHSOr && LHSOr->getOpcode() == llvm::Instruction::Or &&
            !LHSOr->hasNUsesOrMore(2)) {
          Conds.push_back(RHS);
          OrInst = LHSOr;
          continue;
        }
        auto *RHSOr = llvm::dyn_cast<llvm::BinaryOperator>(RHS);
        if (RHSOr && RHSOr->getOpcode() == llvm::Instruction::Or &&
            !RHSOr->hasNUsesOrMore(2)) {
          Conds.push_back(LHS);
          OrInst = RHSOr;
          continue;
        }
        Conds.push_back(LHS);
        Conds.push_back(RHS);
        break;
      }

      if (!Conds.empty()) {
        llvm::IRBuilder<> Builder(CI);
        CI->setArgOperand(0, Conds[0]);
        llvm::AAMDNodes AAMD = CI->getAAMetadata();
        for (size_t i = 1; i < Conds.size(); ++i) {
          llvm::CallInst *NewCI = Builder.CreateCall(
              Callee->getFunctionType(), Callee, {Conds[i]});
          NewCI->setAAMetadata(AAMD);
        }
        for (llvm::Instruction *Dead : ToErase) {
          Dead->eraseFromParent();
        }
        changed = true;
      }
    }
  }
  return changed;
}

} /* anonymous namespace */


template <typename InnerLoopPassT>
struct SingleLoopFilterPass
    : public llvm::PassInfoMixin<SingleLoopFilterPass<InnerLoopPassT>> {
  InnerLoopPassT Inner;
  int32_t TargetLoopIdx;
  int32_t CurrentIdx = 0;

  SingleLoopFilterPass(InnerLoopPassT P, int32_t Idx)
      : Inner(std::move(P)), TargetLoopIdx(Idx) {}

  llvm::PreservedAnalyses run(llvm::Loop &L, llvm::LoopAnalysisManager &AM,
                              llvm::LoopStandardAnalysisResults &AR,
                              llvm::LPMUpdater &U) {
    int32_t Idx = CurrentIdx++;
    if (TargetLoopIdx >= 0 && Idx != TargetLoopIdx)
      return llvm::PreservedAnalyses::all();
    return Inner.run(L, AM, AR, U);
  }
};

/* Mali::MaliSinkEOSIntrinsics (0x01f64fe0):
 * Sink end-of-shader `@llvm.bifrost.blend.*` calls adjacent to `ret void`
 * in every exit block while preserving relative order among blend calls. */
struct MaliSinkEOSIntrinsicsPass
    : public llvm::PassInfoMixin<MaliSinkEOSIntrinsicsPass> {
  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &) {
    bool Changed = false;
    for (auto &BB : F) {
      auto *RI = llvm::dyn_cast<llvm::ReturnInst>(BB.getTerminator());
      if (!RI)
        continue;
      llvm::SmallVector<llvm::Instruction *, 8> Blends;
      for (auto &I : BB) {
        if (auto *CI = llvm::dyn_cast<llvm::CallInst>(&I)) {
          if (auto *Callee = CI->getCalledFunction()) {
            if (Callee->getName().startswith("llvm.bifrost.blend."))
              Blends.push_back(CI);
          }
        }
      }
      if (Blends.empty())
        continue;
      for (auto *B : Blends) {
        if (B->getNextNode() != RI) {
          B->moveBefore(RI);
          Changed = true;
        }
      }
    }
    return Changed ? llvm::PreservedAnalyses::none()
                   : llvm::PreservedAnalyses::all();
  }
};

extern "C" 
/* Wrapper around llvm::JumpThreadingPass: libGLES_mali.so's JumpThreading
 * (pre-freeze LLVM 15 fork) never inserts `freeze` instructions when threading
 * across a conditional branch (`0/102` oracle JumpThreadingPass dumps contain
 * `freeze`). Strip any `FreezeInst` newly introduced by LLVM 15.0.7's
 * JumpThreadingPass while preserving any pre-existing `freeze`. */
/* Oracle getJumpThreadDuplicationCost (libGLES_mali.so @ 0x02959ef8):
 *   - PHINode / DbgInfo / terminator: +0
 *   - Constant-index ExtractElement / InsertElement: +0
 *   - Intrinsic (@llvm.*) CallBase: +1 if vector return type, +2 if scalar
 *   - Non-intrinsic CallBase: +4 (or ~0U if noduplicate)
 *   - All other instructions: +1
 * Upstream LLVM 15 treats @llvm.bifrost.* as non-intrinsic CallInst (+4) and
 * constant-index ExtractElement/InsertElement as +1. When any block has
 * oracleCost <= BBDupThreshold while llvm15Cost > BBDupThreshold, temporarily
 * guard blocks with oracleCost > BBDupThreshold via a `noduplicate` marker
 * call and invoke JumpThreadingPass with the raised threshold so upstream
 * JumpThreading threads exactly the Oracle-eligible blocks. */
inline unsigned oracleJumpThreadDupCost(const llvm::BasicBlock &BB) {
  unsigned Cost = 0;
  const llvm::Instruction *Term = BB.getTerminator();
  for (const auto &I : BB) {
    if (&I == Term || llvm::isa<llvm::PHINode>(&I) ||
        llvm::isa<llvm::DbgInfoIntrinsic>(&I))
      continue;
    if (const auto *EE = llvm::dyn_cast<llvm::ExtractElementInst>(&I)) {
      if (llvm::isa<llvm::ConstantInt>(EE->getIndexOperand()))
        continue;
      Cost += 1;
      continue;
    }
    if (const auto *IE = llvm::dyn_cast<llvm::InsertElementInst>(&I)) {
      if (llvm::isa<llvm::ConstantInt>(IE->getOperand(2)))
        continue;
      Cost += 1;
      continue;
    }
    if (const auto *CB = llvm::dyn_cast<llvm::CallBase>(&I)) {
      if (CB->cannotDuplicate())
        return ~0u;
      const llvm::Function *Callee = CB->getCalledFunction();
      if (Callee && Callee->getName().startswith("llvm.")) {
        Cost += I.getType()->isVectorTy() ? 1u : 2u;
      } else {
        Cost += 4u;
      }
      continue;
    }
    Cost += 1;
  }
  return Cost;
}

inline unsigned llvm15JumpThreadDupCost(const llvm::BasicBlock &BB) {
  unsigned Cost = 0;
  const llvm::Instruction *Term = BB.getTerminator();
  for (const auto &I : BB) {
    if (&I == Term || llvm::isa<llvm::PHINode>(&I) ||
        llvm::isa<llvm::DbgInfoIntrinsic>(&I))
      continue;
    if (const auto *CB = llvm::dyn_cast<llvm::CallBase>(&I)) {
      if (CB->cannotDuplicate())
        return ~0u;
      Cost += llvm::isa<llvm::IntrinsicInst>(CB) ? 1u : 4u;
      continue;
    }
    Cost += 1;
  }
  return Cost;
}

struct MaliJumpThreadingWrapperPass
    : public llvm::PassInfoMixin<MaliJumpThreadingWrapperPass> {
  int Threshold;
  llvm::JumpThreadingPass Inner;
  explicit MaliJumpThreadingWrapperPass(int T) : Threshold(T), Inner(T) {}
  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &FAM) {
    llvm::SmallPtrSet<llvm::Instruction *, 8> ExistingFreezes;
    for (auto &BB : F) {
      for (auto &I : BB) {
        if (llvm::isa<llvm::FreezeInst>(&I))
          ExistingFreezes.insert(&I);
      }
    }
    unsigned MaxNeeded = 0;
    for (auto &BB : F) {
      if (&BB == &F.getEntryBlock())
        continue;
      unsigned OCost = oracleJumpThreadDupCost(BB);
      if (OCost <= static_cast<unsigned>(Threshold)) {
        unsigned LCost = llvm15JumpThreadDupCost(BB);
        if (LCost > static_cast<unsigned>(Threshold) && LCost > MaxNeeded)
          MaxNeeded = LCost;
      }
    }
    llvm::PreservedAnalyses PA = llvm::PreservedAnalyses::all();
    if (MaxNeeded == 0) {
      PA = Inner.run(F, FAM);
    } else {
      llvm::Module *M = F.getParent();
      auto *FTy = llvm::FunctionType::get(llvm::Type::getVoidTy(M->getContext()), false);
      llvm::Function *NoDupFn = llvm::Function::Create(
          FTy, llvm::Function::ExternalLinkage, "__pyllvm_jt_nodup", M);
      NoDupFn->addFnAttr(llvm::Attribute::NoDuplicate);
      NoDupFn->addFnAttr(llvm::Attribute::NoUnwind);
      for (auto &BB : F) {
        if (&BB == &F.getEntryBlock())
          continue;
        if (oracleJumpThreadDupCost(BB) > static_cast<unsigned>(Threshold)) {
          llvm::CallInst::Create(NoDupFn, "", BB.getTerminator());
        }
      }
      llvm::JumpThreadingPass RaisedJT(static_cast<int>(MaxNeeded + 4));
      PA = RaisedJT.run(F, FAM);
      for (auto &BB : F) {
        for (auto It = BB.begin(); It != BB.end();) {
          auto *CI = llvm::dyn_cast<llvm::CallInst>(&*It++);
          if (CI && CI->getCalledFunction() == NoDupFn)
            CI->eraseFromParent();
        }
      }
      NoDupFn->eraseFromParent();
    }
    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        auto *FI = llvm::dyn_cast<llvm::FreezeInst>(&*It++);
        if (FI && !ExistingFreezes.count(FI)) {
          FI->replaceAllUsesWith(FI->getOperand(0));
          FI->eraseFromParent();
        }
      }
    }
    return PA;
  }
};

int pyllvm_run_newpm_pass(const char *ir_text,
                                     uint32_t pass_id,
                                     char **out_ir_text,
                                     uint32_t *out_changed,
                                     char **err_out) {
  return pyllvm_run_newpm_loop_pass(ir_text, pass_id, -1, out_ir_text,
                                    out_changed, err_out);
}

extern "C" int pyllvm_run_newpm_loop_pass(const char *ir_text,
                                          uint32_t pass_id,
                                          int32_t loop_index,
                                          char **out_ir_text,
                                          uint32_t *out_changed,
                                          char **err_out) {
  /* ARM DDK driver init (libGLES_mali.so @ 0x01c7c31c..0x01c7c324) overrides
   * global PHINodeFoldingThreshold (*0x3187a80, default 2) to 10 (0xa) via
   * `mov w8, 0xa; adrp x9, 0x3187000; str w8, [x9, 0xa80]`. Apply once. */
  static std::once_flag mali_cl_init_once;
  std::call_once(mali_cl_init_once, []() {
    auto &Opts = llvm::cl::getRegisteredOptions();
    auto It = Opts.find("phi-node-folding-threshold");
    if (It != Opts.end() && It->second) {
      It->second->addOccurrence(0, "phi-node-folding-threshold", "10", false);
    }
  });

  if (!ir_text || !out_ir_text) {
    set_err(err_out, "pyllvm_run_newpm_pass: null ir_text or out_ir_text");
    return PYLLVM_ERR_INVALID_INPUT;
  }
  *out_ir_text = nullptr;
  if (out_changed)
    *out_changed = 0;

  std::string orig_ir(ir_text);
  FuncSpan orig_span = find_function_span(orig_ir);
  if (!orig_span.found) {
    set_err(err_out, "pyllvm_run_newpm_pass: no `define ... { ... }` function found");
    return PYLLVM_ERR_INVALID_INPUT;
  }

  std::string orig_fn = orig_ir.substr(orig_span.start, orig_span.end - orig_span.start);
  std::string fn_nnan = rewrite_malinnan_to_nnan(orig_fn);
  std::set<int> md_ids;
  bool allow_spec = (pass_id == PYLLVM_NEWPM_SIMPLIFY_CFG ||
                     pass_id == PYLLVM_NEWPM_MALI_LATE_SIMPLIFY_CFG ||
                     pass_id == PYLLVM_NEWPM_SIMPLIFY_CFG_STD ||
                     pass_id == PYLLVM_NEWPM_LICM);
  std::string wrapped = build_parseable_module(fn_nnan, orig_ir, md_ids, allow_spec);

  llvm::LLVMContext ctx;
  llvm::SMDiagnostic sm_err;
  auto M = llvm::parseAssemblyString(wrapped, sm_err, ctx);
  if (!M) {
    std::string err_str;
    llvm::raw_string_ostream eos(err_str);
    sm_err.print("pyllvm_newpm", eos);
    set_err(err_out, "parseAssemblyString failed: " + err_str);
    return PYLLVM_ERR_INVALID_INPUT;
  }

  /* Match libGLES_mali.so: strip any parsed non-global value names BEFORE
   * enabling DiscardValueNames on LLVMContext. Calling setDiscardValueNames(true)
   * while Arguments/Instructions still hold ValueSymbolTable entries triggers a
   * double-free in LLVM 15's ~Function() / ~ValueSymbolTable() teardown. */
  for (auto &F : *M) {
    if (F.isDeclaration())
      continue;
    for (auto &Arg : F.args())
      if (Arg.hasName())
        Arg.setName("");
    for (auto &BB : F) {
      if (BB.hasName())
        BB.setName("");
      for (auto &I : BB)
        if (I.hasName())
          I.setName("");
    }
  }
  ctx.setDiscardValueNames(true);

  bool changed = false;

  if (pass_id == PYLLVM_NEWPM_ROUNDTRIP) {
    changed = false;
  } else if (pass_id == PYLLVM_NEWPM_MALI_IC_PRE) {
    for (auto &F : *M) {
      if (F.isDeclaration())
        continue;
      if (run_mali_ic_pre(F))
        changed = true;
    }
  } else if (pass_id == PYLLVM_NEWPM_MALI_IC_MID) {
    for (auto &F : *M) {
      if (F.isDeclaration())
        continue;
      if (run_mali_ic_mid(F, /*allow_bc_commute=*/false))
        changed = true;
    }
  } else if (pass_id == PYLLVM_NEWPM_MALI_OPTIMIZE_DISCARD) {
    for (auto &F : *M) {
      if (F.isDeclaration())
        continue;
      if (run_mali_optimize_discard(F))
        changed = true;
    }
  } else if (pass_id == PYLLVM_NEWPM_MALI_IC ||
             pass_id == PYLLVM_NEWPM_MALI_IC_POST_PILOT) {
    const bool after_pilot = (pass_id == PYLLVM_NEWPM_MALI_IC_POST_PILOT);
    for (auto &F : *M) {
      if (F.isDeclaration())
        continue;
      llvm::DominatorTree DT(F);
      if (run_mali_ic_native(F, DT, after_pilot))
        changed = true;
    }
  } else {
    llvm::PassBuilder PB;
    llvm::LoopAnalysisManager LAM;
    llvm::FunctionAnalysisManager FAM;
    llvm::CGSCCAnalysisManager CGAM;
    llvm::ModuleAnalysisManager MAM;
    FAM.registerPass([&] {
      return llvm::TargetIRAnalysis([](const llvm::Function &F) {
        return llvm::TargetTransformInfo(MaliTTIImpl(F.getParent()->getDataLayout()));
      });
    });
    FAM.registerPass([&] { return MaliAddrSpaceAA(); });
    FAM.registerPass([&] {
      llvm::AAManager AA = PB.buildDefaultAAPipeline();
      AA.registerFunctionAnalysis<MaliAddrSpaceAA>();
      return AA;
    });
    PB.registerModuleAnalyses(MAM);
    PB.registerCGSCCAnalyses(CGAM);
    PB.registerFunctionAnalyses(FAM);
    PB.registerLoopAnalyses(LAM);
    PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);

    llvm::FunctionPassManager FPM;
    switch (pass_id) {
      case PYLLVM_NEWPM_DCE:
        FPM.addPass(llvm::DCEPass());
        break;
      case PYLLVM_NEWPM_ADCE:
        FPM.addPass(llvm::ADCEPass());
        break;
      case PYLLVM_NEWPM_EARLY_CSE:
        FPM.addPass(llvm::EarlyCSEPass());
        break;
      case PYLLVM_NEWPM_GVN:
        /* Mali runs MaliPRE right before GVNPass, so GVN scalar PRE is disabled
         * (GVNOptions().setPRE(false)) to avoid splitting critical edges. */
        FPM.addPass(llvm::GVNPass(llvm::GVNOptions().setPRE(false)));
        break;
      case PYLLVM_NEWPM_SIMPLIFY_CFG:
        /* MaliSimplifyCFG::MaliSimplifyCFG() (0x01f60620):
         * Verified against SimplifyCFGPass::printPipeline (0x029285b0..0x029288f4):
         * libGLES_mali.so omits ConvertSwitchRangeToICmp, so offsets +4..+10 are:
         * ForwardSwitchCondToPhi=false, ConvertSwitchToLookupTable=false,
         * NeedCanonicalLoop=true, HoistCommonInsts=true,
         * SinkCommonInsts=false, SimplifyCondBranch=true,
         * FoldTwoEntryPHINode=true, BonusInstThreshold=1. */
        {
          llvm::SimplifyCFGOptions Opts;
          Opts.BonusInstThreshold = 1;
          Opts.ForwardSwitchCondToPhi = false;
          Opts.ConvertSwitchRangeToICmp = false;
          Opts.ConvertSwitchToLookupTable = false;
          Opts.NeedCanonicalLoop = true;
          Opts.HoistCommonInsts = true;
          Opts.SinkCommonInsts = false;
          Opts.SimplifyCondBranch = true;
          Opts.FoldTwoEntryPHINode = true;
          FPM.addPass(llvm::SimplifyCFGPass(Opts));
        }
        break;
      case PYLLVM_NEWPM_INST_COMBINE:
        FPM.addPass(llvm::InstCombinePass());
        break;
      case PYLLVM_NEWPM_DSE:
        FPM.addPass(llvm::DSEPass());
        break;
      case PYLLVM_NEWPM_SROA:
        FPM.addPass(llvm::SROAPass());
        break;
      case PYLLVM_NEWPM_JUMP_THREADING:
        FPM.addPass(MaliJumpThreadingWrapperPass(/*T=*/1));  // libGLES_mali.so driver init @ 0x1c7c2dc sets *0x3181040 = 1
        break;
      case PYLLVM_NEWPM_INDVAR_SIMPLIFY:
        FPM.addPass(llvm::createFunctionToLoopPassAdaptor(
            SingleLoopFilterPass<llvm::IndVarSimplifyPass>(
                llvm::IndVarSimplifyPass(/*WidenIndVars=*/false), loop_index)));
        break;
      case PYLLVM_NEWPM_MALI_LATE_SIMPLIFY_CFG:
        /* MaliLateSimplifyCFG::MaliLateSimplifyCFG() (0x01f60e90):
         * Same as MaliSimplifyCFG except NeedCanonicalLoop=false. */
        {
          llvm::SimplifyCFGOptions Opts;
          Opts.BonusInstThreshold = 1;
          Opts.ForwardSwitchCondToPhi = false;
          Opts.ConvertSwitchRangeToICmp = false;
          Opts.ConvertSwitchToLookupTable = false;
          Opts.NeedCanonicalLoop = false;
          Opts.HoistCommonInsts = true;
          Opts.SinkCommonInsts = false;
          Opts.SimplifyCondBranch = true;
          Opts.FoldTwoEntryPHINode = true;
          FPM.addPass(llvm::SimplifyCFGPass(Opts));
        }
        break;
      case PYLLVM_NEWPM_SIMPLIFY_CFG_STD:
        /* Upstream SimplifyCFGPass (0x02928990): HoistCommonInsts=false. */
        {
          llvm::SimplifyCFGOptions Opts;
          Opts.BonusInstThreshold = 1;
          Opts.ForwardSwitchCondToPhi = false;
          Opts.ConvertSwitchRangeToICmp = false;
          Opts.ConvertSwitchToLookupTable = false;
          Opts.NeedCanonicalLoop = true;
          Opts.HoistCommonInsts = false;
          Opts.SinkCommonInsts = false;
          Opts.SimplifyCondBranch = true;
          Opts.FoldTwoEntryPHINode = true;
          FPM.addPass(llvm::SimplifyCFGPass(Opts));
        }
        break;
      case PYLLVM_NEWPM_LOOP_SIMPLIFY_LCSSA:
        FPM.addPass(llvm::LoopSimplifyPass());
        FPM.addPass(llvm::LCSSAPass());
        break;
      case PYLLVM_NEWPM_LOOP_DELETION:
        FPM.addPass(llvm::createFunctionToLoopPassAdaptor(
            SingleLoopFilterPass<llvm::LoopDeletionPass>(
                llvm::LoopDeletionPass(), loop_index)));
        break;
      case PYLLVM_NEWPM_LOOP_UNROLL:
        FPM.addPass(llvm::LoopUnrollPass(llvm::LoopUnrollOptions()));
        break;
      case PYLLVM_NEWPM_LOOP_STRENGTH_REDUCE:
        FPM.addPass(llvm::createFunctionToLoopPassAdaptor(
            llvm::LoopStrengthReducePass()));
        break;
      case PYLLVM_NEWPM_MALI_FIND_BEST_BLOCK:
        FPM.addPass(pyllvm_mali::MaliFindBestBlockPass(/*IsFragment=*/false));
        break;
      case PYLLVM_NEWPM_MALI_FIND_BEST_BLOCK_FRAGMENT:
        FPM.addPass(pyllvm_mali::MaliFindBestBlockPass(/*IsFragment=*/true));
        break;
      case PYLLVM_NEWPM_MALI_INDVAR_SIMPLIFY:
        FPM.addPass(llvm::createFunctionToLoopPassAdaptor(
            pyllvm_mali::MaliIndVarSimplifyPass()));
        break;
      case PYLLVM_NEWPM_MALI_STORE_LOAD_FORWARDING:
        FPM.addPass(pyllvm_mali::MaliStoreLoadForwardingPass());
        break;
      case PYLLVM_NEWPM_LOAD_STORE_VECTORIZER:
        FPM.addPass(pyllvm_mali::MaliLoadStoreVectorizerPass());
        break;
      case PYLLVM_NEWPM_SEPARATE_CONST_OFFSET_FROM_GEP:
        FPM.addPass(llvm::SeparateConstOffsetFromGEPPass());
        break;
      case PYLLVM_NEWPM_MALI_SINK_EOS_INTRINSICS:
        FPM.addPass(MaliSinkEOSIntrinsicsPass());
        break;
      case PYLLVM_NEWPM_MALI_INVARIANT_CONTRACT:
        FPM.addPass(pyllvm_mali::MaliInvariantContractPass());
        break;
      case PYLLVM_NEWPM_MALI_OPTIMIZE_NODE:
        FPM.addPass(pyllvm_mali::MaliOptimizeNodePass());
        break;
      case PYLLVM_NEWPM_MALI_RANGE_OPTIMIZE:
        FPM.addPass(pyllvm_mali::MaliRangeOptimizePass());
        break;
      case PYLLVM_NEWPM_MALI_PILOT_SHADER:
        FPM.addPass(pyllvm_mali::MaliPilotShaderPass());
        break;
      case PYLLVM_NEWPM_MALI_INCREASE_ALIGNMENT:
        FPM.addPass(pyllvm_mali::MaliIncreaseAlignmentPass());
        break;
      case PYLLVM_NEWPM_VALHALL_PROMOTE_PRECISION:
        FPM.addPass(pyllvm_mali::ValhallPromotePrecisionPass());
        break;
      case PYLLVM_NEWPM_SINKING:
        FPM.addPass(llvm::SinkingPass());
        break;
      case PYLLVM_NEWPM_VALHALL_SIMD_CONV:
        FPM.addPass(pyllvm_mali::ValhallSIMDConvPass());
        break;
      case PYLLVM_NEWPM_MALI_OPTIMIZE_BARRIER:
        FPM.addPass(pyllvm_mali::MaliOptimizeBarrierPass());
        break;
      case PYLLVM_NEWPM_MALI_UNIFORM_ALLOCATION:
        FPM.addPass(pyllvm_mali::MaliUniformAllocationPass());
        break;
      case PYLLVM_NEWPM_MALI_SCALARIZER:
        FPM.addPass(pyllvm_mali::MaliScalarizerPass());
        break;
      case PYLLVM_NEWPM_MALI_PRE:
        FPM.addPass(pyllvm_mali::MaliPREPass());
        break;
      case PYLLVM_NEWPM_MALI_INDEX_ALLOCATION:
        FPM.addPass(pyllvm_mali::MaliIndexAllocationPass());
        break;
      case PYLLVM_NEWPM_MALI_PER_FRAGMENT:
        FPM.addPass(pyllvm_mali::MaliPerFragmentPass());
        break;
      case PYLLVM_NEWPM_MALI_ALPHA_INFO:
        FPM.addPass(pyllvm_mali::MaliAlphaInfoPass());
        break;
      case PYLLVM_NEWPM_LICM:
        FPM.addPass(llvm::createFunctionToLoopPassAdaptor(
            SingleLoopFilterPass<pyllvm_mali::MaliLICMPass>(
                pyllvm_mali::MaliLICMPass(), loop_index),
            /*UseMemorySSA=*/true));
        break;
      default:
        set_err(err_out, "pyllvm_run_newpm_pass: unknown pass_id " +
                             std::to_string(pass_id));
        return PYLLVM_ERR_INVALID_INPUT;
    }

    for (auto &F : *M) {
      if (F.isDeclaration())
        continue;
      restore_bb_use_lists_from_orig_preds(F, orig_fn);
      unsigned malinnan_md_id = 0;
      llvm::SmallPtrSet<llvm::Instruction *, 32> saved_fcmp_ptrs;
      std::vector<std::tuple<unsigned, llvm::Value *, llvm::Value *>> saved_fcmp_keys;
      if (pass_id == PYLLVM_NEWPM_SIMPLIFY_CFG ||
          pass_id == PYLLVM_NEWPM_MALI_LATE_SIMPLIFY_CFG ||
          pass_id == PYLLVM_NEWPM_SIMPLIFY_CFG_STD) {
        malinnan_md_id = ctx.getMDKindID("pyllvm.malinnan");
        llvm::MDNode *tag = llvm::MDNode::get(ctx, {});
        for (auto &BB : F) {
          for (auto &I : BB) {
            if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(&I)) {
              if (FC->hasNoNaNs()) {
                FC->setMetadata(malinnan_md_id, tag);
                saved_fcmp_ptrs.insert(FC);
                saved_fcmp_keys.emplace_back(
                    static_cast<unsigned>(FC->getPredicate()),
                    FC->getOperand(0), FC->getOperand(1));
                FC->setHasNoNaNs(false);
              }
            }
          }
        }
      }
      auto PA = FPM.run(F, FAM);
      if (malinnan_md_id != 0) {
        for (auto &BB : F) {
          for (auto &I : BB) {
            if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(&I)) {
              bool restore = (FC->getMetadata(malinnan_md_id) != nullptr) ||
                             saved_fcmp_ptrs.count(FC);
              if (!restore) {
                auto key = std::make_tuple(
                    static_cast<unsigned>(FC->getPredicate()),
                    FC->getOperand(0), FC->getOperand(1));
                for (const auto &sk : saved_fcmp_keys) {
                  if (sk == key) {
                    restore = true;
                    break;
                  }
                }
              }
              if (restore) {
                FC->setHasNoNaNs(true);
                FC->setMetadata(malinnan_md_id, nullptr);
              }
            }
          }
        }
      }
      if (!PA.areAllPreserved())
        changed = true;
    }
  }

  std::string printed_mod;
  llvm::raw_string_ostream os(printed_mod);
  M->print(os, nullptr);
  os.flush();

  std::string new_fn = extract_and_remap_function(printed_mod);
  new_fn = restore_input_preds_order(orig_fn, new_fn);
  if (new_fn != orig_fn)
    changed = true;

  std::string result_ir;
  result_ir.reserve(orig_ir.size() + new_fn.size());
  result_ir.append(orig_ir, 0, orig_span.start);
  result_ir.append(new_fn);
  result_ir.append(orig_ir, orig_span.end, std::string::npos);

  *out_ir_text = dup_cstr(result_ir);
  if (out_changed)
    *out_changed = changed ? 1u : 0u;
  return PYLLVM_OK;
}
