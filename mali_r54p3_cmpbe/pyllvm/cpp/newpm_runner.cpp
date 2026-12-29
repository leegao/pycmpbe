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

#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/PassBuilder.h"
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
#include "llvm/Transforms/Scalar/SimplifyCFG.h"

#include <cstdlib>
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


} /* anonymous namespace */

extern "C" int pyllvm_run_newpm_pass(const char *ir_text,
                                     uint32_t pass_id,
                                     char **out_ir_text,
                                     uint32_t *out_changed,
                                     char **err_out) {
  /* libGLES_mali.so (_GLOBAL__sub_I_SimplifyCFG.cpp @ 0x02a6c340) uses
   * -phi-node-folding-threshold=2 and -two-entry-phi-node-folding-threshold=4
   * (matching LLVM 15 defaults); FP op cost=2 in MaliTTIImpl handles the rest. */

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
  bool allow_spec = (pass_id == PYLLVM_NEWPM_SIMPLIFY_CFG || pass_id == PYLLVM_NEWPM_LICM);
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
        FPM.addPass(llvm::JumpThreadingPass(/*T=*/1));  // libGLES_mali.so @ 0x1c7c2dc sets BBDupThreshold = 1
        break;
      case PYLLVM_NEWPM_INDVAR_SIMPLIFY:
        FPM.addPass(llvm::createFunctionToLoopPassAdaptor(llvm::IndVarSimplifyPass(/*WidenIndVars=*/false)));
        break;
      case PYLLVM_NEWPM_LICM:
        FPM.addPass(llvm::createFunctionToLoopPassAdaptor(
            llvm::LICMPass(llvm::LICMOptions()), /*UseMemorySSA=*/true));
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
      if (pass_id == PYLLVM_NEWPM_SIMPLIFY_CFG) {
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
