#pragma once

#if !defined(NDEBUG) || !defined(__GXX_RTTI)
#error "pyllvm must be compiled with -DNDEBUG and RTTI enabled to match Debian libLLVM-15.so ABI"
#endif

#include <set>
#include <string>

namespace llvm {
class DominatorTree;
class Function;
}  // namespace llvm

namespace pyllvm::newpm {

/* Span of the target `define ... { ... }` function inside textual Mali LLVM IR. */
struct FuncSpan {
  size_t start = std::string::npos;
  size_t end = std::string::npos;
  bool found = false;
};

/* Textual Mali LLVM IR <-> llvm::Module bridge (newpm_module_bridge.cpp). */
FuncSpan find_function_span(const std::string &ir);
std::string rewrite_malinnan_to_nnan(const std::string &text);
std::string rewrite_nnan_to_malinnan(const std::string &text);
std::string build_parseable_module(const std::string &func_ir_nnan,
                                   const std::string &orig_ir,
                                   std::set<int> &out_md_ids,
                                   bool allow_speculatable = false);
std::string extract_and_remap_function(const std::string &printed_mod);
void restore_bb_use_lists_from_orig_preds(llvm::Function &F,
                                          const std::string &orig_fn);
std::string restore_input_preds_order(const std::string &orig_fn,
                                      const std::string &new_fn);

/* Native C++ MaliIC engine (mali_ic_native.cpp). */
bool run_mali_ic_pre(llvm::Function &F);
bool run_mali_ic_mid(llvm::Function &F, bool allow_bc_commute = false);
bool run_mali_ic_native(llvm::Function &F, llvm::DominatorTree &DT,
                        bool after_pilot);

}  // namespace pyllvm::newpm
