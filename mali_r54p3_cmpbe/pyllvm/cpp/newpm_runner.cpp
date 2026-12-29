/*
 * newpm_runner.cpp — LLVM 15.0.6 New Pass Manager (IR-level) runner for pycmpbe.
 *
 * Provides:
 *   1. Lossless Mali r54p3 LLVM-IR <-> llvm::Module round-tripping:
 *      - Maps Mali's custom `malinnan` FMF flag to/from LLVM's `nnan` flag
 *        while preserving Mali's canonical FMF print order (`nsz [contract] malinnan`).
 *      - Synthesizes missing intrinsic/call declarations and distinct metadata
 *        node stubs (`!N = !{!"__pyllvm_md_N"}`) so bare function IR dumps parse
 *        cleanly via llvm::parseAssemblyString and restore exact original `!N`
 *        metadata IDs on export.
 *      - Calls `ctx.setDiscardValueNames(true)` after parsing so unnamed SSA
 *        values renumber identically to libGLES_mali.so.
 *   2. Direct execution of unmodified upstream LLVM 15.0.6 NewPM passes
 *      (DCE, ADCE, EarlyCSE, GVN, SimplifyCFG, InstCombine, DSE, SROA,
 *      JumpThreading, IndVarSimplify, LICM) via llvm::PassBuilder.
 *   3. Native C++ `PYLLVM_NEWPM_MALI_IC` engine (`MaliInstCombiner`) grounded
 *      in libGLES_mali.so r54p3 disassembly (`Mali::MaliIC::run`, `0x2325970`),
 *      using real LLVM 15 IR APIs (`PatternMatch`, `IRBuilder`,
 *      `simplifyInstruction`, `computeKnownBits`, `DominatorTree`).
 */

#include "pyllvm_c_api.h"

#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/InstructionSimplify.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Analysis/TargetTransformInfoImpl.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/SourceMgr.h"
#include <mutex>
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

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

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

static const char *kValhallDataLayout =
    "e-m:e-p:64:64-p1:64:64-p2:64:64-p3:64:64-p4:64:64-p5:64:64-p6:64:64"
    "-p7:64:64-p8:64:64-p9:64:64-p10:64:64-p11:64:64-p12:64:64-p13:64:64"
    "-p14:64:64-p15:64:64-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128"
    "-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64";

/* Locate the `define ... { ... }` function span in `ir_text`.
 * Includes an immediately preceding `; Function Attrs:` comment line if present. */
struct FuncSpan {
  size_t start = std::string::npos;
  size_t end = std::string::npos;
  bool found = false;
};

static FuncSpan find_function_span(const std::string &ir) {
  FuncSpan sp;
  size_t pos = 0;
  size_t def_pos = std::string::npos;
  while (pos < ir.size()) {
    size_t nl = ir.find('\n', pos);
    size_t line_end = (nl == std::string::npos) ? ir.size() : nl;
    size_t first = pos;
    while (first < line_end && (ir[first] == ' ' || ir[first] == '\t'))
      ++first;
    if (line_end - first >= 7 && ir.compare(first, 7, "define ") == 0) {
      def_pos = pos;
      break;
    }
    if (nl == std::string::npos)
      break;
    pos = nl + 1;
  }
  if (def_pos == std::string::npos)
    return sp;

  /* Check if the immediately preceding line is `; Function Attrs:` */
  size_t start = def_pos;
  if (def_pos > 0) {
    size_t prev_end = def_pos - 1;
    size_t prev_start = ir.rfind('\n', prev_end > 0 ? prev_end - 1 : 0);
    prev_start = (prev_start == std::string::npos) ? 0 : prev_start + 1;
    if (ir.compare(prev_start, 17, "; Function Attrs:") == 0) {
      start = prev_start;
    }
  }

  /* Find the closing `}` at column 0 after `def_pos`. */
  size_t cur = def_pos;
  while (cur < ir.size()) {
    size_t nl = ir.find('\n', cur);
    size_t line_end = (nl == std::string::npos) ? ir.size() : nl;
    if (line_end > cur && ir[cur] == '}') {
      sp.start = start;
      sp.end = line_end;
      sp.found = true;
      return sp;
    }
    if (nl == std::string::npos)
      break;
    cur = nl + 1;
  }
  return sp;
}

static bool is_ident_char(char c) {
  return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.' ||
         c == '-';
}

/* Rewrite Mali's `malinnan` token to LLVM's `nnan` token on word boundaries. */
static std::string rewrite_malinnan_to_nnan(const std::string &text) {
  std::string out;
  out.reserve(text.size());
  size_t i = 0;
  const std::string needle = "malinnan";
  while (i < text.size()) {
    size_t p = text.find(needle, i);
    if (p == std::string::npos) {
      out.append(text, i, std::string::npos);
      break;
    }
    bool left_ok = (p == 0) || !is_ident_char(text[p - 1]);
    bool right_ok =
        (p + needle.size() == text.size()) || !is_ident_char(text[p + needle.size()]);
    out.append(text, i, p - i);
    if (left_ok && right_ok) {
      out.append("nnan");
    } else {
      out.append(needle);
    }
    i = p + needle.size();
  }
  return out;
}

/* Rewrite LLVM's `nnan` FMF flag back to Mali's `malinnan`, placed LAST in
 * the fast-math flag list (e.g., `fadd nnan nsz contract float` ->
 * `fadd nsz contract malinnan float`). */
static std::string rewrite_nnan_to_malinnan(const std::string &text) {
  static const std::unordered_set<std::string> kFMF = {
      "nnan", "ninf", "nsz", "arcp", "contract", "afn", "reassoc", "fast"};
  std::istringstream iss(text);
  std::string line;
  std::string out;
  out.reserve(text.size() + 128);
  bool first_line = true;
  while (std::getline(iss, line)) {
    if (!first_line)
      out.push_back('\n');
    first_line = false;

    size_t pos = line.find(" nnan ");
    if (pos == std::string::npos) {
      out.append(line);
      continue;
    }

    /* Consume `nnan` and any immediately following FMF tokens, then emit
     * all other FMF tokens followed by `malinnan`. */
    size_t cur = pos + 6; /* past " nnan " */
    std::vector<std::string> other_fmf;
    while (cur < line.size()) {
      size_t sp = line.find(' ', cur);
      std::string tok =
          (sp == std::string::npos) ? line.substr(cur) : line.substr(cur, sp - cur);
      if (kFMF.count(tok)) {
        if (tok != "nnan")
          other_fmf.push_back(tok);
        if (sp == std::string::npos) {
          cur = line.size();
          break;
        }
        cur = sp + 1;
      } else {
        break;
      }
    }
    out.append(line, 0, pos);
    for (const auto &f : other_fmf) {
      out.push_back(' ');
      out.append(f);
    }
    out.append(" malinnan ");
    out.append(line, cur, std::string::npos);
  }
  if (!text.empty() && text.back() == '\n')
    out.push_back('\n');
  return out;
}

static std::string trim_str(const std::string &s) {
  size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a])))
    ++a;
  size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1])))
    --b;
  return s.substr(a, b - a);
}

/* Split a call argument list on top-level commas (respecting <>, {}, ()). */
static std::vector<std::string> split_top_level_commas(const std::string &s) {
  std::vector<std::string> parts;
  int depth_angle = 0, depth_brace = 0, depth_paren = 0;
  size_t start = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    char c = s[i];
    if (c == '<') ++depth_angle;
    else if (c == '>') --depth_angle;
    else if (c == '{') ++depth_brace;
    else if (c == '}') --depth_brace;
    else if (c == '(') ++depth_paren;
    else if (c == ')') --depth_paren;
    else if (c == ',' && depth_angle == 0 && depth_brace == 0 && depth_paren == 0) {
      parts.push_back(trim_str(s.substr(start, i - start)));
      start = i + 1;
    }
  }
  std::string tail = trim_str(s.substr(start));
  if (!tail.empty())
    parts.push_back(tail);
  return parts;
}

/* Extract the LLVM type prefix from a single call argument like:
 *   `i32 2`, `float %4`, `<4 x float> %5`, `metadata !2`,
 *   `i32 addrspace(1)* %p`, `float addrspace(2)* null`, `i1 immarg false`. */
static std::string extract_arg_type(const std::string &arg) {
  std::string a = trim_str(arg);
  if (a.empty())
    return "";
  if (a.rfind("metadata ", 0) == 0 || a == "metadata")
    return "metadata";

  /* Scan forward past the type token(s):
   *  - `<...>` vector type
   *  - `{...}` struct type
   *  - `[...]` array type
   *  - scalar token (`i32`, `float`, `half`, `double`, `i8`, ...)
   *  - optional `addrspace(N)` + trailing `*` pointer suffix(es) */
  size_t i = 0;
  if (a[0] == '<' || a[0] == '{' || a[0] == '[') {
    char open = a[0];
    char close = (open == '<') ? '>' : (open == '{' ? '}' : ']');
    int depth = 0;
    while (i < a.size()) {
      if (a[i] == open) ++depth;
      else if (a[i] == close) {
        --depth;
        if (depth == 0) {
          ++i;
          break;
        }
      }
      ++i;
    }
  } else {
    while (i < a.size() && !std::isspace(static_cast<unsigned char>(a[i])) && a[i] != '*')
      ++i;
  }

  /* Consume any pointer qualifiers (`*`, `addrspace(N)*`) */
  while (i < a.size()) {
    size_t j = i;
    while (j < a.size() && std::isspace(static_cast<unsigned char>(a[j])))
      ++j;
    if (j < a.size() && a[j] == '*') {
      i = j + 1;
      continue;
    }
    if (a.compare(j, 10, "addrspace(") == 0) {
      size_t cp = a.find(')', j + 10);
      if (cp != std::string::npos) {
        i = cp + 1;
        while (i < a.size() && a[i] == '*')
          ++i;
        continue;
      }
    }
    break;
  }
  return trim_str(a.substr(0, i));
}

/* Synthesize `declare` stubs and `!N = !{!"__pyllvm_md_N"}` metadata stubs
 * so a standalone Mali function IR parses cleanly via llvm::parseAssemblyString. */
/* Check if a metadata RHS is a pure alias-scope / noalias node:
 * e.g. `distinct !{!21, !22}`, `distinct !{!22}`, or `!{!21, !35, ...}`. */
static bool is_pure_alias_md_rhs(const std::string &rhs) {
  std::string s = trim_str(rhs);
  if (s.rfind("distinct ", 0) == 0)
    s = trim_str(s.substr(9));
  if (s.size() < 3 || s[0] != '!' || s[1] != '{' || s.back() != '}')
    return false;
  std::string inner = trim_str(s.substr(2, s.size() - 3));
  if (inner.empty())
    return false;
  /* Every token inside must be `!<digits>` separated by commas/spaces. */
  size_t i = 0;
  while (i < inner.size()) {
    while (i < inner.size() && (inner[i] == ' ' || inner[i] == ',')) ++i;
    if (i >= inner.size()) break;
    if (inner[i] != '!') return false;
    ++i;
    if (i >= inner.size() || !std::isdigit(static_cast<unsigned char>(inner[i])))
      return false;
    while (i < inner.size() && std::isdigit(static_cast<unsigned char>(inner[i])))
      ++i;
  }
  return true;
}

static std::string build_parseable_module(const std::string &func_ir_nnan,
                                          const std::string &orig_ir,
                                          std::set<int> &out_md_ids,
                                          bool allow_speculatable = false) {
  std::map<std::string, std::string> decls; /* @name -> full declare line */

  /* 1. Scan for `call ... @name(args)` to synthesize missing declarations. */
  std::istringstream iss(func_ir_nnan);
  std::string line;
  while (std::getline(iss, line)) {
    size_t cpos = line.find("call ");
    if (cpos == std::string::npos)
      continue;
    /* Make sure it's a call instruction (`call ` preceded by space or `= `) */
    if (cpos > 0 && !std::isspace(static_cast<unsigned char>(line[cpos - 1])))
      continue;
    size_t at = line.find('@', cpos + 5);
    if (at == std::string::npos)
      continue;
    size_t lp = line.find('(', at);
    if (lp == std::string::npos)
      continue;
    std::string callee = line.substr(at, lp - at);
    if (decls.count(callee))
      continue;

    /* Find matching ')' for the argument list. */
    int depth = 0;
    size_t rp = std::string::npos;
    for (size_t k = lp; k < line.size(); ++k) {
      if (line[k] == '(') ++depth;
      else if (line[k] == ')') {
        --depth;
        if (depth == 0) {
          rp = k;
          break;
        }
      }
    }
    if (rp == std::string::npos)
      continue;

    /* Extract return type between `call [fmf/cc] ` and `@callee`. */
    std::string prefix = trim_str(line.substr(cpos + 5, at - (cpos + 5)));
    /* Strip leading FMF flags (nnan, ninf, nsz, arcp, contract, afn, reassoc, fast) */
    static const std::unordered_set<std::string> kSkipPrefix = {
        "nnan", "ninf", "nsz", "arcp", "contract", "afn", "reassoc", "fast",
        "tail", "musttail", "notail"};
    while (!prefix.empty()) {
      size_t sp = prefix.find(' ');
      if (sp == std::string::npos)
        break;
      std::string tok = prefix.substr(0, sp);
      if (kSkipPrefix.count(tok)) {
        prefix = trim_str(prefix.substr(sp + 1));
      } else {
        break;
      }
    }
    std::string ret_ty = prefix;
    std::string arg_tys;
    size_t sig_lp = prefix.find('(');
    if (sig_lp != std::string::npos && prefix.back() == ')') {
      ret_ty = trim_str(prefix.substr(0, sig_lp));
      arg_tys = trim_str(prefix.substr(sig_lp + 1, prefix.size() - sig_lp - 2));
    } else {
      std::string args_str = line.substr(lp + 1, rp - lp - 1);
      auto arg_parts = split_top_level_commas(args_str);
      for (size_t idx = 0; idx < arg_parts.size(); ++idx) {
        if (idx > 0) arg_tys += ", ";
        arg_tys += extract_arg_type(arg_parts[idx]);
      }
    }

    /* Choose safe attribute group (never `speculatable`!) matching Mali's
     * IntrinsicsBifrost.td memory-effect model (readnone for immutable uniform/
     * varying/attr/sysval/push-const/math intrinsics, readonly for general
     * memory/texture loads). */
    std::string attr = "#3";
    if (callee == "@llvm.bifrost.get.cumulative.coverage" ||
        callee == "@llvm.bifrost.get.attribute.index") {
      attr = "#3"; /* side-effecting / coverage-dependent: never readnone/DCE */
    } else if (callee == "@llvm.bifrost.default.uniform.buffer" ||
        callee.rfind("@llvm.bifrost.ld.uniform.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.isnan.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.recip.fast.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.rsqrt.fast.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.sqrt.fast.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.log2.fast.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.exp2.fast.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.sin.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.cos.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.tan.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.asin.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.acos.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.atan", 0) == 0 ||
        callee.rfind("@llvm.bifrost.ldexp.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.fclamp.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.fsat.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.fptosi.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.fptoui.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.sitofp.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.uitofp.", 0) == 0) {
      attr = "#4"; /* speculatable readnone Mali intrinsics (IntrinsicsBifrost.td) */
    } else if (callee.rfind("@llvm.bifrost.get.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.ld.var.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.ld.attr.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.ld.sysval.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.ld.push.const.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.ld.shader.arg.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.isnan.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.recip.fast.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.rsqrt.fast.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.sqrt.fast.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.log2.fast.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.exp2.fast.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.sin.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.cos.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.tan.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.asin.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.acos.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.atan", 0) == 0 ||
        callee.rfind("@llvm.bifrost.ldexp.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.fclamp.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.fsat.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.provably.uniform.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.sitofp.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.uitofp.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.fptosi.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.fptoui.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.fround.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.do.not.pilot.", 0) == 0) {
      attr = "#1"; /* nounwind readnone willreturn */
    } else if (callee.rfind("@llvm.bifrost.ld.", 0) == 0 ||
               callee.rfind("@llvm.bifrost.tex", 0) == 0) {
      attr = "#2"; /* nounwind readonly willreturn */
    } else if (callee.rfind("@llvm.fma.", 0) == 0 ||
               callee.rfind("@llvm.fabs.", 0) == 0 ||
               callee.rfind("@llvm.minnum.", 0) == 0 ||
               callee.rfind("@llvm.maxnum.", 0) == 0 ||
               callee.rfind("@llvm.ctlz.", 0) == 0 ||
               callee.rfind("@llvm.cttz.", 0) == 0 ||
               callee.rfind("@llvm.ctpop.", 0) == 0 ||
               callee.rfind("@llvm.bitreverse.", 0) == 0 ||
               callee.rfind("@llvm.bswap.", 0) == 0 ||
               callee.rfind("@llvm.fshl.", 0) == 0 ||
               callee.rfind("@llvm.fshr.", 0) == 0 ||
               callee.rfind("@llvm.smin.", 0) == 0 ||
               callee.rfind("@llvm.smax.", 0) == 0 ||
               callee.rfind("@llvm.umin.", 0) == 0 ||
               callee.rfind("@llvm.umax.", 0) == 0 ||
               callee.rfind("@llvm.abs.", 0) == 0 ||
               callee.rfind("@llvm.floor.", 0) == 0 ||
               callee.rfind("@llvm.ceil.", 0) == 0 ||
               callee.rfind("@llvm.trunc.", 0) == 0 ||
               callee.rfind("@llvm.rint.", 0) == 0 ||
               callee.rfind("@llvm.roundeven.", 0) == 0 ||
               callee.rfind("@llvm.sqrt.", 0) == 0 ||
               callee.rfind("@llvm.sin.", 0) == 0 ||
               callee.rfind("@llvm.cos.", 0) == 0 ||
               callee.rfind("@llvm.exp2.", 0) == 0 ||
               callee.rfind("@llvm.log2.", 0) == 0 ||
               callee.rfind("@llvm.pow.", 0) == 0 ||
               callee.rfind("@llvm.copysign.", 0) == 0 ||
               callee.rfind("@llvm.minimum.", 0) == 0 ||
               callee.rfind("@llvm.maximum.", 0) == 0) {
      attr = "#1"; /* nounwind readnone willreturn */
    }
    decls[callee] = "declare " + ret_ty + " " + callee + "(" + arg_tys + ") " + attr;
  }

  /* 2. Scan for all `!<digits>` metadata IDs referenced in the function. */
  for (size_t i = 0; i < func_ir_nnan.size(); ++i) {
    if (func_ir_nnan[i] == '!' && i + 1 < func_ir_nnan.size() &&
        std::isdigit(static_cast<unsigned char>(func_ir_nnan[i + 1]))) {
      /* Ensure not preceded by an identifier char */
      if (i > 0 && is_ident_char(func_ir_nnan[i - 1]))
        continue;
      size_t j = i + 1;
      while (j < func_ir_nnan.size() &&
             std::isdigit(static_cast<unsigned char>(func_ir_nnan[j])))
        ++j;
      int id = std::stoi(func_ir_nnan.substr(i + 1, j - (i + 1)));
      out_md_ids.insert(id);
      i = j - 1;
    }
  }

  /* 3. Auto-declare non-intrinsic globals (e.g. workgroup shared memory `@_51`). */
  std::map<std::string, std::string> globals;
  {
    size_t pos = 0;
    while ((pos = func_ir_nnan.find("@", pos)) != std::string::npos) {
      size_t j = pos + 1;
      while (j < func_ir_nnan.size() && is_ident_char(func_ir_nnan[j]))
        ++j;
      std::string gname = func_ir_nnan.substr(pos, j - pos);
      if (gname.size() > 1 && gname.rfind("@llvm.", 0) != 0 &&
          gname != "@__start" && !decls.count(gname) && !globals.count(gname)) {
        /* Look backwards for `<type> [addrspace(N)]* ` immediately before `@gname` */
        size_t p = pos;
        while (p > 0 && func_ir_nnan[p - 1] == ' ') --p;
        if (p > 0 && func_ir_nnan[p - 1] == '*') {
          size_t star = p - 1;
          std::string as_str;
          size_t ty_end = star;
          /* Check for `addrspace(N)` right before `*` */
          size_t as_pos = func_ir_nnan.rfind("addrspace(", star);
          if (as_pos != std::string::npos && star - as_pos < 20 &&
              func_ir_nnan[star - 1] == ')') {
            as_str = func_ir_nnan.substr(as_pos, star - as_pos) + " ";
            ty_end = as_pos;
            while (ty_end > 0 && func_ir_nnan[ty_end - 1] == ' ') --ty_end;
          }
          /* Walk backwards over type (`[...]`, `<...>`, `{...}`, or scalar) */
          size_t ty_start = ty_end;
          if (ty_end > 0 && (func_ir_nnan[ty_end - 1] == ']' ||
                             func_ir_nnan[ty_end - 1] == '>' ||
                             func_ir_nnan[ty_end - 1] == '}')) {
            char close = func_ir_nnan[ty_end - 1];
            char open = (close == ']') ? '[' : (close == '>' ? '<' : '{');
            int depth = 0;
            size_t k = ty_end;
            while (k > 0) {
              --k;
              if (func_ir_nnan[k] == close) ++depth;
              else if (func_ir_nnan[k] == open) {
                --depth;
                if (depth == 0) { ty_start = k; break; }
              }
            }
          } else {
            while (ty_start > 0 && !std::isspace(static_cast<unsigned char>(func_ir_nnan[ty_start - 1])) &&
                   func_ir_nnan[ty_start - 1] != '(' && func_ir_nnan[ty_start - 1] != ',')
              --ty_start;
          }
          std::string gty = trim_str(func_ir_nnan.substr(ty_start, ty_end - ty_start));
          if (!gty.empty()) {
            if (as_str == "addrspace(3) ") {
              globals[gname] = gname + " = internal " + as_str + "global " + gty + " undef";
            } else {
              globals[gname] = gname + " = external " + as_str + "global " + gty;
            }
          }
        }
      }
      pos = j;
    }
  }

  std::ostringstream oss;
  oss << "target datalayout = \"" << kValhallDataLayout << "\"\n\n";
  for (const auto &kv : globals) {
    oss << kv.second << "\n";
  }
  if (!globals.empty()) oss << "\n";
  oss << func_ir_nnan << "\n\n";
  for (const auto &kv : decls) {
    oss << kv.second << "\n";
  }
  oss << "\n";
  oss << "attributes #0 = { willreturn }\n";
  oss << "attributes #1 = { nounwind readnone willreturn }\n";
  oss << "attributes #2 = { nounwind readonly willreturn }\n";
  oss << "attributes #3 = { nounwind willreturn }\n";
  if (allow_speculatable)
    oss << "attributes #4 = { nounwind readnone speculatable willreturn }\n\n";
  else
    oss << "attributes #4 = { nounwind readnone willreturn }\n\n";
  /* Parse real alias-scope / noalias metadata definitions from orig_ir so
   * LLVM 15 ScopedNoAliasAA has full alias-domain fidelity (matching libGLES_mali.so). */
  std::map<int, std::string> real_alias_mds;
  {
    std::istringstream miss(orig_ir);
    std::string mline;
    while (std::getline(miss, mline)) {
      if (mline.size() > 3 && mline[0] == '!' &&
          std::isdigit(static_cast<unsigned char>(mline[1]))) {
        size_t eq = mline.find(" = ");
        if (eq == std::string::npos) continue;
        bool all_dig = true;
        for (size_t k = 1; k < eq; ++k) {
          if (!std::isdigit(static_cast<unsigned char>(mline[k]))) { all_dig = false; break; }
        }
        if (!all_dig) continue;
        int mid = std::stoi(mline.substr(1, eq - 1));
        std::string rhs = trim_str(mline.substr(eq + 3));
        if (is_pure_alias_md_rhs(rhs)) {
          real_alias_mds[mid] = rhs;
        }
      }
    }
  }

  /* Transitive closure of metadata IDs reachable from out_md_ids through real_alias_mds. */
  std::set<int> all_md_ids = out_md_ids;
  std::vector<int> md_worklist(out_md_ids.begin(), out_md_ids.end());
  while (!md_worklist.empty()) {
    int cur_id = md_worklist.back();
    md_worklist.pop_back();
    auto it = real_alias_mds.find(cur_id);
    if (it == real_alias_mds.end()) continue;
    const std::string &rhs = it->second;
    for (size_t i = 0; i < rhs.size(); ++i) {
      if (rhs[i] == '!' && i + 1 < rhs.size() &&
          std::isdigit(static_cast<unsigned char>(rhs[i + 1]))) {
        size_t j = i + 1;
        while (j < rhs.size() && std::isdigit(static_cast<unsigned char>(rhs[j]))) ++j;
        int ref_id = std::stoi(rhs.substr(i + 1, j - (i + 1)));
        if (all_md_ids.insert(ref_id).second) {
          md_worklist.push_back(ref_id);
        }
        i = j - 1;
      }
    }
  }

  /* Emit named-metadata anchors for real alias nodes so extract_and_remap_function
   * can losslessly recover original !<id> numbers after M->print(). */
  for (int id : out_md_ids) {
    if (real_alias_mds.count(id)) {
      oss << "!__pyllvm_id_" << id << " = !{!" << id << "}\n";
    }
  }
  for (int id : all_md_ids) {
    auto it = real_alias_mds.find(id);
    if (it != real_alias_mds.end()) {
      oss << "!" << id << " = " << it->second << "\n";
    } else {
      oss << "!" << id << " = !{!\"__pyllvm_md_" << id << "\"}\n";
    }
  }
  return oss.str();
}

/* Extract printed function from `M->print(os)` and remap printed `!<new_id>`
 * metadata numbers back to their original `!<orig_id>` numbers using the
 * `!<new_id> = !{!"__pyllvm_md_<orig_id>"}` table emitted at the bottom. */
static std::string extract_and_remap_function(const std::string &printed_mod) {
  std::unordered_map<int, int> md_remap;
  {
    std::vector<std::pair<int, int>> tbaa_wrappers; /* (printed_id, child_id) */
    std::istringstream iss(printed_mod);
    std::string line;
    const std::string tag = "!\"__pyllvm_md_";
    const std::string id_prefix = "!__pyllvm_id_";
    while (std::getline(iss, line)) {
      if (line.rfind(id_prefix, 0) == 0) {
        size_t eq = line.find(" = !{!");
        if (eq != std::string::npos) {
          int orig_id = std::stoi(line.substr(id_prefix.size(), eq - id_prefix.size()));
          size_t ps = eq + 6;
          size_t pe = ps;
          while (pe < line.size() && std::isdigit(static_cast<unsigned char>(line[pe]))) ++pe;
          if (pe > ps) {
            int printed_id = std::stoi(line.substr(ps, pe - ps));
            md_remap[printed_id] = orig_id;
          }
        }
        continue;
      }
      if (line.size() > 2 && line[0] == '!' &&
          std::isdigit(static_cast<unsigned char>(line[1]))) {
        size_t eq = line.find(" = ");
        if (eq == std::string::npos)
          continue;
        int printed_id = std::stoi(line.substr(1, eq - 1));
        size_t tp = line.find(tag);
        if (tp != std::string::npos) {
          size_t orig_start = tp + tag.size();
          size_t orig_end = line.find('"', orig_start);
          if (orig_end != std::string::npos) {
            int orig_id = std::stoi(line.substr(orig_start, orig_end - orig_start));
            md_remap[printed_id] = orig_id;
          }
        } else {
          /* Upgraded TBAA tag wrapper: `!2 = !{!3, !3, i64 0}` */
          size_t lb = line.find("!{!", eq);
          if (lb != std::string::npos && lb + 3 < line.size() &&
              std::isdigit(static_cast<unsigned char>(line[lb + 3]))) {
            size_t j = lb + 3;
            while (j < line.size() && std::isdigit(static_cast<unsigned char>(line[j])))
              ++j;
            int child_id = std::stoi(line.substr(lb + 3, j - (lb + 3)));
            tbaa_wrappers.push_back({printed_id, child_id});
          }
        }
      }
    }
    for (const auto &kv : tbaa_wrappers) {
      auto it = md_remap.find(kv.second);
      if (it != md_remap.end() && !md_remap.count(kv.first)) {
        md_remap[kv.first] = it->second;
      }
    }
  }

  FuncSpan sp = find_function_span(printed_mod);
  if (!sp.found)
    return printed_mod;
  std::string fn_text = printed_mod.substr(sp.start, sp.end - sp.start);

  /* Remap `!<printed_id>` -> `!<orig_id>` */
  if (!md_remap.empty()) {
    std::string remapped;
    remapped.reserve(fn_text.size());
    for (size_t i = 0; i < fn_text.size(); ++i) {
      if (fn_text[i] == '!' && i + 1 < fn_text.size() &&
          std::isdigit(static_cast<unsigned char>(fn_text[i + 1])) &&
          (i == 0 || !is_ident_char(fn_text[i - 1]))) {
        size_t j = i + 1;
        while (j < fn_text.size() &&
               std::isdigit(static_cast<unsigned char>(fn_text[j])))
          ++j;
        int pid = std::stoi(fn_text.substr(i + 1, j - (i + 1)));
        auto it = md_remap.find(pid);
        remapped.push_back('!');
        if (it != md_remap.end()) {
          remapped.append(std::to_string(it->second));
        } else {
          remapped.append(fn_text, i + 1, j - (i + 1));
        }
        i = j - 1;
      } else {
        remapped.push_back(fn_text[i]);
      }
    }
    fn_text = std::move(remapped);
  }


  return rewrite_nnan_to_malinnan(fn_text);
}

/* ============================================================================
 * Native C++ MaliIC Engine (`PYLLVM_NEWPM_MALI_IC`)
 *
 * Grounded in libGLES_mali.so r54p3 (`Mali::MaliIC::run` @ 0x2325970,
 * `Mali::MaliInstCombiner` subclass of `llvm::InstCombinerImpl`).
 * Uses real LLVM 15 IR APIs: PatternMatch, IRBuilder, simplifyInstruction,
 * computeKnownBits, DominatorTree.
 * ========================================================================== */
/* Helper: check whether `SI` is an integer min/max select pattern
 * (`icmp slt/sle/sgt/sge/ult/ule/ugt/uge A, B` feeding `select C, A, B` or `B, A`). */
static bool is_int_minmax_select(const llvm::SelectInst *SI) {
  const auto *IC = llvm::dyn_cast<llvm::ICmpInst>(SI->getCondition());
  if (!IC || IC->isEquality())
    return false;
  const llvm::Value *L = IC->getOperand(0);
  const llvm::Value *R = IC->getOperand(1);
  const llvm::Value *TV = SI->getTrueValue();
  const llvm::Value *FV = SI->getFalseValue();
  return (TV == L && FV == R) || (TV == R && FV == L);
}

/* Helper: check whether `V` can be inverted for free (`hasOneUse()` ICmp, FCmp,
 * or `xor i1 X, true`), matching Mali's `freelyInvertAllUsersOf` (0x22608a0). */
static bool can_freely_invert(llvm::Value *V) {
  if (!V || !V->hasOneUse())
    return false;
  if (llvm::isa<llvm::CmpInst>(V))
    return true;
  llvm::Value *X = nullptr;
  if (llvm::PatternMatch::match(V, llvm::PatternMatch::m_Not(llvm::PatternMatch::m_Value(X))))
    return true;
  return false;
}

/* Invert a freely-invertible i1 value in-place (or unwrap `xor X, true`). */
static llvm::Value *do_freely_invert(llvm::Value *V) {
  if (auto *Cmp = llvm::dyn_cast<llvm::CmpInst>(V)) {
    Cmp->setPredicate(Cmp->getInversePredicate());
    return Cmp;
  }
  llvm::Value *X = nullptr;
  if (llvm::PatternMatch::match(V, llvm::PatternMatch::m_Not(llvm::PatternMatch::m_Value(X)))) {
    return X;
  }
  return nullptr;
}

/* Transform 1: InstCombinerImpl::foldPHIArgOpIntoPHI (0x2318a30) for BitCastInst.
 * Rewrites `phi DstTy [ (bitcast SrcTy %x to DstTy), %BB1 ], [ ConstC, %BB2 ]`
 * into `phi SrcTy [ %x, %BB1 ], [ bitcast(ConstC), %BB2 ]` + trailing bitcast
 * (canceling reverse bitcast users of the PHI directly). */
static bool fold_phi_arg_bitcast(llvm::Function &F, const llvm::DataLayout &DL) {
  bool changed = false;
  std::vector<llvm::PHINode *> phis;
  for (auto &BB : F) {
    for (auto &PN : BB.phis()) {
      phis.push_back(&PN);
    }
  }

  for (llvm::PHINode *PN : phis) {
    if (PN->getNumIncomingValues() < 2)
      continue;
    llvm::Type *DstTy = PN->getType();
    if (!DstTy->isIntegerTy() && !DstTy->isFloatingPointTy() && !DstTy->isVectorTy())
      continue;

    llvm::Type *SrcTy = nullptr;
    bool all_ok = true;
    bool any_one_use_bc = false;
    std::vector<llvm::BitCastInst *> incoming_bcs;

    for (unsigned i = 0; i < PN->getNumIncomingValues(); ++i) {
      llvm::Value *InV = PN->getIncomingValue(i);
      if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(InV)) {
        llvm::Type *T = BC->getSrcTy();
        if (!SrcTy) {
          SrcTy = T;
        } else if (SrcTy != T) {
          all_ok = false;
          break;
        }
        if (BC->hasOneUse())
          any_one_use_bc = true;
        incoming_bcs.push_back(BC);
      } else if (auto *C = llvm::dyn_cast<llvm::Constant>(InV)) {
        (void)C;
      } else {
        all_ok = false;
        break;
      }
    }

    if (!all_ok || !SrcTy || SrcTy == DstTy || incoming_bcs.empty())
      continue;
    if (DL.getTypeSizeInBits(SrcTy) != DL.getTypeSizeInBits(DstTy))
      continue;
    if (!SrcTy->isFirstClassType() || SrcTy->isPointerTy() || DstTy->isPointerTy())
      continue;

    /* Check if all users of PN are BitCastInst back to SrcTy, or at least one
     * incoming BitCastInst is single-use. */
    bool all_users_reverse_bc = !PN->use_empty();
    for (llvm::User *U : PN->users()) {
      auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
      if (!UBC || UBC->getDestTy() != SrcTy) {
        all_users_reverse_bc = false;
        break;
      }
    }
    if (!any_one_use_bc && !all_users_reverse_bc)
      continue;
    if (incoming_bcs.size() == 1 && !all_users_reverse_bc)
      continue;

    /* Verify all constant incoming values can be bitcast to SrcTy. */
    std::vector<llvm::Value *> new_incomings;
    new_incomings.reserve(PN->getNumIncomingValues());
    for (unsigned i = 0; i < PN->getNumIncomingValues(); ++i) {
      llvm::Value *InV = PN->getIncomingValue(i);
      if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(InV)) {
        new_incomings.push_back(BC->getOperand(0));
      } else if (auto *C = llvm::dyn_cast<llvm::Constant>(InV)) {
        if (!llvm::CastInst::isBitCastable(C->getType(), SrcTy)) {
          all_ok = false;
          break;
        }
        new_incomings.push_back(llvm::ConstantExpr::getBitCast(C, SrcTy));
      }
    }
    if (!all_ok)
      continue;

    llvm::IRBuilder<> B(PN);
    llvm::PHINode *NewPN = B.CreatePHI(SrcTy, PN->getNumIncomingValues());
    for (unsigned i = 0; i < PN->getNumIncomingValues(); ++i) {
      NewPN->addIncoming(new_incomings[i], PN->getIncomingBlock(i));
    }

    /* Replace reverse-bitcast users directly with NewPN; create a single
     * post-PHI bitcast for any remaining users. */
    std::unordered_set<llvm::BitCastInst *> rev_bcs;
    bool has_other_users = false;
    for (llvm::User *U : PN->users()) {
      if (auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
          UBC && UBC->getDestTy() == SrcTy) {
        rev_bcs.insert(UBC);
      } else {
        has_other_users = true;
      }
    }
    for (llvm::BitCastInst *UBC : rev_bcs) {
      UBC->replaceAllUsesWith(NewPN);
      UBC->eraseFromParent();
    }
    if (has_other_users) {
      llvm::IRBuilder<> PostB(&*PN->getParent()->getFirstInsertionPt());
      llvm::Value *CastBack = PostB.CreateBitCast(NewPN, DstTy);
      PN->replaceAllUsesWith(CastBack);
    }
    PN->eraseFromParent();
    std::unordered_set<llvm::BitCastInst *> unique_in_bcs(
        incoming_bcs.begin(), incoming_bcs.end());
    for (llvm::BitCastInst *BC : unique_in_bcs) {
      if (BC->use_empty())
        BC->eraseFromParent();
    }
    return true;
  }

  /* Also handle PHI whose ONLY users are BitCastInst to the same TargetTy and
   * all incoming values except 1 are Constant (e.g. poison/undef): sink/hoist
   * a single bitcast to the end of that predecessor block. */
  for (llvm::PHINode *PN : phis) {
    if (PN->getNumIncomingValues() < 2 || PN->use_empty())
      continue;
    llvm::Type *DstTy = PN->getType();
    if (!DstTy->isIntegerTy() && !DstTy->isFloatingPointTy())
      continue;
    llvm::Type *TargetTy = nullptr;
    bool all_same_bc = true;
    std::unordered_set<llvm::BitCastInst *> rev_bcs;
    for (llvm::User *U : PN->users()) {
      auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
      if (!UBC) { all_same_bc = false; break; }
      if (!TargetTy) TargetTy = UBC->getDestTy();
      else if (TargetTy != UBC->getDestTy()) { all_same_bc = false; break; }
      rev_bcs.insert(UBC);
    }
    if (!all_same_bc || !TargetTy || TargetTy == DstTy ||
        !llvm::CastInst::isBitCastable(DstTy, TargetTy))
      continue;
    int non_const_idx = -1;
    bool ok = true;
    for (unsigned i = 0; i < PN->getNumIncomingValues(); ++i) {
      llvm::Value *InV = PN->getIncomingValue(i);
      if (llvm::isa<llvm::Constant>(InV))
        continue;
      if (non_const_idx != -1) { ok = false; break; }
      non_const_idx = static_cast<int>(i);
    }
    if (!ok || non_const_idx == -1)
      continue;
    llvm::BasicBlock *PredBB = PN->getIncomingBlock(non_const_idx);
    llvm::Value *InVal = PN->getIncomingValue(non_const_idx);
    llvm::Instruction *Term = PredBB->getTerminator();
    if (!Term)
      continue;
    llvm::IRBuilder<> PredB(Term);
    llvm::Value *HoistedBC = PredB.CreateBitCast(InVal, TargetTy);
    llvm::IRBuilder<> PhiB(PN);
    llvm::PHINode *NewPN = PhiB.CreatePHI(TargetTy, PN->getNumIncomingValues());
    for (unsigned i = 0; i < PN->getNumIncomingValues(); ++i) {
      if (static_cast<int>(i) == non_const_idx) {
        NewPN->addIncoming(HoistedBC, PredBB);
      } else {
        auto *C = llvm::cast<llvm::Constant>(PN->getIncomingValue(i));
        NewPN->addIncoming(llvm::ConstantExpr::getBitCast(C, TargetTy),
                           PN->getIncomingBlock(i));
      }
    }
    for (llvm::BitCastInst *UBC : rev_bcs) {
      UBC->replaceAllUsesWith(NewPN);
      UBC->eraseFromParent();
    }
    PN->eraseFromParent();
    return true;
  }
  return changed;
}

/* Transform 2: InstCombinerImpl::foldOpIntoSelect (0x22bc490) for BinaryOperator
 * with a single-use SelectInst operand and a Constant operand where one arm of
 * the SelectInst is also a Constant. Preserves Mali's no-FMF-on-select rule. */
static bool fold_binop_into_select(llvm::Function &F, const llvm::SimplifyQuery &SQ) {
  bool changed = false;
  std::vector<llvm::BinaryOperator *> work;
  for (auto &BB : F) {
    for (auto &I : BB) {
      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I))
        work.push_back(BO);
    }
  }

  for (llvm::BinaryOperator *BO : work) {
    if (BO->use_empty())
      continue;
    llvm::Value *Op0 = BO->getOperand(0);
    llvm::Value *Op1 = BO->getOperand(1);
    llvm::SelectInst *SI = nullptr;
    llvm::Constant *OtherC = nullptr;
    bool sel_is_lhs = true;

    if (auto *S = llvm::dyn_cast<llvm::SelectInst>(Op0)) {
      if (auto *C = llvm::dyn_cast<llvm::Constant>(Op1)) {
        SI = S;
        OtherC = C;
        sel_is_lhs = true;
      }
    } else if (auto *S = llvm::dyn_cast<llvm::SelectInst>(Op1)) {
      if (auto *C = llvm::dyn_cast<llvm::Constant>(Op0)) {
        SI = S;
        OtherC = C;
        sel_is_lhs = false;
      }
    }
    if (!SI || !SI->hasOneUse() || SI->getParent() != BO->getParent())
      continue;
    if (is_int_minmax_select(SI))
      continue;

    llvm::Value *TV = SI->getTrueValue();
    llvm::Value *FV = SI->getFalseValue();
    bool tv_const = llvm::isa<llvm::Constant>(TV);
    bool fv_const = llvm::isa<llvm::Constant>(FV);
    if (!tv_const && !fv_const)
      continue; /* Need at least one constant arm to avoid duplicating ops. */

    if (tv_const && fv_const) {
      llvm::FastMathFlags FMF =
          llvm::isa<llvm::FPMathOperator>(BO) ? BO->getFastMathFlags() : llvm::FastMathFlags();
      llvm::Value *FT = sel_is_lhs ? llvm::simplifyBinOp(BO->getOpcode(), TV, OtherC, FMF, SQ)
                                   : llvm::simplifyBinOp(BO->getOpcode(), OtherC, TV, FMF, SQ);
      llvm::Value *FF = sel_is_lhs ? llvm::simplifyBinOp(BO->getOpcode(), FV, OtherC, FMF, SQ)
                                   : llvm::simplifyBinOp(BO->getOpcode(), OtherC, FV, FMF, SQ);
      if (FT && FF && llvm::isa<llvm::Constant>(FT) && llvm::isa<llvm::Constant>(FF)) {
        llvm::SelectInst *NewSel = llvm::SelectInst::Create(SI->getCondition(), FT, FF, "", BO);
        BO->replaceAllUsesWith(NewSel);
        BO->eraseFromParent();
        if (SI->use_empty())
          SI->eraseFromParent();
        changed = true;
      }
      continue;
    }

    /* Only fold safe FP/int ops where constant arm simplifies cleanly. */
    llvm::Value *ConstArm = tv_const ? TV : FV;
    llvm::Value *FoldedArm =
        sel_is_lhs
            ? llvm::simplifyBinOp(BO->getOpcode(), ConstArm, OtherC,
                                  llvm::isa<llvm::FPMathOperator>(BO)
                                      ? BO->getFastMathFlags()
                                      : llvm::FastMathFlags(),
                                  SQ)
            : llvm::simplifyBinOp(BO->getOpcode(), OtherC, ConstArm,
                                  llvm::isa<llvm::FPMathOperator>(BO)
                                      ? BO->getFastMathFlags()
                                      : llvm::FastMathFlags(),
                                  SQ);
    if (!FoldedArm || !llvm::isa<llvm::Constant>(FoldedArm))
      continue;

    llvm::Value *VarArm = tv_const ? FV : TV;
    llvm::IRBuilder<> B(BO);
    llvm::Instruction *NewOp = llvm::BinaryOperator::Create(
        BO->getOpcode(), sel_is_lhs ? VarArm : OtherC, sel_is_lhs ? OtherC : VarArm,
        "", BO);
    NewOp->copyIRFlags(BO);
    llvm::Value *NewT = tv_const ? FoldedArm : NewOp;
    llvm::Value *NewF = tv_const ? NewOp : FoldedArm;
    /* MaliInstCombiner does NOT propagate FMF onto SelectInst here. */
    llvm::SelectInst *NewSel = llvm::SelectInst::Create(SI->getCondition(), NewT, NewF, "", BO);
    BO->replaceAllUsesWith(NewSel);
    BO->eraseFromParent();
    if (SI->use_empty())
      SI->eraseFromParent();
    changed = true;
  }
  return changed;
}

/* Transform 3: MaliInstCombiner boolean select -> or/and & De Morgan's Law
 * (0x2277db0, 0x22608a0 freelyInvertAllUsersOf, 0x22a37c0 sinkNotIntoOtherHandOfAndOrOr). */
static bool fold_bool_select_and_demorgan(llvm::Function &F) {
  using namespace llvm::PatternMatch;
  bool changed = false;

  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;

      /* 3a. select i1 C, i1 true, i1 Y  -> or i1 C, Y
       *     select i1 C, i1 Y, i1 false -> and i1 C, Y
       *     select i1 C, i1 Y, i1 true  -> or i1 !C, Y (when C freely invertible)
       *     select i1 C, i1 false, i1 Y -> and i1 !C, Y (when C freely invertible) */
      if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I)) {
        if (SI->getType()->isIntegerTy(1)) {
          llvm::Value *C = SI->getCondition();
          llvm::Value *TV = SI->getTrueValue();
          llvm::Value *FV = SI->getFalseValue();
          llvm::IRBuilder<> B(SI);
          if (match(TV, m_One())) {
            llvm::Value *OrV = B.CreateOr(C, FV);
            SI->replaceAllUsesWith(OrV);
            SI->eraseFromParent();
            changed = true;
            continue;
          }
          if (match(FV, m_Zero())) {
            llvm::Value *AndV = B.CreateAnd(C, TV);
            SI->replaceAllUsesWith(AndV);
            SI->eraseFromParent();
            changed = true;
            continue;
          }
          if (match(FV, m_One()) && can_freely_invert(C)) {
            llvm::Value *InvC = do_freely_invert(C);
            llvm::Value *OrV = B.CreateOr(InvC, TV);
            SI->replaceAllUsesWith(OrV);
            SI->eraseFromParent();
            changed = true;
            continue;
          }
          if (match(TV, m_Zero()) && can_freely_invert(C)) {
            llvm::Value *InvC = do_freely_invert(C);
            llvm::Value *AndV = B.CreateAnd(InvC, FV);
            SI->replaceAllUsesWith(AndV);
            SI->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }

      /* 3b. De Morgan's Law:
       *     xor (or (xor A, true), B), true  -> and A, !B  (B freely invertible)
       *     xor (and (xor A, true), B), true -> or  A, !B  (B freely invertible) */
      llvm::Value *Inner = nullptr;
      if (match(&I, m_Not(m_Value(Inner))) && I.getType()->isIntegerTy(1) &&
          Inner->hasOneUse()) {
        auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(Inner);
        if (BO && (BO->getOpcode() == llvm::Instruction::Or ||
                   BO->getOpcode() == llvm::Instruction::And)) {
          llvm::Value *L = BO->getOperand(0);
          llvm::Value *R = BO->getOperand(1);
          llvm::Value *A = nullptr;
          llvm::Value *B = nullptr;
          bool a_is_lhs = false;
          if (match(L, m_Not(m_Value(A))) && can_freely_invert(R)) {
            B = R;
            a_is_lhs = true;
          } else if (match(R, m_Not(m_Value(A))) && can_freely_invert(L)) {
            B = L;
            a_is_lhs = false;
          }
          if (A && B) {
            bool both_not = match(L, m_Not(m_Value())) &&
                            match(R, m_Not(m_Value()));
            llvm::Value *InvB = do_freely_invert(B);
            llvm::Value *NewL = a_is_lhs ? A : InvB;
            llvm::Value *NewR = a_is_lhs ? InvB : A;
            if (both_not && llvm::isa<llvm::ICmpInst>(NewL) &&
                llvm::isa<llvm::FCmpInst>(NewR)) {
              std::swap(NewL, NewR);
            }
            llvm::IRBuilder<> Builder(&I);
            llvm::Value *NewV =
                (BO->getOpcode() == llvm::Instruction::Or)
                    ? Builder.CreateAnd(NewL, NewR)
                    : Builder.CreateOr(NewL, NewR);
            I.replaceAllUsesWith(NewV);
            I.eraseFromParent();
            changed = true;
            continue;
          }
        }
      }

      /* 3c. De Morgan on single-use `or/and (xor A, true), B` feeding a SelectInst
       *     or BranchInst condition (`freelyInvertAllUsersOf` 0x22608a0). */
      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          BO && (BO->getOpcode() == llvm::Instruction::Or ||
                 BO->getOpcode() == llvm::Instruction::And) &&
          BO->getType()->isIntegerTy(1) && BO->hasOneUse()) {
        llvm::User *OnlyU = *BO->user_begin();
        auto *UseSel = llvm::dyn_cast<llvm::SelectInst>(OnlyU);
        auto *UseBr = llvm::dyn_cast<llvm::BranchInst>(OnlyU);
        bool is_sel_cond = (UseSel && UseSel->getCondition() == BO);
        bool is_br_cond = (UseBr && UseBr->isConditional() && UseBr->getCondition() == BO);
        if (is_sel_cond || is_br_cond) {
          llvm::Value *L = BO->getOperand(0);
          llvm::Value *R = BO->getOperand(1);
          llvm::Value *A = nullptr;
          llvm::Value *B = nullptr;
          if (match(L, m_Not(m_Value(A))) && can_freely_invert(R)) {
            B = R;
          } else if (match(R, m_Not(m_Value(A))) && can_freely_invert(L)) {
            B = L;
          }
          if (A && B) {
            bool both_not = match(L, m_Not(m_Value())) &&
                            match(R, m_Not(m_Value()));
            llvm::Value *InvB = do_freely_invert(B);
            llvm::Value *NewL = A;
            llvm::Value *NewR = InvB;
            if (both_not && llvm::isa<llvm::ICmpInst>(NewL) &&
                llvm::isa<llvm::FCmpInst>(NewR)) {
              std::swap(NewL, NewR);
            }
            llvm::IRBuilder<> Builder(BO);
            llvm::Value *NewV =
                (BO->getOpcode() == llvm::Instruction::Or)
                    ? Builder.CreateAnd(NewL, NewR)
                    : Builder.CreateOr(NewL, NewR);
            BO->replaceAllUsesWith(NewV);
            if (is_sel_cond) {
              UseSel->swapValues();
            } else if (is_br_cond) {
              UseBr->swapSuccessors();
            }
            BO->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }
    }
  }
  return changed;
}

/* Transform 4: Safe llvm::simplifyInstruction + dead-instruction sweep. */
static bool simplify_and_sweep_dead(llvm::Function &F, const llvm::SimplifyQuery &SQ) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;
      if (llvm::isa<llvm::PHINode>(&I))
        continue;
      if (I.use_empty() && !I.mayHaveSideEffects() && !I.isTerminator()) {
        I.eraseFromParent();
        changed = true;
        continue;
      }
      /* Only apply strictly safe identity simplifications that never alter
       * Mali's custom canonicalization (bitcast(bitcast), xor(xor), select x,x). */
      if (llvm::isa<llvm::BitCastInst>(&I) || llvm::isa<llvm::SelectInst>(&I) ||
          (I.getOpcode() == llvm::Instruction::Xor && I.getType()->isIntegerTy(1))) {
        if (llvm::Value *V = llvm::simplifyInstruction(&I, SQ)) {
          I.replaceAllUsesWith(V);
          I.eraseFromParent();
          changed = true;
        }
      }
    }
  }
  return changed;
}

/* Transform 5 (Cluster A): Replace `select i1 C, TV, FV` with `TV` (or `FV`)
 * whenever every transitive same-BB pure use chain terminates exclusively in
 * the matching arm of `select i1 C, ...` instructions (foldSelectValueEquivalence). */
/* Direct 1-hop foldSelectValueEquivalence for `select C, BinOp(select C, A, B, X), D`
 * (and false arm) even when the inner select has multiple uses (6e94d979babc, c9347347d707). */
static bool fold_select_value_equiv_binop(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
      if (!BO || BO->use_empty())
        continue;
      /* Check if BO has at least one SelectInst operand Inner(Cond, T, F). */
      for (unsigned k = 0; k < 2; ++k) {
        auto *Inner = llvm::dyn_cast<llvm::SelectInst>(BO->getOperand(k));
        if (!Inner)
          continue;
        llvm::Value *Cond = Inner->getCondition();
        /* Verify every user of BO (directly or through a single-use BitCastInst)
         * is the same arm (true or false) of a SelectInst on Cond in BB. */
        int common_arm = -1;
        bool all_ok = true;
        auto *TermBr = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
        auto check_sel_use = [&](const llvm::Use &U) -> bool {
          auto *Outer = llvm::dyn_cast<llvm::SelectInst>(U.getUser());
          if (!Outer || Outer->getParent() != &BB || Outer->getCondition() != Cond)
            return false;
          int arm = -1;
          if (U.getOperandNo() == 1) arm = 0;
          else if (U.getOperandNo() == 2) arm = 1;
          else return false;
          /* If BB ends with `br i1 Cond, T, F` and Outer is used exclusively in
           * the single-predecessor successor for `arm`, dominating-branch select
           * elimination replaces Outer with BO before foldSelectValueEquivalence
           * would fire, so BO must keep its original Inner operand (d0625ed6). */
          if (TermBr && TermBr->isConditional() && TermBr->getCondition() == Cond &&
              TermBr->getSuccessor(0) != TermBr->getSuccessor(1) && !Outer->use_empty()) {
            llvm::BasicBlock *Succ = TermBr->getSuccessor(arm);
            if (Succ->getSinglePredecessor() == &BB) {
              bool all_in_succ = true;
              for (const llvm::User *OU : Outer->users()) {
                auto *OI = llvm::dyn_cast<llvm::Instruction>(OU);
                if (!OI || OI->getParent() != Succ || llvm::isa<llvm::PHINode>(OI)) {
                  all_in_succ = false;
                  break;
                }
              }
              if (all_in_succ)
                return false;
            }
          }
          if (common_arm == -1) common_arm = arm;
          else if (common_arm != arm) return false;
          return true;
        };
        bool has_direct_sel = false;
        for (const llvm::Use &U : BO->uses()) {
          if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(U.getUser());
              BC && BC->hasOneUse() && BC->getParent() == &BB) {
            if (!check_sel_use(*BC->use_begin())) {
              all_ok = false;
              break;
            }
          } else if (check_sel_use(U)) {
            has_direct_sel = true;
          } else {
            all_ok = false;
            break;
          }
        }
        if (all_ok && has_direct_sel && common_arm != -1) {
          BO->setOperand(k, (common_arm == 0) ? Inner->getTrueValue() : Inner->getFalseValue());
          changed = true;
        }
      }
    }
  }
  return changed;
}

static bool fold_select_under_same_cond(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI || !SI->hasOneUse())
        continue;
      if (!llvm::isa<llvm::Constant>(SI->getTrueValue()) &&
          !llvm::isa<llvm::Constant>(SI->getFalseValue()))
        continue;
      llvm::Value *Cond = SI->getCondition();

      bool saw_true = false;
      bool saw_false = false;
      bool ok = true;
      std::vector<llvm::Value *> queue;
      std::unordered_set<llvm::Value *> visited;
      queue.push_back(SI);
      visited.insert(SI);

      for (size_t qi = 0; qi < queue.size() && ok; ++qi) {
        if (visited.size() > 32) {
          ok = false;
          break;
        }
        llvm::Value *Cur = queue[qi];
        if (Cur->use_empty()) {
          ok = false;
          break;
        }
        for (llvm::Use &U : Cur->uses()) {
          auto *Usr = llvm::dyn_cast<llvm::Instruction>(U.getUser());
          if (!Usr || Usr->getParent() != &BB) {
            ok = false;
            break;
          }
          if (auto *LeafSel = llvm::dyn_cast<llvm::SelectInst>(Usr)) {
            if (LeafSel->getCondition() == Cond && U.getOperandNo() != 0) {
              if (U.getOperandNo() == 1)
                saw_true = true;
              else if (U.getOperandNo() == 2)
                saw_false = true;
              continue;
            }
          }
          /* First hop from SI must be a SelectInst or BinaryOperator with a Constant
           * operand (so foldOpIntoSelect fires before foldSelectValueEquivalence);
           * subsequent hops may traverse any pure arithmetic/cast/select. */
          if (Cur == SI) {
            auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(Usr);
            if (!BO || (!llvm::isa<llvm::Constant>(BO->getOperand(0)) &&
                        !llvm::isa<llvm::Constant>(BO->getOperand(1)))) {
              ok = false;
              break;
            }
          }
          if (Usr->mayHaveSideEffects() || Usr->isTerminator() ||
              llvm::isa<llvm::PHINode>(Usr) || llvm::isa<llvm::CallBase>(Usr) ||
              llvm::isa<llvm::BitCastInst>(Usr)) {
            ok = false;
            break;
          }
          if (visited.insert(Usr).second) {
            queue.push_back(Usr);
          }
        }
      }

      if (ok && (saw_true != saw_false)) {
        llvm::Value *Repl = saw_true ? SI->getTrueValue() : SI->getFalseValue();
        SI->replaceAllUsesWith(Repl);
        SI->eraseFromParent();
        changed = true;
      }
    }
  }
  return changed;
}

/* Transform 6 (Cluster D): SimplifyAssociativeOrCommutative for `or`:
 * `or (or X, ConstC), Y` (where inner `or` is single-use and `Y` is non-const)
 * -> `or (or X, Y), ConstC`. */
static bool reassociate_const_or(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!BO || BO->getOpcode() != llvm::Instruction::Or)
        continue;
      llvm::Value *Op0 = BO->getOperand(0);
      llvm::Value *Op1 = BO->getOperand(1);
      if (llvm::isa<llvm::Constant>(Op0) || llvm::isa<llvm::Constant>(Op1))
        continue;

      llvm::BinaryOperator *Inner = nullptr;
      llvm::Value *Other = nullptr;
      if (auto *B0 = llvm::dyn_cast<llvm::BinaryOperator>(Op0);
          B0 && B0->getOpcode() == llvm::Instruction::Or && B0->hasOneUse() &&
          B0->getParent() == &BB && llvm::isa<llvm::ConstantInt>(B0->getOperand(1))) {
        Inner = B0;
        Other = Op1;
      } else if (auto *B1 = llvm::dyn_cast<llvm::BinaryOperator>(Op1);
                 B1 && B1->getOpcode() == llvm::Instruction::Or && B1->hasOneUse() &&
                 B1->getParent() == &BB && llvm::isa<llvm::ConstantInt>(B1->getOperand(1)) &&
                 !llvm::isa<llvm::BinaryOperator>(Op0)) {
        Inner = B1;
        Other = Op0;
      }
      if (!Inner || llvm::isa<llvm::SelectInst>(Other))
        continue;

      llvm::Value *X = Inner->getOperand(0);
      llvm::Value *C = Inner->getOperand(1);
      llvm::IRBuilder<> B(BO);
      llvm::Value *NewInner = B.CreateOr(X, Other);
      llvm::Value *NewOuter = B.CreateOr(NewInner, C);
      BO->replaceAllUsesWith(NewOuter);
      BO->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

/* Transform 7 (Cluster G): Floating-point fneg/fmul/fcmp canonicalizations:
 *  - `fneg ConstantFP C` -> `-C`
 *  - `fmul [fmf] X, -1.0` -> `fneg [fmf] X`
 *  - `fcmp [fmf] Pred (fneg X), ConstantFP C` (1-use fneg) -> `fcmp [fmf] swap(Pred) X, -C`
 *  - `fneg (fadd [fmf] (fneg A), B)` (1-use fadd) -> `fsub [fmf] A, B` */
static bool fold_fneg_fmul_fcmp(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction &I = *It++;

      if (auto *UO = llvm::dyn_cast<llvm::UnaryOperator>(&I);
          UO && UO->getOpcode() == llvm::Instruction::FNeg) {
        if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(UO->getOperand(0))) {
          llvm::Constant *NegC = llvm::ConstantExpr::getFNeg(CFP);
          UO->replaceAllUsesWith(NegC);
          UO->eraseFromParent();
          changed = true;
          continue;
        }
        /* fneg (fadd (fneg A), B) -> fsub A, B */
        if (auto *Add = llvm::dyn_cast<llvm::BinaryOperator>(UO->getOperand(0));
            Add && Add->getOpcode() == llvm::Instruction::FAdd && Add->hasOneUse()) {
          llvm::Value *A = nullptr;
          llvm::Value *B = nullptr;
          if (auto *NegA = llvm::dyn_cast<llvm::UnaryOperator>(Add->getOperand(0));
              NegA && NegA->getOpcode() == llvm::Instruction::FNeg) {
            A = NegA->getOperand(0);
            B = Add->getOperand(1);
          } else if (auto *NegB = llvm::dyn_cast<llvm::UnaryOperator>(Add->getOperand(1));
                     NegB && NegB->getOpcode() == llvm::Instruction::FNeg) {
            A = NegB->getOperand(0);
            B = Add->getOperand(0);
          }
          if (A && B) {
            llvm::IRBuilder<> Builder(UO);
            Builder.setFastMathFlags(UO->getFastMathFlags());
            llvm::Value *Sub = Builder.CreateFSub(A, B);
            UO->replaceAllUsesWith(Sub);
            UO->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }

      /* fmul X, -1.0 -> fneg X; fmul (fneg X), ConstFP C (1-use fneg) -> fmul X, -C */
      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          BO && BO->getOpcode() == llvm::Instruction::FMul) {
        if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(BO->getOperand(1))) {
          if (CFP->isExactlyValue(-1.0)) {
            llvm::IRBuilder<> Builder(BO);
            Builder.setFastMathFlags(BO->getFastMathFlags());
            llvm::Value *Neg = Builder.CreateFNeg(BO->getOperand(0));
            BO->replaceAllUsesWith(Neg);
            BO->eraseFromParent();
            changed = true;
            continue;
          }
          if (auto *Neg = llvm::dyn_cast<llvm::UnaryOperator>(BO->getOperand(0));
              Neg && Neg->getOpcode() == llvm::Instruction::FNeg && Neg->hasOneUse()) {
            llvm::IRBuilder<> Builder(BO);
            Builder.setFastMathFlags(BO->getFastMathFlags());
            llvm::Constant *NegC = llvm::ConstantExpr::getFNeg(CFP);
            llvm::Value *NewMul = Builder.CreateFMul(Neg->getOperand(0), NegC);
            BO->replaceAllUsesWith(NewMul);
            BO->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }

      /* fcmp Pred (fneg X), ConstC -> fcmp swap(Pred) X, -ConstC */
      if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(&I)) {
        if (auto *Neg = llvm::dyn_cast<llvm::UnaryOperator>(FC->getOperand(0));
            Neg && Neg->getOpcode() == llvm::Instruction::FNeg && Neg->hasOneUse()) {
          if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(FC->getOperand(1))) {
            llvm::IRBuilder<> Builder(FC);
            Builder.setFastMathFlags(FC->getFastMathFlags());
            llvm::Constant *NegC = llvm::ConstantExpr::getFNeg(CFP);
            llvm::Value *NewFC =
                Builder.CreateFCmp(FC->getSwappedPredicate(), Neg->getOperand(0), NegC);
            FC->replaceAllUsesWith(NewFC);
            FC->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }
    }
  }
  return changed;
}

/* Transform 8: InstCombinerImpl::foldSelectOpOp (0x227d910) for BitCastInst.
 * Folds `select i1 C, (bitcast SrcTy A to DstTy), (bitcast SrcTy B to DstTy)`
 * when at least one bitcast arm is single-use and all users of the select are
 * reverse bitcasts back to SrcTy. */
static bool fold_select_bitcast_op_op(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI || SI->use_empty())
        continue;
      auto *BC1 = llvm::dyn_cast<llvm::BitCastInst>(SI->getTrueValue());
      auto *BC2 = llvm::dyn_cast<llvm::BitCastInst>(SI->getFalseValue());
      if (!BC1 || !BC2 || BC1->getSrcTy() != BC2->getSrcTy())
        continue;
      if (!BC1->hasOneUse() && !BC2->hasOneUse())
        continue;
      llvm::Type *SrcTy = BC1->getSrcTy();
      bool all_rev = true;
      std::unordered_set<llvm::BitCastInst *> rev_bcs;
      for (llvm::User *U : SI->users()) {
        auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
        if (!UBC || UBC->getDestTy() != SrcTy) {
          all_rev = false;
          break;
        }
        rev_bcs.insert(UBC);
      }
      if (!all_rev || rev_bcs.empty())
        continue;
      llvm::SelectInst *NewSel = llvm::SelectInst::Create(
          SI->getCondition(), BC1->getOperand(0), BC2->getOperand(0), "", SI);
      for (llvm::BitCastInst *UBC : rev_bcs) {
        UBC->replaceAllUsesWith(NewSel);
        UBC->eraseFromParent();
      }
      SI->eraseFromParent();
      return true;
    }
  }
  return changed;
}

/* Transform 9: InstCombinerImpl::foldOpIntoSelect for FPTruncInst / FPExtInst
 * when the select is single-use in the same BB and at least one arm is a
 * ConstantFP (e.g., `fptrunc float (select C, -1.0, %x) to half` ->
 * `select C, half -1.0, half (fptrunc %x)`). */
static bool fold_fptrunc_fpext_into_select(llvm::Function &F,
                                           bool do_trunc = true,
                                           bool do_ext = true) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *CI = llvm::dyn_cast<llvm::CastInst>(&*It++);
      if (!CI)
        continue;
      bool is_trunc = do_trunc && llvm::isa<llvm::FPTruncInst>(CI);
      bool is_ext = do_ext && llvm::isa<llvm::FPExtInst>(CI);
      if (!is_trunc && !is_ext)
        continue;
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(CI->getOperand(0));
      if (!SI || !SI->hasOneUse() || SI->getParent() != &BB)
        continue;
      llvm::Value *TV = SI->getTrueValue();
      llvm::Value *FV = SI->getFalseValue();
      auto *CT = llvm::dyn_cast<llvm::ConstantFP>(TV);
      auto *CF = llvm::dyn_cast<llvm::ConstantFP>(FV);
      /* Require >=1 constant arm for FPExt/FPTrunc (matching LLVM 15
       * InstCombinerImpl::foldOpIntoSelect for CastInst). Skip FPExt when a
       * non-constant arm is itself a SelectInst (chained half selects). */
      if (is_ext && ((!CT && !CF) || (CT && CF && !CI->hasOneUse()) ||
                     llvm::isa<llvm::SelectInst>(TV) ||
                     llvm::isa<llvm::SelectInst>(FV)))
        continue;
      if (is_trunc && !CT && !CF)
        continue;
      llvm::Type *DstTy = CI->getDestTy();
      llvm::IRBuilder<> B(CI);
      llvm::Value *NewT =
          CT ? llvm::ConstantExpr::getCast(CI->getOpcode(), CT, DstTy)
             : B.CreateCast(CI->getOpcode(), TV, DstTy);
      llvm::Value *NewF =
          CF ? llvm::ConstantExpr::getCast(CI->getOpcode(), CF, DstTy)
             : B.CreateCast(CI->getOpcode(), FV, DstTy);
      llvm::SelectInst *NewSel =
          llvm::SelectInst::Create(SI->getCondition(), NewT, NewF, "", CI);
      CI->replaceAllUsesWith(NewSel);
      CI->eraseFromParent();
      if (SI->use_empty())
        SI->eraseFromParent();
      return true;
    }
  }
  return changed;
}

/* Helper: recursively check whether `V` is guaranteed non-negative (>= 0.0 or NaN),
 * matching LLVM 15 `cannotBeOrderedLessThanZero` (ValueTracking.cpp). */
static bool cannot_be_ordered_lt_zero(const llvm::Value *V, unsigned depth = 0) {
  if (!V || depth > 6)
    return false;
  if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(V)) {
    return !CFP->isNegative() || CFP->isZero();
  }
  if (auto *II = llvm::dyn_cast<llvm::IntrinsicInst>(V)) {
    switch (II->getIntrinsicID()) {
    case llvm::Intrinsic::fabs:
      return true;
    case llvm::Intrinsic::maxnum:
      return cannot_be_ordered_lt_zero(II->getArgOperand(0), depth + 1) ||
             cannot_be_ordered_lt_zero(II->getArgOperand(1), depth + 1);
    case llvm::Intrinsic::minnum:
      return cannot_be_ordered_lt_zero(II->getArgOperand(0), depth + 1) &&
             cannot_be_ordered_lt_zero(II->getArgOperand(1), depth + 1);
    default:
      return false;
    }
  }
  if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(V)) {
    return cannot_be_ordered_lt_zero(SI->getTrueValue(), depth + 1) &&
           cannot_be_ordered_lt_zero(SI->getFalseValue(), depth + 1);
  }
  if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(V)) {
    if (auto *InnerSel = llvm::dyn_cast<llvm::SelectInst>(BC->getOperand(0))) {
      auto *B1 = llvm::dyn_cast<llvm::BitCastInst>(InnerSel->getTrueValue());
      auto *B2 = llvm::dyn_cast<llvm::BitCastInst>(InnerSel->getFalseValue());
      if (B1 && B2 && B1->getSrcTy() == BC->getDestTy() && B2->getSrcTy() == BC->getDestTy()) {
        return cannot_be_ordered_lt_zero(B1->getOperand(0), depth + 1) &&
               cannot_be_ordered_lt_zero(B2->getOperand(0), depth + 1);
      }
    }
  }
  return false;
}

static bool is_bitcast_or_bitcast_select(const llvm::Value *V, llvm::Type *SrcTy,
                                         unsigned depth = 0,
                                         const llvm::Instruction *BeforeCtx = nullptr) {
  if (!V || depth > 3)
    return false;
  if (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(V)) {
    if (BC->getSrcTy() != SrcTy)
      return false;
    if (depth > 0 && BeforeCtx && !BC->hasOneUse()) {
      /* Check if BC still has another live user when BeforeCtx (the SelectInst)
       * is visited in LLVM 15 forward RPO order. A PHINode in an earlier block
       * with a BitCast user to SrcTy, or an earlier same-condition SelectInst
       * in the same block, has already folded and dropped its use of BC. */
      const llvm::BasicBlock *CtxBB = BeforeCtx->getParent();
      const llvm::Function *Fn = CtxBB->getParent();
      auto bb_precedes = [&](const llvm::BasicBlock *A, const llvm::BasicBlock *B) {
        if (A == B) return false;
        for (const auto &BB : *Fn) {
          if (&BB == A) return true;
          if (&BB == B) return false;
        }
        return false;
      };
      const auto *CtxSel = llvm::dyn_cast<llvm::SelectInst>(BeforeCtx);
      for (const llvm::User *U : BC->users()) {
        if (U == BeforeCtx)
          continue;
        if (auto *UPN = llvm::dyn_cast<llvm::PHINode>(U)) {
          if (bb_precedes(UPN->getParent(), CtxBB)) {
            bool phi_has_bc = false;
            for (const llvm::User *PU : UPN->users()) {
              if (auto *PBC = llvm::dyn_cast<llvm::BitCastInst>(PU);
                  PBC && PBC->getDestTy() == SrcTy) {
                phi_has_bc = true;
                break;
              }
            }
            if (phi_has_bc)
              continue;
          }
        }
        if (CtxSel) {
          if (auto *USI = llvm::dyn_cast<llvm::SelectInst>(U);
              USI && USI->getParent() == CtxBB && USI->comesBefore(BeforeCtx) &&
              USI->getCondition() == CtxSel->getCondition()) {
            continue;
          }
        }
        return false;
      }
    }
    return true;
  }
  if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(V))
    return is_bitcast_or_bitcast_select(SI->getTrueValue(), SrcTy, depth + 1,
                                         BeforeCtx ? SI : nullptr) &&
           is_bitcast_or_bitcast_select(SI->getFalseValue(), SrcTy, depth + 1,
                                         BeforeCtx ? SI : nullptr);
  if (BeforeCtx) {
    if (auto *PN = llvm::dyn_cast<llvm::PHINode>(V)) {
      if (PN->getNumIncomingValues() == 0)
        return false;
      /* Check if PN has a BitCastInst user to SrcTy that precedes BeforeCtx
       * (either in a different block or earlier in the same block), so LLVM 15's
       * forward RPO scan already folded PN before visiting BeforeCtx. */
      bool has_earlier_bc = false;
      for (const llvm::User *U : PN->users()) {
        auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
        if (!UBC || UBC->getDestTy() != SrcTy)
          continue;
        if (UBC->getParent() != BeforeCtx->getParent() || UBC->comesBefore(BeforeCtx)) {
          has_earlier_bc = true;
          break;
        }
      }
      if (!has_earlier_bc)
        return false;
      if (depth > 0) {
        unsigned non_bc_uses = 0;
        for (const llvm::User *U : PN->users()) {
          auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
          if (UBC && UBC->getDestTy() == SrcTy)
            continue;
          if (++non_bc_uses > 1)
            return false;
        }
      }
      for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
        const llvm::Value *IV = PN->getIncomingValue(i);
        if (llvm::isa<llvm::Constant>(IV))
          continue;
        if (!is_bitcast_or_bitcast_select(IV, SrcTy, depth + 1, nullptr))
          return false;
      }
      return true;
    }
  }
  return false;
}

/* Pre-pass (`PYLLVM_NEWPM_MALI_IC_PRE`): LLVM 15 `getComplexity` canonicalization
 * on `fmul` before `bitcast(select)` folds away: BitCastInst (complexity 2) on
 * LHS vs CallInst/BinaryOperator/SelectInst/PHINode/ExtractElementInst (3) on RHS. */
static llvm::Value *match_not_i1(llvm::Value *V) {
  auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(V);
  if (!BO || BO->getOpcode() != llvm::Instruction::Xor)
    return nullptr;
  if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
      CI && CI->isOne())
    return BO->getOperand(0);
  if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(0));
      CI && CI->isOne())
    return BO->getOperand(1);
  return nullptr;
}

/* SimplifySelectInst: `select !C, A, (select C, B, X)` -> `select C, B, A`
 * (and symmetric forms) + recursively erase ONLY instructions made dead by
 * the dropped select/condition operands (never touching unrelated dead IR). */
/* InstCombinerImpl::foldSelectValueEquivalence for the common MaliIC pattern:
 *   %s1  = select i1 %C, float %A, float %B
 *   %op  = fmul float %K, %s1     (or %s1, %K) -- single-use -> bitcast -> %s2
 *   %bc1 = bitcast float %op to i32
 *   %bc2 = bitcast float %s1 to i32
 *   %s2  = select i1 %C, i32 %bc1, i32 %bc2   (or float select without bitcasts)
 * Inside the true arm of %s2, %C is true so %s1 == %A; replacing %s1 with %A
 * in %op drops %s1's second use so %bc2/%s1 fold cleanly with %s2. */
static bool fold_select_arm_binop_equivalence(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *S2 = llvm::dyn_cast<llvm::SelectInst>(&I);
      if (!S2)
        continue;
      llvm::Value *C = S2->getCondition();
      for (int arm = 0; arm < 2; ++arm) {
        auto *ArmBC = llvm::dyn_cast<llvm::BitCastInst>(
            (arm == 0) ? S2->getTrueValue() : S2->getFalseValue());
        auto *OtherBC = llvm::dyn_cast<llvm::BitCastInst>(
            (arm == 0) ? S2->getFalseValue() : S2->getTrueValue());
        if (!ArmBC || !ArmBC->hasOneUse() || !OtherBC)
          continue;
        auto *OtherSI = llvm::dyn_cast<llvm::SelectInst>(OtherBC->getOperand(0));
        if (!OtherSI || OtherSI->getCondition() != C)
          continue;
        llvm::Value *PassArm = (arm == 0) ? OtherSI->getFalseValue() : OtherSI->getTrueValue();
        if (llvm::isa<llvm::Constant>(PassArm))
          continue;
        llvm::Value *ArmCore = ArmBC->getOperand(0);
        auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(ArmCore);
        if (!BO || !BO->hasOneUse())
          continue;
        llvm::Value *Repl = (arm == 0) ? OtherSI->getTrueValue() : OtherSI->getFalseValue();
        bool replaced = false;
        for (unsigned oi = 0; oi < 2; ++oi) {
          if (BO->getOperand(oi) == OtherSI) {
            BO->setOperand(oi, Repl);
            replaced = true;
          }
        }
        if (replaced)
          changed = true;
      }
    }
  }
  return changed;
}

/* InstCombinerImpl::visitSExt + visitCallInst(llvm.abs) on multi-use power-of-2
 * bit tests:
 *   %and = and i32 %X, (1<<K)   [multi-use, 1 <= K <= 30]
 *   %ic  = icmp ne/sgt i32 %and, 0
 *   %se  = sext i1 %ic to i32   (or select i1 %ic, i32 -1, i32 0)
 *   -> %shl = shl nuw i32 %and, (31-K); %ashr = ashr exact i32 %shl, 31
 * And `llvm.abs.i32(sub 0, %x, false)` -> `llvm.abs.i32(%x, false)`. */
static bool fold_multiuse_pow2_sext_abs(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      llvm::Instruction *Inst = &*It++;
      llvm::Value *Cond = nullptr;
      if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(Inst)) {
        if (SE->getSrcTy()->isIntegerTy(1) && SE->getDestTy()->isIntegerTy(32))
          Cond = SE->getOperand(0);
      } else if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(Inst)) {
        if (SI->getType()->isIntegerTy(32)) {
          auto *TC = llvm::dyn_cast<llvm::ConstantInt>(SI->getTrueValue());
          auto *FC = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
          if (TC && FC && TC->isAllOnesValue() && FC->isZero())
            Cond = SI->getCondition();
        }
      }
      if (!Cond)
        continue;
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(Cond);
      if (!IC || !IC->hasOneUse())
        continue;
      auto Pred = IC->getPredicate();
      if (Pred != llvm::ICmpInst::ICMP_NE && Pred != llvm::ICmpInst::ICMP_SGT)
        continue;
      auto *CZ = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!CZ || !CZ->isZero())
        continue;
      auto *AndI = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
      if (!AndI || AndI->getOpcode() != llvm::Instruction::And || AndI->hasOneUse())
        continue;
      auto *Mask = llvm::dyn_cast<llvm::ConstantInt>(AndI->getOperand(1));
      if (!Mask || Mask->getBitWidth() != 32)
        continue;
      uint32_t mval = static_cast<uint32_t>(Mask->getZExtValue());
      if (mval == 0 || (mval & (mval - 1)) != 0 || mval == 1 || mval == 0x80000000u)
        continue;
      unsigned bit = __builtin_ctz(mval);
      unsigned shamt = 31 - bit;
      llvm::IRBuilder<> B(Inst);
      auto *Shl = llvm::cast<llvm::BinaryOperator>(
          B.CreateShl(AndI, llvm::ConstantInt::get(Inst->getType(), shamt), "", /*HasNUW=*/true));
      auto *AShr = llvm::cast<llvm::BinaryOperator>(
          B.CreateAShr(Shl, llvm::ConstantInt::get(Inst->getType(), 31), "", /*IsExact=*/true));
      Inst->replaceAllUsesWith(AShr);
      Inst->eraseFromParent();
      if (IC->use_empty()) {
        if (&*It == IC) ++It;
        IC->eraseFromParent();
      }
      changed = true;
    }
  }
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *CI = llvm::dyn_cast<llvm::CallInst>(&*It++);
      if (!CI || CI->getIntrinsicID() != llvm::Intrinsic::abs)
        continue;
      auto *Sub = llvm::dyn_cast<llvm::BinaryOperator>(CI->getArgOperand(0));
      if (!Sub || Sub->getOpcode() != llvm::Instruction::Sub)
        continue;
      auto *CZ = llvm::dyn_cast<llvm::ConstantInt>(Sub->getOperand(0));
      auto *IntMinPoison = llvm::dyn_cast<llvm::ConstantInt>(CI->getArgOperand(1));
      llvm::Value *SubOp = Sub->getOperand(1);
      bool subop_ok = false;
      if (auto *BOp = llvm::dyn_cast<llvm::BinaryOperator>(SubOp);
          BOp && BOp->getOpcode() == llvm::Instruction::AShr) {
        subop_ok = true;
      } else if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(SubOp); SI && !SI->hasOneUse()) {
        auto *TC = llvm::dyn_cast<llvm::ConstantInt>(SI->getTrueValue());
        auto *FC = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
        bool is_and1_cond = false;
        if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(SI->getCondition())) {
          if (auto *C0 = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1)); C0 && C0->isZero()) {
            if (auto *AI = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
                AI && AI->getOpcode() == llvm::Instruction::And) {
              if (auto *M = llvm::dyn_cast<llvm::ConstantInt>(AI->getOperand(1)); M && M->isOne())
                is_and1_cond = true;
            }
          }
        }
        if (!is_and1_cond && TC && FC && ((TC->isAllOnesValue() && FC->isZero()) ||
                                          (FC->isAllOnesValue() && TC->isZero())))
          subop_ok = true;
      }
      if (CZ && CZ->isZero() && IntMinPoison && IntMinPoison->isZero() && subop_ok) {
        CI->setArgOperand(0, SubOp);
        if (Sub->use_empty()) {
          if (&*It == Sub) ++It;
          Sub->eraseFromParent();
        }
        changed = true;
      }
    }
  }
  /* InstCombinerImpl::visitAShr / SimplifyDemandedBits:
   * ashr [exact] (and iN X, INT_MIN), N-1 -> ashr iN X, N-1 (sign bit only). */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *AShr = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!AShr || AShr->getOpcode() != llvm::Instruction::AShr)
        continue;
      auto *ShAmt = llvm::dyn_cast<llvm::ConstantInt>(AShr->getOperand(1));
      unsigned BW = AShr->getType()->getIntegerBitWidth();
      if (!ShAmt || ShAmt->getZExtValue() != BW - 1)
        continue;
      auto *AndI = llvm::dyn_cast<llvm::BinaryOperator>(AShr->getOperand(0));
      if (!AndI || AndI->getOpcode() != llvm::Instruction::And)
        continue;
      auto *Mask = llvm::dyn_cast<llvm::ConstantInt>(AndI->getOperand(1));
      if (!Mask || !Mask->isMinValue(/*isSigned=*/true))
        continue;
      AShr->setOperand(0, AndI->getOperand(0));
      AShr->setIsExact(false);
      if (AndI->use_empty()) {
        if (&*It == AndI) ++It;
        AndI->eraseFromParent();
      }
      changed = true;
    }
  }
  return changed;
}

static bool simplify_complementary_selects(llvm::Function &F) {
  bool changed = false;
  llvm::SmallVector<llvm::Instruction *, 16> dead_wl;
  auto push_if_inst = [&](llvm::Value *V) {
    if (auto *I = llvm::dyn_cast<llvm::Instruction>(V))
      dead_wl.push_back(I);
  };
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI)
        continue;
      llvm::Value *C = SI->getCondition();
      llvm::Value *NotC = match_not_i1(C);
      llvm::Value *TV = SI->getTrueValue();
      llvm::Value *FV = SI->getFalseValue();
      if (auto *FBC = llvm::dyn_cast<llvm::BitCastInst>(FV)) {
        if (auto *FSI = llvm::dyn_cast<llvm::SelectInst>(FBC->getOperand(0));
            FSI && FSI->hasOneUse() && FSI->getCondition() == C) {
          if (auto *InnerBC = llvm::dyn_cast<llvm::BitCastInst>(FSI->getFalseValue());
              InnerBC && InnerBC->getSrcTy() == SI->getType()) {
            /* select C, A, (bitcast (select C, X, (bitcast B))) -> select C, A, B */
            SI->setFalseValue(InnerBC->getOperand(0));
            push_if_inst(FBC);
            changed = true;
            continue;
          }
        }
        if (auto *FSI = llvm::dyn_cast<llvm::SelectInst>(FBC->getOperand(0));
            SI->hasOneUse() && FSI && FSI->hasOneUse() &&
            FSI->getParent() == SI->getParent() && NotC &&
            FSI->getCondition() == NotC) {
          /* select !X, A, (bitcast (select X, ConstFP B, dead)) -> select X, bitcast(B), A */
          if (auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(FSI->getTrueValue());
              CFP && SI->getType()->isIntegerTy(32) && CFP->getType()->isFloatTy()) {
            uint32_t bits = static_cast<uint32_t>(
                CFP->getValueAPF().bitcastToAPInt().getZExtValue());
            SI->setCondition(NotC);
            SI->setTrueValue(llvm::ConstantInt::get(SI->getType(), bits));
            SI->setFalseValue(TV);
            push_if_inst(C);
            push_if_inst(FBC);
            changed = true;
            continue;
          }
        }
      }
      if (auto *FSI = llvm::dyn_cast<llvm::SelectInst>(FV)) {
        if (FSI->getCondition() == C) {
          /* SimplifySelectInst: select C, A, (select C, dead, B) -> select C, A, B */
          SI->setFalseValue(FSI->getFalseValue());
          push_if_inst(FSI);
          changed = true;
          continue;
        }
        if (NotC && FSI->getCondition() == NotC) {
          /* SimplifySelectInst: select !X, A, (select X, B, dead):
           * If !X has a single use (this select), preserve !X so visitXor can
           * invert a single-use icmp/fcmp; if !X has multiple uses, canonicalize
           * this select to `select X, B, A` (matching InstCombine visitSelectInst). */
          if (C->hasOneUse()) {
            SI->setFalseValue(FSI->getTrueValue());
          } else {
            SI->setCondition(NotC);
            SI->setTrueValue(FSI->getTrueValue());
            SI->setFalseValue(TV);
            push_if_inst(C);
          }
          push_if_inst(FSI);
          changed = true;
          continue;
        }
        if (llvm::Value *FNot = match_not_i1(FSI->getCondition()); FNot && FNot == C) {
          /* select C, A, (select !C, B, dead) -> select C, A, B (when C is false, !C is true) */
          SI->setFalseValue(FSI->getTrueValue());
          push_if_inst(FSI);
          changed = true;
          continue;
        }
      }
      if (auto *TSI = llvm::dyn_cast<llvm::SelectInst>(TV)) {
        if (TSI->getCondition() == C) {
          /* SimplifySelectInst: select C, (select C, A, dead), B -> select C, A, B */
          SI->setTrueValue(TSI->getTrueValue());
          push_if_inst(TSI);
          changed = true;
          continue;
        }
        if (NotC && TSI->getCondition() == NotC) {
          /* select !X, (select X, dead, B), A -> select !X, B, A */
          SI->setTrueValue(TSI->getFalseValue());
          push_if_inst(TSI);
          changed = true;
          continue;
        }
        if (llvm::Value *TNot = match_not_i1(TSI->getCondition()); TNot && TNot == C) {
          /* select C, (select !C, dead, B), A -> select C, B, A */
          SI->setTrueValue(TSI->getFalseValue());
          push_if_inst(TSI);
          changed = true;
          continue;
        }
      }
    }
  }
  llvm::SmallPtrSet<llvm::Instruction *, 32> erased;
  while (!dead_wl.empty()) {
    llvm::Instruction *I = dead_wl.pop_back_val();
    if (erased.count(I))
      continue;
    if (I->use_empty() && !I->mayHaveSideEffects() && !I->isTerminator() &&
        !llvm::isa<llvm::CallBase>(I)) {
      for (unsigned k = 0; k < I->getNumOperands(); ++k) {
        if (auto *OpI = llvm::dyn_cast<llvm::Instruction>(I->getOperand(k)))
          dead_wl.push_back(OpI);
      }
      erased.insert(I);
      I->eraseFromParent();
    }
  }
  return changed;
}

static bool fold_select_of_select_native(llvm::Function &F);

/* InstCombinerImpl::visitFNeg on single-use fmul chains:
 * `fneg [fmf] (fmul X, Y)` -> `fmul [fmf|orig] (fneg [fmf] X), Y` (recursing into
 * single-use LHS fmul, swapping operands when Y has higher complexity e.g. CallInst). */
static bool fold_fneg_of_fmul_native(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *UO = llvm::dyn_cast<llvm::UnaryOperator>(&*It++);
      if (!UO || UO->getOpcode() != llvm::Instruction::FNeg)
        continue;
      auto *Mul = llvm::dyn_cast<llvm::BinaryOperator>(UO->getOperand(0));
      if (!Mul || Mul->getOpcode() != llvm::Instruction::FMul || !Mul->hasOneUse())
        continue;
      if (Mul->getParent() != UO->getParent())
        continue;
      /* Walk down single-use LHS fmul chain to find root operand to negate. */
      llvm::SmallVector<llvm::BinaryOperator *, 4> chain;
      llvm::BinaryOperator *Cur = Mul;
      while (Cur && Cur->getOpcode() == llvm::Instruction::FMul &&
             Cur->hasOneUse() && Cur->getParent() == UO->getParent()) {
        chain.push_back(Cur);
        auto *LHS = llvm::dyn_cast<llvm::BinaryOperator>(Cur->getOperand(0));
        if (LHS && LHS->getOpcode() == llvm::Instruction::FMul &&
            LHS->hasOneUse() && LHS->getParent() == UO->getParent()) {
          Cur = LHS;
        } else {
          break;
        }
      }
      llvm::BinaryOperator *Bottom = chain.back();
      /* In LLVM 15 forward RPO order, visitFMul(Bottom) runs before visitFNeg(UO)
       * and commutes a BitCastInst LHS (complexity 2) past a CallInst RHS
       * (complexity 3) when the BitCastInst will not fold to SelectInst/PHINode. */
      if (auto *LBC = llvm::dyn_cast<llvm::BitCastInst>(Bottom->getOperand(0));
          LBC && llvm::isa<llvm::CallInst>(Bottom->getOperand(1))) {
        bool will_fold = false;
        if (auto *LSel = llvm::dyn_cast<llvm::SelectInst>(LBC->getOperand(0))) {
          llvm::Value *ST = LSel->getTrueValue();
          llvm::Value *SF = LSel->getFalseValue();
          llvm::Type *DestTy = LBC->getDestTy();
          bool has_su =
              llvm::isa<llvm::Constant>(ST) || llvm::isa<llvm::Constant>(SF) ||
              (llvm::isa<llvm::BitCastInst>(ST) && ST->hasOneUse()) ||
              (llvm::isa<llvm::BitCastInst>(SF) && SF->hasOneUse());
          if (has_su &&
              (llvm::isa<llvm::Constant>(ST) || is_bitcast_or_bitcast_select(ST, DestTy)) &&
              (llvm::isa<llvm::Constant>(SF) || is_bitcast_or_bitcast_select(SF, DestTy)))
            will_fold = true;
        }
        if (!will_fold)
          Bottom->swapOperands();
      }
      llvm::Value *Leaf = Bottom->getOperand(0);
      /* Position new fneg and rewritten fmul chain at UO (InstCombine Builder
       * insertion point for visitFNeg), preserving exact instruction order. */
      llvm::IRBuilder<> B(UO);
      auto *NewNeg = llvm::cast<llvm::Instruction>(B.CreateFNeg(Leaf));
      NewNeg->copyFastMathFlags(UO);
      Bottom->setOperand(0, NewNeg);
      /* Swap operands if RHS is a CallInst (complexity 3 > FNeg complexity 2). */
      if (llvm::isa<llvm::CallInst>(Bottom->getOperand(1))) {
        Bottom->swapOperands();
      }
      llvm::FastMathFlags neg_fmf = UO->getFastMathFlags();
      for (auto ItC = chain.rbegin(); ItC != chain.rend(); ++ItC) {
        llvm::BinaryOperator *M = *ItC;
        llvm::FastMathFlags mf = M->getFastMathFlags();
        mf |= neg_fmf;
        M->setFastMathFlags(mf);
        M->moveBefore(UO);
      }
      UO->replaceAllUsesWith(Mul);
      UO->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

/* Mirror MaliInstCombiner's logical-or + not + select lowering:
 * When `%s = select i1 %a, i1 true, i1 %b` (non-poison %b, >=2 uses) feeds
 * `%n = xor i1 %s, true` whose sole user is `select i1 %n, %tv, %fv`,
 * MaliIC lowers `%s` to `or i1 %a, %b` and separately inverts `%n` into a
 * fresh `or i1 %a, %b` while swapping the outer select arms (without CSE, so
 * nested same-condition select simplification does not fire). */
static bool fold_logical_or_not_select(llvm::Function &F) {
  using namespace llvm::PatternMatch;
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI || !SI->getType()->isIntegerTy(1) || SI->use_empty() || SI->hasOneUse())
        continue;
      if (!match(SI->getTrueValue(), m_One()))
        continue;
      llvm::Value *A = SI->getCondition();
      llvm::Value *B = SI->getFalseValue();
      auto *FC = llvm::dyn_cast<llvm::FCmpInst>(B);
      if (!FC || FC->hasNoInfs())
        continue;
      llvm::Instruction *NotUser = nullptr;
      llvm::SelectInst *OuterSel = nullptr;
      for (llvm::User *U : SI->users()) {
        auto *UI = llvm::dyn_cast<llvm::Instruction>(U);
        llvm::Value *Inner = nullptr;
        if (UI && match(UI, m_Not(m_Value(Inner))) && Inner == SI && UI->hasOneUse()) {
          if (auto *OS = llvm::dyn_cast<llvm::SelectInst>(*UI->user_begin());
              OS && OS->getCondition() == UI) {
            NotUser = UI;
            OuterSel = OS;
            break;
          }
        }
      }
      if (!NotUser || !OuterSel)
        continue;
      if (auto *IC = llvm::dyn_cast<llvm::ICmpInst>(A);
          IC && IC->getPredicate() == llvm::ICmpInst::ICMP_UGT &&
          match(IC->getOperand(1), m_Zero()) && IC->hasOneUse()) {
        IC->setPredicate(llvm::ICmpInst::ICMP_NE);
      }
      llvm::IRBuilder<> B1(SI);
      llvm::Value *Or1 = B1.CreateOr(A, B);
      llvm::IRBuilder<> B2(NotUser);
      llvm::Value *Or2 = B2.CreateOr(A, B);
      OuterSel->setCondition(Or2);
      llvm::Value *OldT = OuterSel->getTrueValue();
      llvm::Value *OldF = OuterSel->getFalseValue();
      OuterSel->setTrueValue(OldF);
      OuterSel->setFalseValue(OldT);
      SI->replaceAllUsesWith(Or1);
      if (NotUser->use_empty()) {
        if (It != BB.end() && &*It == NotUser)
          ++It;
        NotUser->eraseFromParent();
      }
      SI->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

/* Fold `xor i1 %phi, true` and `select i1 %phi, ConstantFP C1, ConstantFP C2`
 * into `%phi` (mirroring LLVM 15 `InstCombinerImpl::foldOpIntoPhi`) when
 * `%phi` is single-use in the same block and has at most one non-constant
 * incoming value whose predecessor has a single successor (or is already a
 * `xor i1 %x, true` that cancels). */
static bool fold_xor_select_into_phi(llvm::Function &F) {
  bool any_changed = false;
  for (int pass = 0; pass < 2; ++pass) {
    bool changed = false;
    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        llvm::Instruction *I = &*It++;
        if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(I)) {
          if (BO->getOpcode() != llvm::Instruction::Xor ||
              !BO->getType()->isIntegerTy(1))
            continue;
          auto *C = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
          auto *PN = llvm::dyn_cast<llvm::PHINode>(BO->getOperand(0));
          if (!C || !C->isOne() || !PN || PN->getParent() != &BB ||
              !PN->hasOneUse())
            continue;
          if (BO->hasOneUse()) {
            llvm::User *OnlyU = *BO->user_begin();
            if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(OnlyU);
                SI && SI->getCondition() == BO)
              continue;
            if (auto *Br = llvm::dyn_cast<llvm::BranchInst>(OnlyU);
                Br && Br->isConditional() && Br->getCondition() == BO)
              continue;
          }
          unsigned non_const = 0;
          bool ok = true;
          for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
            llvm::Value *V = PN->getIncomingValue(i);
            if (llvm::isa<llvm::ConstantInt>(V))
              continue;
            ++non_const;
            if (non_const > 1) {
              ok = false;
              break;
            }
            if (!match_not_i1(V)) {
              llvm::BasicBlock *Pred = PN->getIncomingBlock(i);
              if (!Pred || !Pred->getTerminator() ||
                  Pred->getTerminator()->getNumSuccessors() != 1) {
                ok = false;
                break;
              }
            }
          }
          if (!ok || non_const == 0)
            continue;
          llvm::LLVMContext &Ctx = F.getContext();
          for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
            llvm::Value *V = PN->getIncomingValue(i);
            if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(V)) {
              PN->setIncomingValue(
                  i, llvm::ConstantInt::get(Ctx, ~CI->getValue()));
            } else if (llvm::Value *Inner = match_not_i1(V)) {
              PN->setIncomingValue(i, Inner);
              if (auto *VI = llvm::dyn_cast<llvm::Instruction>(V);
                  VI && VI->use_empty())
                VI->eraseFromParent();
            } else {
              llvm::BasicBlock *Pred = PN->getIncomingBlock(i);
              llvm::Value *Inv = llvm::BinaryOperator::CreateXor(
                  V, llvm::ConstantInt::getTrue(Ctx), "",
                  Pred->getTerminator());
              PN->setIncomingValue(i, Inv);
            }
          }
          BO->replaceAllUsesWith(PN);
          BO->eraseFromParent();
          changed = true;
          continue;
        }
        if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(I)) {
          auto *PN = llvm::dyn_cast<llvm::PHINode>(SI->getCondition());
          auto *CT = llvm::dyn_cast<llvm::ConstantFP>(SI->getTrueValue());
          auto *CF = llvm::dyn_cast<llvm::ConstantFP>(SI->getFalseValue());
          if (!PN || !CT || !CF || PN->getParent() != &BB || !PN->hasOneUse())
            continue;
          unsigned non_const = 0;
          bool ok = true;
          for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
            llvm::Value *V = PN->getIncomingValue(i);
            if (llvm::isa<llvm::ConstantInt>(V))
              continue;
            ++non_const;
            if (non_const > 1) {
              ok = false;
              break;
            }
            llvm::BasicBlock *Pred = PN->getIncomingBlock(i);
            if (!Pred || !Pred->getTerminator() ||
                Pred->getTerminator()->getNumSuccessors() != 1) {
              ok = false;
              break;
            }
          }
          if (!ok || non_const == 0)
            continue;
          auto *NewPN = llvm::PHINode::Create(
              CT->getType(), PN->getNumIncomingValues(), "", PN);
          for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
            llvm::Value *V = PN->getIncomingValue(i);
            llvm::BasicBlock *Pred = PN->getIncomingBlock(i);
            if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(V)) {
              NewPN->addIncoming(CI->isOne() ? CT : CF, Pred);
            } else {
              auto *PredSel = llvm::SelectInst::Create(
                  V, CT, CF, "", Pred->getTerminator());
              NewPN->addIncoming(PredSel, Pred);
            }
          }
          SI->replaceAllUsesWith(NewPN);
          SI->eraseFromParent();
          PN->eraseFromParent();
          changed = true;
        }
      }
    }
    if (!changed)
      break;
    any_changed = true;
  }
  return any_changed;
}

/* Fold `icmp eq/ne iN (sub 0, (sext i1 %A to iN)), (sub 0, (sext i1 %B to iN))`
 * (mirroring LLVM 15 `visitICmpInst` neg-neg + sext-sext -> `icmp eq/ne i1` ->
 * `xor i1`). */
static bool fold_icmp_neg_sext_i1(llvm::Function &F) {
  auto match_neg_sext_i1 = [](llvm::Value *V, llvm::SExtInst *&OutSext,
                              llvm::BinaryOperator *&OutSub) -> llvm::Value * {
    auto *Sub = llvm::dyn_cast<llvm::BinaryOperator>(V);
    if (!Sub || Sub->getOpcode() != llvm::Instruction::Sub)
      return nullptr;
    auto *Zero = llvm::dyn_cast<llvm::ConstantInt>(Sub->getOperand(0));
    auto *Sext = llvm::dyn_cast<llvm::SExtInst>(Sub->getOperand(1));
    if (!Zero || !Zero->isZero() || !Sext ||
        !Sext->getSrcTy()->isIntegerTy(1))
      return nullptr;
    OutSub = Sub;
    OutSext = Sext;
    return Sext->getOperand(0);
  };
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
      if (!IC || !IC->isEquality())
        continue;
      llvm::SExtInst *LSext = nullptr, *RSext = nullptr;
      llvm::BinaryOperator *LSub = nullptr, *RSub = nullptr;
      llvm::Value *LA = match_neg_sext_i1(IC->getOperand(0), LSext, LSub);
      llvm::Value *RB = match_neg_sext_i1(IC->getOperand(1), RSext, RSub);
      if (!LA || !RB)
        continue;
      llvm::Value *Res = nullptr;
      if (IC->getPredicate() == llvm::ICmpInst::ICMP_NE) {
        Res = llvm::BinaryOperator::CreateXor(LA, RB, "", IC);
      } else {
        llvm::Value *NotLA = nullptr;
        if (auto *FC = llvm::dyn_cast<llvm::FCmpInst>(LA);
            FC && FC->hasOneUse() && LSub->hasOneUse() && LSext->hasOneUse()) {
          FC->setPredicate(FC->getInversePredicate());
          NotLA = FC;
        } else {
          NotLA = llvm::BinaryOperator::CreateXor(
              LA, llvm::ConstantInt::getTrue(F.getContext()), "", IC);
        }
        Res = llvm::BinaryOperator::CreateXor(NotLA, RB, "", IC);
      }
      IC->replaceAllUsesWith(Res);
      IC->eraseFromParent();
      auto erase_safe = [&](llvm::Instruction *Dead) {
        if (Dead && Dead->use_empty()) {
          if (It != BB.end() && &*It == Dead)
            ++It;
          Dead->eraseFromParent();
        }
      };
      erase_safe(LSub);
      erase_safe(RSub);
      erase_safe(LSext);
      erase_safe(RSext);
      changed = true;
    }
  }
  return changed;
}

/* Fold `fmul nsz nnan X, (select C, 1.0, 0.0)` -> `select nsz nnan C, X, 0.0`
 * (and 0.0/1.0 or commuted operands) when the select is single-use, before
 * `fneg(fmul)` push-through can split the chain (09ff37a9f59b). */
static bool fold_fmul_select_one_zero(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!BO || BO->getOpcode() != llvm::Instruction::FMul)
        continue;
      if (!BO->hasNoSignedZeros() || !BO->hasNoNaNs())
        continue;
      llvm::SelectInst *SI = nullptr;
      llvm::Value *Other = nullptr;
      if (auto *S = llvm::dyn_cast<llvm::SelectInst>(BO->getOperand(1))) {
        SI = S;
        Other = BO->getOperand(0);
      } else if (auto *S = llvm::dyn_cast<llvm::SelectInst>(BO->getOperand(0))) {
        SI = S;
        Other = BO->getOperand(1);
      }
      if (!SI || !SI->hasOneUse() || SI->getParent() != &BB)
        continue;
      if (!llvm::isa<llvm::BinaryOperator>(Other) || !Other->hasOneUse())
        continue;
      auto *CT = llvm::dyn_cast<llvm::ConstantFP>(SI->getTrueValue());
      auto *CF = llvm::dyn_cast<llvm::ConstantFP>(SI->getFalseValue());
      if (!CT || !CF)
        continue;
      llvm::Value *NewT = nullptr;
      llvm::Value *NewF = nullptr;
      if (CT->isExactlyValue(1.0) && CF->isZero()) {
        NewT = Other;
        NewF = CF;
      } else if (CT->isZero() && CF->isExactlyValue(1.0)) {
        NewT = CT;
        NewF = Other;
      } else {
        continue;
      }
      auto *NewSel = llvm::SelectInst::Create(SI->getCondition(), NewT, NewF, "", BO);
      NewSel->copyFastMathFlags(BO);
      BO->replaceAllUsesWith(NewSel);
      BO->eraseFromParent();
      if (SI->use_empty())
        SI->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

static bool fold_branch_demorgan_pre(llvm::Function &F) {
  using namespace llvm::PatternMatch;
  bool changed = false;
  for (auto &BB : F) {
    auto *Br = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
    if (!Br || !Br->isConditional())
      continue;
    auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(Br->getCondition());
    if (!BO || !BO->hasOneUse() || !BO->getType()->isIntegerTy(1))
      continue;
    if (BO->getOpcode() != llvm::Instruction::And &&
        BO->getOpcode() != llvm::Instruction::Or)
      continue;
    llvm::Value *L = BO->getOperand(0);
    llvm::Value *R = BO->getOperand(1);
    llvm::Value *A = nullptr;
    llvm::Value *B = nullptr;
    if (match(L, m_Not(m_Value(A))) && can_freely_invert(R)) {
      B = R;
    } else if (match(R, m_Not(m_Value(A))) && can_freely_invert(L)) {
      B = L;
    }
    if (!A || !B)
      continue;
    llvm::Value *InvB = do_freely_invert(B);
    llvm::IRBuilder<> Builder(BO);
    llvm::Value *NewV = (BO->getOpcode() == llvm::Instruction::Or)
                            ? Builder.CreateAnd(A, InvB)
                            : Builder.CreateOr(A, InvB);
    BO->replaceAllUsesWith(NewV);
    Br->swapSuccessors();
    BO->eraseFromParent();
    if (auto *NotI = llvm::dyn_cast<llvm::Instruction>(L);
        NotI && NotI->use_empty() && !NotI->mayHaveSideEffects())
      NotI->eraseFromParent();
    else if (auto *NotI = llvm::dyn_cast<llvm::Instruction>(R);
             NotI && NotI->use_empty() && !NotI->mayHaveSideEffects())
      NotI->eraseFromParent();
    changed = true;
  }
  return changed;
}

static bool run_mali_ic_pre(llvm::Function &F) {
  bool changed = fold_fmul_select_one_zero(F);
  changed |= fold_branch_demorgan_pre(F);
  changed |= fold_xor_select_into_phi(F);
  changed |= fold_logical_or_not_select(F);
  changed |= fold_select_arm_binop_equivalence(F);
  /* Before simplify_complementary_selects drops a second use of LSel, check
   * `fmul (bitcast (multi-use select)), (bitcast (single-use select))`: in
   * LLVM 15 forward order, LBC stays BitCastInst (complexity 2) while RBC folds
   * into SelectInst (complexity 3), so SimplifyAssociativeOrCommutative swaps. */
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
      if (!BO || BO->getOpcode() != llvm::Instruction::FMul)
        continue;
      auto *LBC = llvm::dyn_cast<llvm::BitCastInst>(BO->getOperand(0));
      if (!LBC)
        continue;
      auto *LSel = llvm::dyn_cast<llvm::SelectInst>(LBC->getOperand(0));
      if (!LSel || LSel->hasOneUse())
        continue;
      if (llvm::isa<llvm::BitCastInst>(LSel->getTrueValue()) &&
          llvm::isa<llvm::BitCastInst>(LSel->getFalseValue()))
        continue;
      llvm::Value *Op1 = BO->getOperand(1);
      if (auto *RBC = llvm::dyn_cast<llvm::BitCastInst>(Op1)) {
        auto *RSel = llvm::dyn_cast<llvm::SelectInst>(RBC->getOperand(0));
        if (RSel && RSel->hasOneUse()) {
          llvm::Type *DestTy = LBC->getDestTy();
          if (is_bitcast_or_bitcast_select(RSel->getTrueValue(), DestTy) ||
              is_bitcast_or_bitcast_select(RSel->getFalseValue(), DestTy)) {
            BO->swapOperands();
            changed = true;
          }
        }
      } else if (llvm::isa<llvm::CallInst>(Op1) ||
                 llvm::isa<llvm::BinaryOperator>(Op1) ||
                 llvm::isa<llvm::SelectInst>(Op1) ||
                 llvm::isa<llvm::PHINode>(Op1) ||
                 llvm::isa<llvm::ExtractElementInst>(Op1)) {
        BO->swapOperands();
        changed = true;
      }
    }
  }
  /* InstCombinerImpl::foldSelectOfSelect (true-arm with pre-existing m_Not cond):
   * select (xor C1, true), (select C2, X, Y), Y -> select (and C2, (xor C1, true)), X, Y
   * Must run before simplify_complementary_selects flips the outer select on m_Not. */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI)
        continue;
      llvm::Value *OuterC = SI->getCondition();
      llvm::Value *InnerBase = nullptr;
      if (!llvm::PatternMatch::match(OuterC, llvm::PatternMatch::m_Not(llvm::PatternMatch::m_Value(InnerBase))))
        continue;
      auto *TSI = llvm::dyn_cast<llvm::SelectInst>(SI->getTrueValue());
      if (TSI && TSI->hasOneUse() && TSI->getFalseValue() == SI->getFalseValue() &&
          TSI->getCondition() != OuterC && TSI->getCondition() != InnerBase) {
        llvm::IRBuilder<> B(SI);
        llvm::Value *NewCond = B.CreateAnd(TSI->getCondition(), OuterC);
        SI->setCondition(NewCond);
        SI->setTrueValue(TSI->getTrueValue());
        TSI->eraseFromParent();
        changed = true;
      }
    }
  }
  /* Forward-RPO phase ordering: before simplify_complementary_selects substitutes
   * an inner select's arm into a later same-condition select (which would bump
   * the arm's bitcast use count from 1 to >=2), fold multi-use
   * `select C, (bitcast SrcTy A to DstTy), (bitcast SrcTy B to DstTy)` when
   * BOTH bitcast arms currently have a single use (matching LLVM 15
   * InstCombinerImpl::foldSelectOpOp visiting the earlier select first). */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI || SI->use_empty() || SI->hasOneUse())
        continue;
      auto *BC1 = llvm::dyn_cast<llvm::BitCastInst>(SI->getTrueValue());
      auto *BC2 = llvm::dyn_cast<llvm::BitCastInst>(SI->getFalseValue());
      if (!BC1 || !BC2 || BC1->getSrcTy() != BC2->getSrcTy())
        continue;
      if (!BC1->hasOneUse() || !BC2->hasOneUse())
        continue;
      /* Skip if SI feeds a PHINode (handled by foldIntegerTypedPHI web closure). */
      bool used_by_phi = false;
      for (llvm::User *U : SI->users()) {
        if (llvm::isa<llvm::PHINode>(U)) {
          used_by_phi = true;
          break;
        }
      }
      if (used_by_phi)
        continue;
      llvm::SelectInst *NewSel = llvm::SelectInst::Create(
          SI->getCondition(), BC1->getOperand(0), BC2->getOperand(0), "", SI);
      auto *NewBC = new llvm::BitCastInst(NewSel, SI->getType(), "", SI);
      SI->replaceAllUsesWith(NewBC);
      SI->eraseFromParent();
      if (BC1->use_empty()) BC1->eraseFromParent();
      if (BC2->use_empty()) BC2->eraseFromParent();
      changed = true;
    }
  }
  changed |= simplify_complementary_selects(F);
  changed |= fold_multiuse_pow2_sext_abs(F);
  if (fold_fneg_of_fmul_native(F))
    changed = true;
  while (fold_fptrunc_fpext_into_select(F, /*do_trunc=*/true, /*do_ext=*/false))
    changed = true;
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&I);
      if (!SI)
        continue;
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(SI->getCondition());
      if (!IC || !IC->hasOneUse())
        continue;
      auto *Zero = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!Zero || !Zero->isZero())
        continue;
      if (IC->getPredicate() == llvm::ICmpInst::ICMP_UGT ||
          IC->getPredicate() == llvm::ICmpInst::ICMP_NE) {
        /* Only canonicalize when TrueValue is a constant (matching LLVM 15
         * InstCombinerImpl::visitSelectInst canonicalize-ne-to-eq). */
        if (llvm::isa<llvm::Constant>(SI->getTrueValue()) &&
            !llvm::isa<llvm::Constant>(SI->getFalseValue())) {
          IC->setPredicate(llvm::ICmpInst::ICMP_EQ);
          SI->swapValues();
          changed = true;
        }
      }
    }
  }
  if (fold_select_of_select_native(F))
    changed = true;
  for (auto &BB : F) {
    for (auto &I : BB) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
      if (!BO || BO->getOpcode() != llvm::Instruction::FMul)
        continue;
      llvm::Value *L = BO->getOperand(0);
      llvm::Value *R = BO->getOperand(1);
      auto *LBC = llvm::dyn_cast<llvm::BitCastInst>(L);
      if (!LBC)
        continue;
      if (auto *LPhi = llvm::dyn_cast<llvm::PHINode>(LBC->getOperand(0))) {
        /* When foldOpIntoPhi cannot promote LPhi on the first visit because an
         * incoming arm is not yet a Constant or reverse BitCast, LBC remains a
         * BitCastInst (complexity 2) when FMul is visited, so LLVM 15 commutes
         * it past a SelectInst RHS (complexity 3). */
        llvm::Type *DestTy = LBC->getDestTy();
        bool all_easy = true;
        for (unsigned i = 0, e = LPhi->getNumIncomingValues(); i != e; ++i) {
          llvm::Value *V = LPhi->getIncomingValue(i);
          if (llvm::isa<llvm::Constant>(V))
            continue;
          if (is_bitcast_or_bitcast_select(V, DestTy, 0, LBC))
            continue;
          if (llvm::BasicBlock *Pred = LPhi->getIncomingBlock(i);
              Pred && Pred->getTerminator() &&
              Pred->getTerminator()->getNumSuccessors() == 1)
            continue;
          all_easy = false;
          break;
        }
        if (!all_easy && (llvm::isa<llvm::SelectInst>(R) || llvm::isa<llvm::CallInst>(R))) {
          BO->swapOperands();
          changed = true;
        }
        continue;
      }
      auto *LSel = llvm::dyn_cast<llvm::SelectInst>(LBC->getOperand(0));
      if (!LSel)
        continue;
      llvm::Type *DestTy = LBC->getDestTy();
      std::unordered_set<const llvm::Value *> seen_phi;
      auto arm_is_bc_or_const = [&](auto &self, llvm::Value *V, unsigned d) -> bool {
        if (d > 4)
          return false;
        if (is_bitcast_or_bitcast_select(V, DestTy, 0, LBC))
          return true;
        if (llvm::isa<llvm::Constant>(V))
          return true;
        if (auto *PN = llvm::dyn_cast<llvm::PHINode>(V);
            PN && PN->getNumIncomingValues() > 0) {
          if (!seen_phi.insert(PN).second)
            return true;
          for (unsigned i = 0, e = PN->getNumIncomingValues(); i != e; ++i) {
            if (!self(self, PN->getIncomingValue(i), d + 1))
              return false;
          }
          return true;
        }
        return false;
      };
      if (is_bitcast_or_bitcast_select(LSel->getTrueValue(), DestTy) &&
          is_bitcast_or_bitcast_select(LSel->getFalseValue(), DestTy))
        continue;
      if (llvm::isa<llvm::CallInst>(R)) {
        if (!(LSel->hasOneUse() &&
              arm_is_bc_or_const(arm_is_bc_or_const, LSel->getTrueValue(), 0) &&
              arm_is_bc_or_const(arm_is_bc_or_const, LSel->getFalseValue(), 0))) {
          BO->swapOperands();
          changed = true;
        }
      } else if (llvm::isa<llvm::ExtractElementInst>(R) ||
                 llvm::isa<llvm::PHINode>(R)) {
        if (!(arm_is_bc_or_const(arm_is_bc_or_const, LSel->getTrueValue(), 0) &&
              arm_is_bc_or_const(arm_is_bc_or_const, LSel->getFalseValue(), 0))) {
          BO->swapOperands();
          changed = true;
        }
      }
    }
  }
  /* InstCombinerImpl::foldSelectOpOp (0x227d910) for multi-use BitCast selects:
   * Fold `select i1 C, (bitcast SrcTy A to DstTy), (bitcast SrcTy B to DstTy)`
   * -> `bitcast SrcTy (select i1 C, A, B) to DstTy` at the select's position
   * whenever at least one bitcast arm has a single use. */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI || SI->use_empty() || SI->hasOneUse())
        continue;
      auto *BC1 = llvm::dyn_cast<llvm::BitCastInst>(SI->getTrueValue());
      auto *BC2 = llvm::dyn_cast<llvm::BitCastInst>(SI->getFalseValue());
      if (!BC1 || !BC2 || BC1->getSrcTy() != BC2->getSrcTy())
        continue;
      if (!BC1->hasOneUse() && !BC2->hasOneUse())
        continue;
      llvm::Value *A = BC1->getOperand(0);
      llvm::Value *B = BC2->getOperand(0);
      if (auto *SA = llvm::dyn_cast<llvm::SelectInst>(A); SA && SA->getCondition() == SI->getCondition())
        continue;
      if (auto *SB = llvm::dyn_cast<llvm::SelectInst>(B); SB && SB->getCondition() == SI->getCondition())
        continue;
      std::unordered_set<llvm::BitCastInst *> rev_bcs;
      bool has_other = false;
      bool has_phi = false;
      for (llvm::User *U : SI->users()) {
        if (auto *UBC = llvm::dyn_cast<llvm::BitCastInst>(U);
            UBC && UBC->getDestTy() == BC1->getSrcTy()) {
          rev_bcs.insert(UBC);
        } else {
          if (llvm::isa<llvm::PHINode>(U)) has_phi = true;
          if (auto *USel = llvm::dyn_cast<llvm::SelectInst>(U);
              USel && USel->getCondition() == SI->getCondition()) {
            llvm::Value *OtherArm =
                (USel->getTrueValue() == SI) ? USel->getFalseValue() : USel->getTrueValue();
            if (auto *OBC = llvm::dyn_cast<llvm::BitCastInst>(OtherArm);
                OBC && OBC->getSrcTy() == BC1->getSrcTy()) {
              for (llvm::User *UU : USel->users()) {
                if (llvm::isa<llvm::PHINode>(UU)) {
                  has_phi = true;
                  break;
                }
              }
            }
          }
          has_other = true;
        }
      }
      if (rev_bcs.empty() || has_phi)
        continue;
      llvm::SelectInst *NewSel = llvm::SelectInst::Create(SI->getCondition(), A, B, "", SI);
      for (llvm::BitCastInst *UBC : rev_bcs) {
        if (&*It == UBC) ++It;
        UBC->replaceAllUsesWith(NewSel);
        UBC->eraseFromParent();
      }
      if (has_other) {
        llvm::Instruction *InsertPt = SI;
        if (SI->hasOneUse()) {
          if (auto *OnlyU = llvm::dyn_cast<llvm::Instruction>(*SI->user_begin());
              OnlyU && OnlyU->getParent() == SI->getParent() && !llvm::isa<llvm::PHINode>(OnlyU)) {
            InsertPt = OnlyU;
          }
        }
        llvm::IRBuilder<> Builder(InsertPt);
        llvm::Value *CastBack = Builder.CreateBitCast(NewSel, SI->getType());
        SI->replaceAllUsesWith(CastBack);
      }
      SI->eraseFromParent();
      if (BC1->use_empty()) {
        if (&*It == BC1) ++It;
        BC1->eraseFromParent();
      }
      if (BC2 != BC1 && BC2->use_empty()) {
        if (&*It == BC2) ++It;
        BC2->eraseFromParent();
      }
      changed = true;
    }
  }
  /* Simplify `fcmp olt X, 0.0 -> false` when `cannot_be_ordered_lt_zero(X)`
   * (LLVM 15 InstructionSimplify, before foldOrOfFCmps can collapse to `one`). */
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *FC = llvm::dyn_cast<llvm::FCmpInst>(&*It++);
      if (!FC || FC->getPredicate() != llvm::CmpInst::FCMP_OLT)
        continue;
      auto *CFP = llvm::dyn_cast<llvm::ConstantFP>(FC->getOperand(1));
      if (!CFP || !CFP->isZero())
        continue;
      if (cannot_be_ordered_lt_zero(FC->getOperand(0))) {
        FC->replaceAllUsesWith(llvm::ConstantInt::getFalse(F.getContext()));
        FC->eraseFromParent();
        changed = true;
      }
    }
  }
  return changed;
}

/* Restore each BasicBlock's LLVM UseList order to match the input IR's
 * `; preds = %A, %B, ...` order BEFORE running any NewPM pass.
 * parseAssemblyString prepends branch uses in textual order, which reverses
 * predecessors(BB) relative to Mali's in-memory Module. Sorting each BB's
 * use-list up front ensures predecessors(BB) iterates in exact Oracle order
 * throughout SimplifyCFG / JumpThreading / GVN even when blocks are removed
 * or rewired. */
static void restore_bb_use_lists_from_orig_preds(llvm::Function &F,
                                                 const std::string &orig_fn) {
  std::vector<std::pair<std::string, std::vector<std::string>>> blks;
  std::istringstream iss(orig_fn);
  std::string line;
  blks.push_back({"%0", {}});
  while (std::getline(iss, line)) {
    if (!line.empty() && std::isdigit(static_cast<unsigned char>(line[0]))) {
      size_t col = line.find(':');
      if (col != std::string::npos) {
        std::string lbl = "%" + line.substr(0, col);
        std::vector<std::string> preds;
        size_t pp = line.find("; preds = ");
        if (pp != std::string::npos) {
          std::string rest = line.substr(pp + 10);
          size_t st = 0;
          while (st < rest.size()) {
            size_t cm = rest.find(", ", st);
            if (cm == std::string::npos) {
              preds.push_back(rest.substr(st));
              break;
            }
            preds.push_back(rest.substr(st, cm - st));
            st = cm + 2;
          }
        }
        blks.push_back({lbl, std::move(preds)});
      }
    }
  }
  std::vector<llvm::BasicBlock *> f_bbs;
  for (auto &BB : F)
    f_bbs.push_back(&BB);
  if (f_bbs.size() != blks.size())
    return;

  std::unordered_map<std::string, const llvm::BasicBlock *> lbl_to_bb;
  for (size_t i = 0; i < blks.size(); ++i)
    lbl_to_bb[blks[i].first] = f_bbs[i];

  for (size_t i = 1; i < blks.size(); ++i) {
    if (blks[i].second.size() < 2)
      continue;
    std::unordered_map<const llvm::BasicBlock *, size_t> pred_rank;
    for (size_t k = 0; k < blks[i].second.size(); ++k) {
      auto it = lbl_to_bb.find(blks[i].second[k]);
      if (it != lbl_to_bb.end())
        pred_rank.emplace(it->second, k);
    }
    if (pred_rank.size() < 2)
      continue;
    auto get_rank = [&](const llvm::Use &U) -> size_t {
      if (const auto *I = llvm::dyn_cast<llvm::Instruction>(U.getUser())) {
        auto it = pred_rank.find(I->getParent());
        if (it != pred_rank.end())
          return it->second;
      }
      return pred_rank.size();
    };
    f_bbs[i]->sortUseList([&](const llvm::Use &L, const llvm::Use &R) {
      return get_rank(L) < get_rank(R);
    });
  }
}

/* Preserve the input IR's exact `; preds =` order per basic block index when
 * the block count is unchanged (LLVM's Value use-list reverses/reorders preds). */
static std::string restore_input_preds_order(const std::string &orig_fn,
                                             const std::string &new_fn) {
  auto parse_blocks = [](const std::string &s) {
    std::vector<std::pair<std::string, std::vector<std::string>>> blks;
    std::istringstream iss(s);
    std::string line;
    blks.push_back({"%0", {}});
    while (std::getline(iss, line)) {
      if (!line.empty() && std::isdigit(static_cast<unsigned char>(line[0]))) {
        size_t col = line.find(':');
        if (col != std::string::npos) {
          std::string lbl = "%" + line.substr(0, col);
          std::vector<std::string> preds;
          size_t pp = line.find("; preds = ");
          if (pp != std::string::npos) {
            std::string rest = line.substr(pp + 10);
            size_t st = 0;
            while (st < rest.size()) {
              size_t cm = rest.find(", ", st);
              if (cm == std::string::npos) { preds.push_back(rest.substr(st)); break; }
              preds.push_back(rest.substr(st, cm - st));
              st = cm + 2;
            }
          }
          blks.push_back({lbl, std::move(preds)});
        }
      }
    }
    return blks;
  };
  auto ob = parse_blocks(orig_fn);
  auto nb = parse_blocks(new_fn);
  if (ob.size() != nb.size())
    return new_fn;
  std::unordered_map<std::string, std::string> old_to_new;
  for (size_t i = 0; i < ob.size(); ++i)
    old_to_new[ob[i].first] = nb[i].first;

  std::istringstream iss(new_fn);
  std::ostringstream oss;
  std::string line;
  bool first = true;
  size_t bi = 1;
  while (std::getline(iss, line)) {
    if (!first) oss << '\n';
    first = false;
    if (!line.empty() && std::isdigit(static_cast<unsigned char>(line[0]))) {
      size_t pp = line.find("; preds = ");
      if (pp != std::string::npos && bi < ob.size() && !ob[bi].second.empty()) {
        std::vector<std::string> mapped;
        bool ok = true;
        for (const auto &op : ob[bi].second) {
          auto it = old_to_new.find(op);
          if (it == old_to_new.end()) { ok = false; break; }
          mapped.push_back(it->second);
        }
        if (ok && mapped.size() == nb[bi].second.size()) {
          oss << line.substr(0, pp + 10);
          for (size_t k = 0; k < mapped.size(); ++k) {
            if (k) oss << ", ";
            oss << mapped[k];
          }
          ++bi;
          continue;
        }
      }
      ++bi;
    }
    oss << line;
  }
  return oss.str();
}

/* InstCombinerImpl::foldSelectOfSelect + foldOrOfICmps:
 * `select C2, X, (select C1, X, Y)` -> `select (or C2, C1), X, Y`
 * and `or (icmp eq V, K1), (icmp eq V, K2)` when K1^K2 is a power of 2. */
static bool fold_select_of_select_native(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI)
        continue;
      llvm::Value *C2 = SI->getCondition();
      llvm::Value *TV = SI->getTrueValue();
      llvm::Value *FV = SI->getFalseValue();
      auto *TSI = llvm::dyn_cast<llvm::SelectInst>(TV);
      if (TSI && TSI->hasOneUse() && TSI->getFalseValue() == FV &&
          TSI->getCondition() != C2) {
        llvm::IRBuilder<> B(SI);
        llvm::Value *NewCond = B.CreateAnd(TSI->getCondition(), C2);
        SI->setCondition(NewCond);
        SI->setTrueValue(TSI->getTrueValue());
        TSI->eraseFromParent();
        changed = true;
        continue;
      }
      auto *FSI = llvm::dyn_cast<llvm::SelectInst>(FV);
      if (FSI && FSI->hasOneUse() && FSI->getTrueValue() == TV &&
          FSI->getCondition() != C2) {
        llvm::Value *C1 = FSI->getCondition();
        llvm::Value *NewCond = nullptr;
        auto *IC1 = llvm::dyn_cast<llvm::ICmpInst>(C1);
        auto *IC2 = llvm::dyn_cast<llvm::ICmpInst>(C2);
        if (IC1 && IC2 &&
            IC1->getPredicate() == llvm::ICmpInst::ICMP_EQ &&
            IC2->getPredicate() == llvm::ICmpInst::ICMP_EQ &&
            IC1->getOperand(0) == IC2->getOperand(0)) {
          auto *K1 = llvm::dyn_cast<llvm::ConstantInt>(IC1->getOperand(1));
          auto *K2 = llvm::dyn_cast<llvm::ConstantInt>(IC2->getOperand(1));
          if (K1 && K2 && K1->getBitWidth() <= 64) {
            uint64_t v1 = K1->getZExtValue();
            uint64_t v2 = K2->getZExtValue();
            uint64_t diff = v1 ^ v2;
            if (diff > 0 && (diff & (diff - 1)) == 0) {
              llvm::IRBuilder<> B(SI);
              if (std::min(v1, v2) == 0 && diff == 1) {
                NewCond = B.CreateICmpULT(
                    IC1->getOperand(0),
                    llvm::ConstantInt::get(IC1->getOperand(0)->getType(), 2));
              } else {
                uint64_t mask = ~diff;
                uint64_t base = v1 & mask;
                llvm::Value *Masked = B.CreateAnd(
                    IC1->getOperand(0),
                    llvm::ConstantInt::get(IC1->getOperand(0)->getType(), mask));
                NewCond = B.CreateICmpEQ(
                    Masked,
                    llvm::ConstantInt::get(IC1->getOperand(0)->getType(), base));
              }
            }
          }
        }
        if (!NewCond) {
          llvm::IRBuilder<> B(SI);
          NewCond = B.CreateOr(C2, C1);
        }
        SI->setCondition(NewCond);
        SI->setFalseValue(FSI->getFalseValue());
        FSI->eraseFromParent();
        changed = true;
      }
    }
  }
  return changed;
}


/* InstCombinerImpl::foldICmpSelectConstant for `icmp eq/ne (select C, T, K1), K2`
 * where T is `xor (sext i1 X to iN), -1` or `sext/zext i1 X to iN` and K2 == 0.
 * Simplifies e.g. `icmp eq (select %c, (xor (sext %x), -1), -1), 0` -> `and i1 %c, %x`. */

/* Standard InstSimplify + InstCombine boolean/sext/icmp/select folds:
 * 1. Idempotent `and(and(A, B), A) -> and(A, B)` and `or(or(A, B), A) -> or(A, B)`.
 * 2. `icmp eq/ne (xor X, -1), 0` -> `icmp eq/ne X, -1`.
 * 3. `icmp eq/ne (sext i1 X to iN), -1` -> `X` / `xor i1 X, true`
 *    and `icmp eq/ne (sext i1 X to iN), 0` -> `xor i1 X, true` / `X`.
 * 4. `select i1 C, (sext i1 A to iN), (sext i1 B to iN)` -> `sext i1 (select C, A, B) to iN`
 *    when at least one sext is single-use or the select feeds an icmp.
 * 5. `select i1 C, (select i1 C2, A, S), B` where `S = select i1 C, _, B`
 *    -> `select i1 (and C, C2), A, S` (since when C is false, S == B). */
static bool fold_bool_and_sext_select_chains(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    /* 1. Idempotent and/or */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
      if (!BO || (BO->getOpcode() != llvm::Instruction::And &&
                  BO->getOpcode() != llvm::Instruction::Or))
        continue;
      auto Op = BO->getOpcode();
      llvm::Value *L = BO->getOperand(0), *R = BO->getOperand(1);
      if (auto *LBO = llvm::dyn_cast<llvm::BinaryOperator>(L);
          LBO && LBO->getOpcode() == Op &&
          (LBO->getOperand(0) == R || LBO->getOperand(1) == R)) {
        BO->replaceAllUsesWith(LBO);
        BO->eraseFromParent();
        changed = true;
        continue;
      }
      if (auto *RBO = llvm::dyn_cast<llvm::BinaryOperator>(R);
          RBO && RBO->getOpcode() == Op &&
          (RBO->getOperand(0) == L || RBO->getOperand(1) == L)) {
        BO->replaceAllUsesWith(RBO);
        BO->eraseFromParent();
        changed = true;
        continue;
      }
    }
    /* 2. icmp eq/ne (xor X, -1), 0 -> icmp eq/ne X, -1 */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
      if (!IC)
        continue;
      auto Pred = IC->getPredicate();
      if (Pred != llvm::ICmpInst::ICMP_EQ && Pred != llvm::ICmpInst::ICMP_NE)
        continue;
      auto *K = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!K || !K->isZero())
        continue;
      if (auto *Xor = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
          Xor && Xor->getOpcode() == llvm::Instruction::Xor && Xor->hasOneUse()) {
        if (auto *AllOnes = llvm::dyn_cast<llvm::ConstantInt>(Xor->getOperand(1));
            AllOnes && AllOnes->isAllOnesValue()) {
          IC->setOperand(0, Xor->getOperand(0));
          IC->setOperand(1, AllOnes);
          Xor->eraseFromParent();
          changed = true;
        }
      }
    }
    /* 3. foldSelectOpOp for SExtInst from i1 */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI)
        continue;
      auto *SE1 = llvm::dyn_cast<llvm::SExtInst>(SI->getTrueValue());
      auto *SE2 = llvm::dyn_cast<llvm::SExtInst>(SI->getFalseValue());
      if (!SE1 || !SE2 || !SE1->getSrcTy()->isIntegerTy(1) || !SE2->getSrcTy()->isIntegerTy(1))
        continue;
      bool feeds_icmp = SI->hasOneUse() && llvm::isa<llvm::ICmpInst>(*SI->user_begin());
      if (!SE1->hasOneUse() && !SE2->hasOneUse() && !feeds_icmp)
        continue;
      llvm::SelectInst *NewSel = llvm::SelectInst::Create(
          SI->getCondition(), SE1->getOperand(0), SE2->getOperand(0), "", SI);
      auto *NewExt = new llvm::SExtInst(NewSel, SI->getType(), "", SI);
      SI->replaceAllUsesWith(NewExt);
      SI->eraseFromParent();
      if (SE1->use_empty()) SE1->eraseFromParent();
      if (SE2->use_empty()) SE2->eraseFromParent();
      changed = true;
    }
    /* 4. icmp eq/ne (sext i1 X to iN), -1 / 0 -> X / !X */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
      if (!IC)
        continue;
      auto Pred = IC->getPredicate();
      if (Pred != llvm::ICmpInst::ICMP_EQ && Pred != llvm::ICmpInst::ICMP_NE)
        continue;
      auto *SE = llvm::dyn_cast<llvm::SExtInst>(IC->getOperand(0));
      auto *K = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!SE || !SE->getSrcTy()->isIntegerTy(1) || !K)
        continue;
      if (!K->isAllOnesValue() && !K->isZero())
        continue;
      bool want_x = (Pred == llvm::ICmpInst::ICMP_EQ) ? K->isAllOnesValue() : K->isZero();
      llvm::Value *X = SE->getOperand(0);
      if (want_x) {
        IC->replaceAllUsesWith(X);
      } else {
        llvm::IRBuilder<> B(IC);
        IC->replaceAllUsesWith(B.CreateNot(X));
      }
      IC->eraseFromParent();
      if (SE->use_empty()) SE->eraseFromParent();
      changed = true;
    }
    /* 4b. llvm.maxnum(fneg X, X) or llvm.maxnum(X, fneg X) -> llvm.fabs(X) */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *II = llvm::dyn_cast<llvm::IntrinsicInst>(&*It++);
      if (!II || II->getIntrinsicID() != llvm::Intrinsic::maxnum)
        continue;
      llvm::Value *A = II->getArgOperand(0), *B = II->getArgOperand(1);
      llvm::Value *X = nullptr;
      llvm::Instruction *FNegI = nullptr;
      if (auto *U = llvm::dyn_cast<llvm::UnaryOperator>(A);
          U && U->getOpcode() == llvm::Instruction::FNeg && U->getOperand(0) == B) {
        X = B;
        FNegI = U;
      } else if (auto *U = llvm::dyn_cast<llvm::UnaryOperator>(B);
                 U && U->getOpcode() == llvm::Instruction::FNeg && U->getOperand(0) == A) {
        X = A;
        FNegI = U;
      }
      if (X) {
        llvm::IRBuilder<> Bld(II);
        llvm::Function *FabsFn = llvm::Intrinsic::getDeclaration(
            F.getParent(), llvm::Intrinsic::fabs, {II->getType()});
        llvm::CallInst *Fabs = Bld.CreateCall(FabsFn, {X});
        Fabs->setFastMathFlags(II->getFastMathFlags());
        II->replaceAllUsesWith(Fabs);
        II->eraseFromParent();
        if (FNegI->use_empty()) FNegI->eraseFromParent();
        changed = true;
      }
    }
    /* 4c. Dominating single-predecessor branch condition equivalence (including
     * commuted `and`/`or`): if BB is the sole false/true target of `br i1 Cond`,
     * simplify `select i1 C, i1 T, i1 F` when T or F is equivalent to Cond. */
    if (llvm::BasicBlock *Pred = BB.getSinglePredecessor()) {
      if (auto *BI = llvm::dyn_cast<llvm::BranchInst>(Pred->getTerminator());
          BI && BI->isConditional() && BI->getSuccessor(0) != BI->getSuccessor(1)) {
        llvm::Value *BrCond = BI->getCondition();
        bool cond_is_true = (BI->getSuccessor(0) == &BB);
        auto is_same_cond = [&](llvm::Value *V) -> bool {
          if (V == BrCond) return true;
          auto *BO1 = llvm::dyn_cast<llvm::BinaryOperator>(BrCond);
          auto *BO2 = llvm::dyn_cast<llvm::BinaryOperator>(V);
          if (BO1 && BO2 && BO1->getOpcode() == BO2->getOpcode() &&
              (BO1->getOpcode() == llvm::Instruction::And ||
               BO1->getOpcode() == llvm::Instruction::Or)) {
            return (BO1->getOperand(0) == BO2->getOperand(0) &&
                    BO1->getOperand(1) == BO2->getOperand(1)) ||
                   (BO1->getOperand(0) == BO2->getOperand(1) &&
                    BO1->getOperand(1) == BO2->getOperand(0));
          }
          return false;
        };
        llvm::Constant *KnownVal = llvm::ConstantInt::getBool(F.getContext(), cond_is_true);
        for (auto It = BB.begin(); It != BB.end();) {
          auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
          if (!SI || !SI->getType()->isIntegerTy(1))
            continue;
          if (is_same_cond(SI->getTrueValue())) {
            SI->setTrueValue(KnownVal);
            changed = true;
          }
          if (is_same_cond(SI->getFalseValue())) {
            SI->setFalseValue(KnownVal);
            changed = true;
          }
        }
      }
    }
    /* 4d. select i1 (xor C, true), A, B -> select i1 C, B, A (when xor is single-use) */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!SI)
        continue;
      if (auto *Xor = llvm::dyn_cast<llvm::BinaryOperator>(SI->getCondition());
          Xor && Xor->getOpcode() == llvm::Instruction::Xor && Xor->hasOneUse()) {
        if (auto *One = llvm::dyn_cast<llvm::ConstantInt>(Xor->getOperand(1));
            One && One->isOne()) {
          SI->setCondition(Xor->getOperand(0));
          SI->swapValues();
          SI->copyFastMathFlags(llvm::FastMathFlags());
          Xor->eraseFromParent();
          changed = true;
        }
      }
    }
    /* 4e. Redundant outer select:
     * select i1 C, (select i1 (and C, X), A, S), B where S = select i1 C, _, B
     * -> inner select (when C is false, `and C, X` is false so inner == S == B). */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *Outer = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!Outer)
        continue;
      llvm::Value *C = Outer->getCondition();
      if (auto *Inner = llvm::dyn_cast<llvm::SelectInst>(Outer->getTrueValue())) {
        if (auto *And = llvm::dyn_cast<llvm::BinaryOperator>(Inner->getCondition());
            And && And->getOpcode() == llvm::Instruction::And &&
            (And->getOperand(0) == C || And->getOperand(1) == C)) {
          if (auto *S = llvm::dyn_cast<llvm::SelectInst>(Inner->getFalseValue());
              S && S->getCondition() == C && S->getFalseValue() == Outer->getFalseValue()) {
            if (And->hasOneUse() && And->getParent() == Inner->getParent())
              And->moveBefore(Inner);
            Inner->copyFastMathFlags(Outer->getFastMathFlags());
            Outer->replaceAllUsesWith(Inner);
            Outer->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }
    }
    /* 5. select C, (select C2, A, S), B where S = select C, _, B -> select (and C, C2), A, S */
    for (auto It = BB.begin(); It != BB.end();) {
      auto *Outer = llvm::dyn_cast<llvm::SelectInst>(&*It++);
      if (!Outer)
        continue;
      llvm::Value *C = Outer->getCondition();
      if (auto *Inner = llvm::dyn_cast<llvm::SelectInst>(Outer->getTrueValue());
          Inner && Inner->hasOneUse() && Inner->getCondition() != C) {
        llvm::Value *B = Outer->getFalseValue();
        if (auto *S = llvm::dyn_cast<llvm::SelectInst>(Inner->getFalseValue());
            S && S->getCondition() == C && S->getFalseValue() == B) {
          llvm::IRBuilder<> Bld(Outer);
          llvm::Value *NewCond = Bld.CreateAnd(C, Inner->getCondition());
          Outer->setCondition(NewCond);
          Outer->setTrueValue(Inner->getTrueValue());
          Outer->setFalseValue(S);
          Outer->copyFastMathFlags(llvm::FastMathFlags());
          Inner->eraseFromParent();
          changed = true;
          continue;
        }
        if (auto *S = llvm::dyn_cast<llvm::SelectInst>(Inner->getTrueValue());
            S && S->getCondition() == C && S->getFalseValue() == B) {
          llvm::IRBuilder<> Bld(Outer);
          llvm::Value *NotC2 = Bld.CreateNot(Inner->getCondition());
          llvm::Value *NewCond = Bld.CreateAnd(C, NotC2);
          Outer->setCondition(NewCond);
          Outer->setTrueValue(Inner->getFalseValue());
          Outer->setFalseValue(S);
          Outer->copyFastMathFlags(llvm::FastMathFlags());
          Inner->eraseFromParent();
          changed = true;
          continue;
        }
      }
    }
  }
  return changed;
}

static bool fold_icmp_select_const_and_not_sext(llvm::Function &F) {
  bool changed = false;
  for (auto &BB : F) {
    for (auto It = BB.begin(); It != BB.end();) {
      auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
      if (!IC)
        continue;
      auto Pred = IC->getPredicate();
      if (Pred != llvm::ICmpInst::ICMP_EQ && Pred != llvm::ICmpInst::ICMP_NE)
        continue;
      auto *SI = llvm::dyn_cast<llvm::SelectInst>(IC->getOperand(0));
      auto *K2 = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
      if (!SI || !K2 || !K2->isZero())
        continue;
      bool const_on_false = llvm::isa<llvm::ConstantInt>(SI->getFalseValue());
      bool const_on_true = llvm::isa<llvm::ConstantInt>(SI->getTrueValue());
      if (const_on_false == const_on_true)
        continue;
      auto *K1 = llvm::cast<llvm::ConstantInt>(
          const_on_false ? SI->getFalseValue() : SI->getTrueValue());
      llvm::Value *VarArm = const_on_false ? SI->getTrueValue() : SI->getFalseValue();
      llvm::Value *BaseBool = nullptr;
      bool var_is_zero_when_true = false;
      llvm::Instruction *XorI = nullptr;
      llvm::Instruction *ExtI = nullptr;
      if (auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(VarArm);
          BO && BO->getOpcode() == llvm::Instruction::Xor) {
        auto *AllOnes = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1));
        auto *SE = llvm::dyn_cast<llvm::SExtInst>(BO->getOperand(0));
        if (AllOnes && AllOnes->isAllOnesValue() && SE &&
            SE->getSrcTy()->isIntegerTy(1)) {
          BaseBool = SE->getOperand(0);
          var_is_zero_when_true = true;
          XorI = BO;
          ExtI = SE;
        }
      } else if (auto *SE = llvm::dyn_cast<llvm::SExtInst>(VarArm);
                 SE && SE->getSrcTy()->isIntegerTy(1)) {
        BaseBool = SE->getOperand(0);
        var_is_zero_when_true = false;
        ExtI = SE;
      } else if (auto *ZE = llvm::dyn_cast<llvm::ZExtInst>(VarArm);
                 ZE && ZE->getSrcTy()->isIntegerTy(1)) {
        BaseBool = ZE->getOperand(0);
        var_is_zero_when_true = false;
        ExtI = ZE;
      }
      if (!BaseBool)
        continue;
      bool is_eq = (Pred == llvm::ICmpInst::ICMP_EQ);
      bool const_res = is_eq ? K1->isZero() : !K1->isZero();
      bool want_base = is_eq ? var_is_zero_when_true : !var_is_zero_when_true;
      llvm::IRBuilder<> B(IC);
      llvm::Value *ArmBool = want_base ? BaseBool : B.CreateNot(BaseBool);
      llvm::Value *C = SI->getCondition();
      llvm::Value *Res = nullptr;
      if (const_on_false) {
        if (!const_res) {
          Res = B.CreateAnd(C, ArmBool);
        } else {
          Res = B.CreateOr(B.CreateNot(C), ArmBool);
        }
      } else {
        if (const_res) {
          Res = B.CreateOr(C, ArmBool);
        } else {
          Res = B.CreateAnd(B.CreateNot(C), ArmBool);
        }
      }
      IC->replaceAllUsesWith(Res);
      IC->eraseFromParent();
      if (SI->use_empty()) SI->eraseFromParent();
      if (XorI && XorI->use_empty()) XorI->eraseFromParent();
      if (ExtI && ExtI->use_empty()) ExtI->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

/* InstCombinerImpl::visitSelectInst (foldSelectCastOfConstant) for chained FPExt:
 *   select i1 C, float ConstFP, (fpext half X to float)
 *   -> fpext half (select i1 C, half ConstFP_h, half X) to float
 * when ConstFP converts losslessly to half, FPExt is single-use, and the select
 * is part of a chained select sequence. Also applies complexity swap on fmul/fadd
 * users of the resulting FPExt (complexity 2 < complexity 3). */
static bool can_losslessly_narrow_fp(const llvm::ConstantFP *CFP,
                                     llvm::Type *SrcTy,
                                     llvm::Constant *&OutConst) {
  if (!CFP || !SrcTy || !SrcTy->isFloatingPointTy())
    return false;
  llvm::APFloat Val = CFP->getValueAPF();
  bool LosesInfo = false;
  auto Status = Val.convert(SrcTy->getFltSemantics(),
                            llvm::APFloat::rmNearestTiesToEven, &LosesInfo);
  if (Status != llvm::APFloat::opOK || LosesInfo)
    return false;
  OutConst = llvm::ConstantFP::get(SrcTy, Val);
  return true;
}

static bool fold_select_fpext_const(llvm::Function &F) {
  bool any_changed = false;
  bool iter_changed = true;
  while (iter_changed) {
    iter_changed = false;
    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        auto *SI = llvm::dyn_cast<llvm::SelectInst>(&*It++);
        if (!SI || !SI->getType()->isFloatingPointTy())
          continue;
        llvm::FPExtInst *Ext = nullptr;
        llvm::ConstantFP *CFP = nullptr;
        bool ext_on_false = false;
        if (auto *E = llvm::dyn_cast<llvm::FPExtInst>(SI->getFalseValue());
            E && E->hasOneUse()) {
          if (auto *C = llvm::dyn_cast<llvm::ConstantFP>(SI->getTrueValue())) {
            Ext = E;
            CFP = C;
            ext_on_false = true;
          }
        } else if (auto *E = llvm::dyn_cast<llvm::FPExtInst>(SI->getTrueValue());
                   E && E->hasOneUse()) {
          if (auto *C = llvm::dyn_cast<llvm::ConstantFP>(SI->getFalseValue())) {
            Ext = E;
            CFP = C;
            ext_on_false = false;
          }
        }
        if (!Ext || !CFP)
          continue;
        llvm::Type *SrcTy = Ext->getSrcTy();
        llvm::Constant *NarrowC = nullptr;
        if (!can_losslessly_narrow_fp(CFP, SrcTy, NarrowC))
          continue;
        /* Only narrow chained selects (either inner operand is a SelectInst,
         * or sole user is another SelectInst with a losslessly narrowable ConstantFP). */
        bool is_chained = llvm::isa<llvm::SelectInst>(Ext->getOperand(0));
        if (!is_chained && SI->hasOneUse()) {
          if (auto *USI = llvm::dyn_cast<llvm::SelectInst>(*SI->user_begin())) {
            llvm::Value *Other =
                (USI->getTrueValue() == SI) ? USI->getFalseValue() : USI->getTrueValue();
            llvm::Constant *Dummy = nullptr;
            if (auto *UCFP = llvm::dyn_cast<llvm::ConstantFP>(Other);
                UCFP && can_losslessly_narrow_fp(UCFP, SrcTy, Dummy)) {
              is_chained = true;
            }
          }
        }
        if (!is_chained)
          continue;
        llvm::Value *SrcV = Ext->getOperand(0);
        llvm::Value *NewT = ext_on_false ? NarrowC : SrcV;
        llvm::Value *NewF = ext_on_false ? SrcV : NarrowC;
        llvm::SelectInst *NewSel =
            llvm::SelectInst::Create(SI->getCondition(), NewT, NewF, "", SI);
        auto *NewExt = new llvm::FPExtInst(NewSel, SI->getType(), "", SI);
        SI->replaceAllUsesWith(NewExt);
        SI->eraseFromParent();
        if (Ext->use_empty())
          Ext->eraseFromParent();
        /* Complexity canonicalization: FPExt (2) on LHS vs complexity-3 RHS. */
        for (llvm::User *U : NewExt->users()) {
          auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(U);
          if (!BO || (BO->getOpcode() != llvm::Instruction::FMul &&
                      BO->getOpcode() != llvm::Instruction::FAdd))
            continue;
          if (BO->getOperand(0) == NewExt) {
            llvm::Value *RHS = BO->getOperand(1);
            if (llvm::isa<llvm::CallInst>(RHS) ||
                llvm::isa<llvm::BinaryOperator>(RHS) ||
                llvm::isa<llvm::SelectInst>(RHS) ||
                llvm::isa<llvm::PHINode>(RHS) ||
                llvm::isa<llvm::ExtractElementInst>(RHS)) {
              BO->swapOperands();
            }
          }
        }
        iter_changed = true;
        any_changed = true;
      }
    }
  }
  return any_changed;
}

static bool run_mali_ic_native(llvm::Function &F, llvm::DominatorTree &DT) {
  const llvm::DataLayout &DL = F.getParent()->getDataLayout();
  llvm::SimplifyQuery SQ(DL, /*TLI=*/nullptr, &DT);
  bool any_changed = false;
  for (int iter = 0; iter < 6; ++iter) {
    bool c = false;
    c |= fold_phi_arg_bitcast(F, DL);
    /* InstCombinerImpl::visitTrunc: trunc (sext i1 X to iN) to iM -> sext i1 X to iM */
    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        auto *TI = llvm::dyn_cast<llvm::TruncInst>(&*It++);
        if (!TI)
          continue;
        auto *SI = llvm::dyn_cast<llvm::SExtInst>(TI->getOperand(0));
        if (SI && SI->getSrcTy()->isIntegerTy(1) &&
            TI->getDestTy()->getIntegerBitWidth() > 1) {
          llvm::IRBuilder<> B(TI);
          llvm::Value *NewSExt = B.CreateSExt(SI->getOperand(0), TI->getDestTy());
          TI->replaceAllUsesWith(NewSExt);
          TI->eraseFromParent();
          c = true;
        }
      }
    }
    c |= fold_multiuse_pow2_sext_abs(F);
    /* InstCombinerImpl::visitSub: sub C, (llvm.abs.i32(ashr _, 31, false)) -> sub nsw
     * since ashr(_, 31) is in {-1, 0} and abs is in {0, 1}, so C - abs cannot signed-overflow
     * when C != INT_MIN. */
    for (auto &BB : F) {
      for (auto &Inst : BB) {
        auto *Sub = llvm::dyn_cast<llvm::BinaryOperator>(&Inst);
        if (!Sub || Sub->getOpcode() != llvm::Instruction::Sub || Sub->hasNoSignedWrap())
          continue;
        auto *LC = llvm::dyn_cast<llvm::ConstantInt>(Sub->getOperand(0));
        auto *CI = llvm::dyn_cast<llvm::CallInst>(Sub->getOperand(1));
        if (!LC || !CI || CI->getIntrinsicID() != llvm::Intrinsic::abs)
          continue;
        if (LC->isMinValue(/*isSigned=*/true))
          continue;
        bool is_m1_0 = false;
        if (auto *AShr = llvm::dyn_cast<llvm::BinaryOperator>(CI->getArgOperand(0));
            AShr && AShr->getOpcode() == llvm::Instruction::AShr) {
          auto *ShAmt = llvm::dyn_cast<llvm::ConstantInt>(AShr->getOperand(1));
          if (ShAmt && ShAmt->getZExtValue() == Sub->getType()->getIntegerBitWidth() - 1)
            is_m1_0 = true;
        } else if (auto *SI = llvm::dyn_cast<llvm::SelectInst>(CI->getArgOperand(0))) {
          auto *TC = llvm::dyn_cast<llvm::ConstantInt>(SI->getTrueValue());
          auto *FC = llvm::dyn_cast<llvm::ConstantInt>(SI->getFalseValue());
          if (TC && FC && ((TC->isAllOnesValue() && FC->isZero()) ||
                           (FC->isAllOnesValue() && TC->isZero())))
            is_m1_0 = true;
        }
        if (is_m1_0) {
          Sub->setHasNoSignedWrap(true);
          c = true;
        }
      }
    }
    c |= simplify_complementary_selects(F);
    c |= fold_select_bitcast_op_op(F);
    c |= fold_select_under_same_cond(F);
    c |= fold_select_value_equiv_binop(F);
    c |= fold_binop_into_select(F, SQ);
    c |= fold_fptrunc_fpext_into_select(F, /*do_trunc=*/true, /*do_ext=*/false);
    c |= fold_select_of_select_native(F);
    c |= fold_fptrunc_fpext_into_select(F, /*do_trunc=*/false, /*do_ext=*/true);
    c |= fold_select_fpext_const(F);
    c |= fold_icmp_select_const_and_not_sext(F);
    c |= fold_bool_and_sext_select_chains(F);
    c |= reassociate_const_or(F);
    c |= fold_fneg_fmul_fcmp(F);
    c |= fold_bool_select_and_demorgan(F);
    /* InstCombinerImpl::foldICmpShlConstant:
     * icmp ult/uge (shl iN X, C), SignBit  (and slt/sge ..., 0)
     * -> icmp eq/ne (and iN X, (1 << (N - 1 - C))), 0 */
    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        auto *IC = llvm::dyn_cast<llvm::ICmpInst>(&*It++);
        if (!IC)
          continue;
        auto *Shl = llvm::dyn_cast<llvm::BinaryOperator>(IC->getOperand(0));
        auto *CmpC = llvm::dyn_cast<llvm::ConstantInt>(IC->getOperand(1));
        if (!Shl || Shl->getOpcode() != llvm::Instruction::Shl || !Shl->hasOneUse() || !CmpC)
          continue;
        auto *ShAmtC = llvm::dyn_cast<llvm::ConstantInt>(Shl->getOperand(1));
        if (!ShAmtC)
          continue;
        unsigned BW = Shl->getType()->getIntegerBitWidth();
        if (BW < 2 || BW > 64)
          continue;
        uint64_t ShAmt = ShAmtC->getZExtValue();
        if (ShAmt == 0 || ShAmt >= BW)
          continue;
        auto Pred = IC->getPredicate();
        llvm::APInt SignBit = llvm::APInt::getSignMask(BW);
        bool is_eq = false;
        bool matched = false;
        if (Pred == llvm::ICmpInst::ICMP_ULT && CmpC->getValue() == SignBit) {
          matched = true;
          is_eq = true;
        } else if (Pred == llvm::ICmpInst::ICMP_UGE && CmpC->getValue() == SignBit) {
          matched = true;
          is_eq = false;
        } else if (Pred == llvm::ICmpInst::ICMP_SGE && CmpC->isZero()) {
          matched = true;
          is_eq = true;
        } else if (Pred == llvm::ICmpInst::ICMP_SLT && CmpC->isZero()) {
          matched = true;
          is_eq = false;
        }
        if (!matched)
          continue;
        llvm::APInt Mask(BW, 1ULL << (BW - 1 - ShAmt));
        llvm::IRBuilder<> B(IC);
        llvm::Value *Masked = B.CreateAnd(Shl->getOperand(0), llvm::ConstantInt::get(Shl->getType(), Mask));
        llvm::Value *Zero = llvm::ConstantInt::get(Shl->getType(), 0);
        llvm::Value *NewIC = is_eq ? B.CreateICmpEQ(Masked, Zero) : B.CreateICmpNE(Masked, Zero);
        IC->replaceAllUsesWith(NewIC);
        IC->eraseFromParent();
        if (Shl->use_empty())
          Shl->eraseFromParent();
        c = true;
      }
    }
    /* InstCombinerImpl::foldOrOfFCmps / foldAndOfFCmps:
     * or/and (fcmp p1 X, Y), (fcmp p2 X, Y) -> fcmp (p1 |/& p2) X, Y */
    for (auto &BB : F) {
      for (auto It = BB.begin(); It != BB.end();) {
        auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&*It++);
        if (!BO || (BO->getOpcode() != llvm::Instruction::Or &&
                    BO->getOpcode() != llvm::Instruction::And))
          continue;
        auto *FC0 = llvm::dyn_cast<llvm::FCmpInst>(BO->getOperand(0));
        auto *FC1 = llvm::dyn_cast<llvm::FCmpInst>(BO->getOperand(1));
        if (!FC0 || !FC1)
          continue;
        if (!FC0->hasOneUse() && !FC1->hasOneUse())
          continue;
        llvm::Value *X0 = FC0->getOperand(0), *Y0 = FC0->getOperand(1);
        llvm::Value *X1 = FC1->getOperand(0), *Y1 = FC1->getOperand(1);
        auto P0 = FC0->getPredicate();
        auto P1 = FC1->getPredicate();
        if (X0 == Y1 && Y0 == X1) {
          P1 = llvm::FCmpInst::getSwappedPredicate(P1);
        } else if (!(X0 == X1 && Y0 == Y1)) {
          continue;
        }
        auto pred_to_mask = [](llvm::CmpInst::Predicate P) -> unsigned {
          switch (P) {
            case llvm::CmpInst::FCMP_FALSE: return 0;
            case llvm::CmpInst::FCMP_OEQ:   return 1;
            case llvm::CmpInst::FCMP_OGT:   return 2;
            case llvm::CmpInst::FCMP_OGE:   return 3;
            case llvm::CmpInst::FCMP_OLT:   return 4;
            case llvm::CmpInst::FCMP_OLE:   return 5;
            case llvm::CmpInst::FCMP_ONE:   return 6;
            case llvm::CmpInst::FCMP_ORD:   return 7;
            case llvm::CmpInst::FCMP_UNO:   return 8;
            case llvm::CmpInst::FCMP_UEQ:   return 9;
            case llvm::CmpInst::FCMP_UGT:   return 10;
            case llvm::CmpInst::FCMP_UGE:   return 11;
            case llvm::CmpInst::FCMP_ULT:   return 12;
            case llvm::CmpInst::FCMP_ULE:   return 13;
            case llvm::CmpInst::FCMP_UNE:   return 14;
            case llvm::CmpInst::FCMP_TRUE:  return 15;
            default: return 16;
          }
        };
        static const llvm::CmpInst::Predicate kMaskToPred[16] = {
          llvm::CmpInst::FCMP_FALSE, llvm::CmpInst::FCMP_OEQ,
          llvm::CmpInst::FCMP_OGT,   llvm::CmpInst::FCMP_OGE,
          llvm::CmpInst::FCMP_OLT,   llvm::CmpInst::FCMP_OLE,
          llvm::CmpInst::FCMP_ONE,   llvm::CmpInst::FCMP_ORD,
          llvm::CmpInst::FCMP_UNO,   llvm::CmpInst::FCMP_UEQ,
          llvm::CmpInst::FCMP_UGT,   llvm::CmpInst::FCMP_UGE,
          llvm::CmpInst::FCMP_ULT,   llvm::CmpInst::FCMP_ULE,
          llvm::CmpInst::FCMP_UNE,   llvm::CmpInst::FCMP_TRUE,
        };
        unsigned M0 = pred_to_mask(P0), M1 = pred_to_mask(P1);
        if (M0 >= 16 || M1 >= 16)
          continue;
        unsigned M = (BO->getOpcode() == llvm::Instruction::Or) ? (M0 | M1) : (M0 & M1);
        llvm::IRBuilder<> B(BO);
        llvm::Value *NewV = nullptr;
        if (M == 0) {
          NewV = llvm::ConstantInt::getFalse(BO->getType());
        } else if (M == 15) {
          NewV = llvm::ConstantInt::getTrue(BO->getType());
        } else {
          NewV = B.CreateFCmp(kMaskToPred[M], X0, Y0);
        }
        BO->replaceAllUsesWith(NewV);
        BO->eraseFromParent();
        if (FC0->use_empty()) FC0->eraseFromParent();
        if (FC1->use_empty()) FC1->eraseFromParent();
        c = true;
      }
    }
    c |= fold_icmp_neg_sext_i1(F);
    c |= simplify_and_sweep_dead(F, SQ);
    if (!c)
      break;
    any_changed = true;
  }
  return any_changed;
}

/* Mali Valhall hardware-disjoint address-space AliasAnalysis:
 * On Mali Valhall, addrspace(0) (private/TLS), addrspace(1) (global/SSBO),
 * addrspace(3) (workgroup shared/WLS), and addrspace(4) (constant) are
 * physically disjoint memory spaces and never alias each other. */
class MaliAddrSpaceAAResult : public llvm::AAResultBase<MaliAddrSpaceAAResult> {
public:
  bool invalidate(llvm::Function &, const llvm::PreservedAnalyses &,
                  llvm::FunctionAnalysisManager::Invalidator &) {
    return false;
  }
  llvm::AliasResult alias(const llvm::MemoryLocation &LocA,
                          const llvm::MemoryLocation &LocB,
                          llvm::AAQueryInfo &AAQI) {
    if (LocA.Ptr && LocB.Ptr) {
      auto *TyA = llvm::dyn_cast<llvm::PointerType>(LocA.Ptr->getType());
      auto *TyB = llvm::dyn_cast<llvm::PointerType>(LocB.Ptr->getType());
      if (TyA && TyB) {
        unsigned ASA = TyA->getAddressSpace();
        unsigned ASB = TyB->getAddressSpace();
        if (ASA != ASB)
          return llvm::AliasResult::NoAlias;
      }
    }
    return llvm::AAResultBase<MaliAddrSpaceAAResult>::alias(LocA, LocB, AAQI);
  }
};

class MaliAddrSpaceAA : public llvm::AnalysisInfoMixin<MaliAddrSpaceAA> {
  friend llvm::AnalysisInfoMixin<MaliAddrSpaceAA>;
  static llvm::AnalysisKey Key;
public:
  using Result = MaliAddrSpaceAAResult;
  Result run(llvm::Function &, llvm::FunctionAnalysisManager &) {
    return MaliAddrSpaceAAResult();
  }
};
llvm::AnalysisKey MaliAddrSpaceAA::Key;

/* Mali Valhall TargetTransformInfo (MaliTTIImpl::getUserCost 0x0242c210):
 * - Cheap/pure @llvm.bifrost.* intrinsics have TCC_Basic (1) instead of
 *   unknown-call TCC_Expensive (4), matching MaliTTIImpl::getIntrinsicInstrCost.
 * - ExtractElement/InsertElement paired with InsertElement/ExtractElement/Select
 *   have TCC_Free (0), matching 0x242c570..0x242c5c0. */
class MaliTTIImpl : public llvm::TargetTransformInfoImplCRTPBase<MaliTTIImpl> {
  using BaseT = llvm::TargetTransformInfoImplCRTPBase<MaliTTIImpl>;
  static bool isExpensiveBifrostIntrinsic(llvm::StringRef Name) {
    /* Exact 68-entry 0x0242b5e0 table from MaliTTIImpl::getIntrinsicInstrCost
     * (0x0242b4d0) in libGLES_mali.so: returns 4 * numElems -> TCC_Expensive (4). */
    static const char *const kExpensive[] = {
        "llvm.bifrost.acos", "llvm.bifrost.acosh", "llvm.bifrost.asin",
        "llvm.bifrost.asinh", "llvm.bifrost.atan", "llvm.bifrost.atan2",
        "llvm.bifrost.atanh", "llvm.bifrost.atest", "llvm.bifrost.blend",
        "llvm.bifrost.cbrt", "llvm.bifrost.cos.", "llvm.bifrost.cosh",
        "llvm.bifrost.cospi", "llvm.bifrost.cubemap", "llvm.bifrost.discard",
        "llvm.bifrost.divide", "llvm.bifrost.dual.", "llvm.bifrost.exp",
        "llvm.bifrost.fast.length", "llvm.bifrost.fast.normalize",
        "llvm.bifrost.half.", "llvm.bifrost.length", "llvm.bifrost.log",
        "llvm.bifrost.normalize", "llvm.bifrost.powr", "llvm.bifrost.recip",
        "llvm.bifrost.rsqrt", "llvm.bifrost.sin.", "llvm.bifrost.sinh",
        "llvm.bifrost.sinpi", "llvm.bifrost.sqrt", "llvm.bifrost.tanh",
        "llvm.bifrost.texture", "llvm.bifrost.ublend",
        "llvm.bifrost.yuv.fast.transform", "llvm.pow."};
    for (const char *P : kExpensive) {
      if (Name.startswith(P))
        return true;
    }
    return false;
  }
  static bool isFreeBifrostIntrinsic(llvm::StringRef Name) {
    /* Exact 21-entry free list from MaliTTIImpl::getUserCost (0x0242c210):
     * 0x9e5..0x9f4 (fptosi/fptoui), 0xa41 (ld.uniform), 0xa42 (ld.uniform.fau),
     * 0xa7d (read.fau), 0x9c7 (default.uniform.buffer),
     * 0xa17 (get.uniform.buffer.offset). */
    return Name.startswith("llvm.bifrost.ld.uniform.") ||
           Name.startswith("llvm.bifrost.read.fau") ||
           Name == "llvm.bifrost.default.uniform.buffer" ||
           Name.startswith("llvm.bifrost.get.uniform.buffer.offset") ||
           Name.startswith("llvm.bifrost.fptosi.") ||
           Name.startswith("llvm.bifrost.fptoui.");
  }
public:
  explicit MaliTTIImpl(const llvm::DataLayout &DL) : BaseT(DL) {}
  llvm::InstructionCost getArithmeticInstrCost(
      unsigned Opcode, llvm::Type *Ty,
      llvm::TargetTransformInfo::TargetCostKind CostKind,
      llvm::TargetTransformInfo::OperandValueKind Opd1Info =
          llvm::TargetTransformInfo::OK_AnyValue,
      llvm::TargetTransformInfo::OperandValueKind Opd2Info =
          llvm::TargetTransformInfo::OK_AnyValue,
      llvm::TargetTransformInfo::OperandValueProperties Opd1PropInfo =
          llvm::TargetTransformInfo::OP_None,
      llvm::TargetTransformInfo::OperandValueProperties Opd2PropInfo =
          llvm::TargetTransformInfo::OP_None,
      llvm::ArrayRef<const llvm::Value *> Args = llvm::None,
      const llvm::Instruction *CxtI = nullptr) const {
    /* MaliTTIImpl::getArithmeticInstrCost (0x0242b2f0):
     * FP scalar/vector arithmetic has base cost 2 (vs 1 for integer),
     * multiplied by vector element count and doubled for 64-bit scalars. */
    if (Ty) {
      llvm::Type *ScalarTy = Ty->getScalarType();
      unsigned BaseCost = ScalarTy->isFloatingPointTy() ? 2u : 1u;
      if (ScalarTy->getScalarSizeInBits() == 64)
        BaseCost *= 2u;
      if (auto *FVTy = llvm::dyn_cast<llvm::FixedVectorType>(Ty))
        BaseCost *= FVTy->getNumElements();
      return BaseCost;
    }
    return BaseT::getArithmeticInstrCost(Opcode, Ty, CostKind, Opd1Info,
                                         Opd2Info, Opd1PropInfo, Opd2PropInfo,
                                         Args, CxtI);
  }
  llvm::InstructionCost getUserCost(
      const llvm::User *U,
      llvm::ArrayRef<const llvm::Value *> Operands,
      llvm::TargetTransformInfo::TargetCostKind CostKind) {
    if (const auto *CB = llvm::dyn_cast<llvm::CallBase>(U)) {
      if (const llvm::Function *Callee = CB->getCalledFunction()) {
        llvm::StringRef Name = Callee->getName();
        if (isExpensiveBifrostIntrinsic(Name))
          return llvm::TargetTransformInfo::TCC_Expensive;
        if (isFreeBifrostIntrinsic(Name))
          return llvm::TargetTransformInfo::TCC_Free;
        if (Name.startswith("llvm.fma.") || Name.startswith("llvm.fabs.") ||
            Name.startswith("llvm.minnum.") || Name.startswith("llvm.maxnum.")) {
          return llvm::TargetTransformInfo::TCC_Basic;
        }
        if (Name.startswith("llvm.bifrost.")) {
          return llvm::TargetTransformInfo::TCC_Basic;
        }
      }
    }
    /* MaliTTIImpl::getArithmeticInstrCost (0x0242b2f0): FP arithmetic ops
     * (fadd, fsub, fmul, fdiv, frem, fneg) cost 2 per element under TCK_SizeAndLatency. */
    if (const auto *I = llvm::dyn_cast<llvm::Instruction>(U)) {
      unsigned Opc = I->getOpcode();
      if (Opc == llvm::Instruction::FAdd || Opc == llvm::Instruction::FSub ||
          Opc == llvm::Instruction::FMul || Opc == llvm::Instruction::FDiv ||
          Opc == llvm::Instruction::FRem || Opc == llvm::Instruction::FNeg) {
        return getArithmeticInstrCost(Opc, I->getType(), CostKind);
      }
    }
    /* BasicTTIImplBase<MaliTTIImpl>::getCastInstrCost (0x01f6aef0):
     * Non-pointer bitcasts (e.g. float <-> i32) cost TCC_Basic (1) under
     * TCK_SizeAndLatency rather than TCC_Free (0), matching Mali's
     * FoldTwoEntryPHINode cost accounting. */
    if (const auto *BC = llvm::dyn_cast<llvm::BitCastInst>(U)) {
      if (!BC->getSrcTy()->isPointerTy() && !BC->getDestTy()->isPointerTy()) {
        return llvm::TargetTransformInfo::TCC_Basic;
      }
    }
    /* MaliTTIImpl::getUserCost (0x0242c570..0x0242c5c0): ExtractElement /
     * InsertElement paired with PHI, InsertElement, or ExtractElement is TCC_Free. */
    if (llvm::isa<llvm::ExtractElementInst>(U)) {
      if (!Operands.empty() &&
          (llvm::isa<llvm::InsertElementInst>(Operands[0]) ||
           llvm::isa<llvm::PHINode>(Operands[0]) ||
           llvm::isa<llvm::SelectInst>(Operands[0])))
        return llvm::TargetTransformInfo::TCC_Free;
    }
    if (llvm::isa<llvm::InsertElementInst>(U)) {
      if (Operands.size() >= 2 &&
          (llvm::isa<llvm::ExtractElementInst>(Operands[1]) ||
           llvm::isa<llvm::PHINode>(Operands[1]) ||
           llvm::isa<llvm::SelectInst>(Operands[1])))
        return llvm::TargetTransformInfo::TCC_Free;
    }
    return BaseT::getUserCost(U, Operands, CostKind);
  }
};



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

  /* Match libGLES_mali.so: discard value names AFTER parsing textual IR. */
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
  } else if (pass_id == PYLLVM_NEWPM_MALI_IC) {
    for (auto &F : *M) {
      if (F.isDeclaration())
        continue;
      llvm::DominatorTree DT(F);
      if (run_mali_ic_native(F, DT))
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
        FPM.addPass(llvm::JumpThreadingPass());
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
