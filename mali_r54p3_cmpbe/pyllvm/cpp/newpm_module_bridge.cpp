/*
 * newpm_module_bridge.cpp — Lossless Mali r54p3 textual LLVM IR <-> llvm::Module bridge.
 */

#include "newpm_internal.h"

#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace pyllvm::newpm {

static const char *kValhallDataLayout =
    "e-m:e-p:64:64-p1:64:64-p2:64:64-p3:64:64-p4:64:64-p5:64:64-p6:64:64"
    "-p7:64:64-p8:64:64-p9:64:64-p10:64:64-p11:64:64-p12:64:64-p13:64:64"
    "-p14:64:64-p15:64:64-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128"
    "-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64";

/* Locate the `define ... { ... }` function span in `ir_text`.
 * Includes an immediately preceding `; Function Attrs:` comment line if present. */

FuncSpan find_function_span(const std::string &ir) {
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
std::string rewrite_malinnan_to_nnan(const std::string &text) {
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
std::string rewrite_nnan_to_malinnan(const std::string &text) {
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

std::string build_parseable_module(const std::string &func_ir_nnan,
                                          const std::string &orig_ir,
                                          std::set<int> &out_md_ids,
                                          bool allow_speculatable) {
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
    if (callee == "@llvm.bifrost.get.attribute.index") {
      attr = "#3"; /* side-effecting: never readnone/DCE */
    } else if (callee == "@llvm.bifrost.get.cumulative.coverage" ||
               callee == "@llvm.bifrost.get.buffer.of") {
      attr = "#1"; /* Oracle: nounwind readnone (get.buffer.of is readnone speculatable) */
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
        callee.rfind("@llvm.bifrost.lea.attr.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.allocate.fau.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.cubemap", 0) == 0 ||
        callee.rfind("@llvm.bifrost.delta.", 0) == 0 ||
        callee.rfind("@llvm.bifrost.viewport.transform", 0) == 0 ||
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

  /* Parse !symb.sinp / !symb.sout metadata (compact or YAML) so MaliIndexAllocationPass
   * can allocate exact attribute/varying slots inside llvm::Module. */
  {
    struct SymbRow {
      std::string kind;
      int md_id;
      int slots;
      int ord;
      int fixed_loc;
    };
    std::vector<SymbRow> symb_rows;
    {
      std::istringstream siss(orig_ir);
      std::string sline;
      while (std::getline(siss, sline)) {
        std::string st = trim_str(sline);
        if (st.size() < 16 || st[0] != '!' || !std::isdigit(static_cast<unsigned char>(st[1])))
          continue;
        size_t eq = st.find(" = !{!\"");
        if (eq == std::string::npos) continue;
        int md_id = std::stoi(st.substr(1, eq - 1));
        size_t ks = eq + 7;
        std::string kind;
        if (st.compare(ks, 5, "sinp\"") == 0) kind = "sinp";
        else if (st.compare(ks, 5, "sout\"") == 0) kind = "sout";
        else continue;
        /* Parse remaining `i32 <val>` operands: slots, ord[, fixed_loc] */
        std::vector<int> vals;
        size_t cur = ks + 5;
        while (cur < st.size()) {
          size_t ip = st.find("i32 ", cur);
          if (ip == std::string::npos) break;
          size_t ns = ip + 4;
          size_t ne = ns;
          if (ne < st.size() && st[ne] == '-') ++ne;
          while (ne < st.size() && std::isdigit(static_cast<unsigned char>(st[ne]))) ++ne;
          if (ne > ns) vals.push_back(std::stoi(st.substr(ns, ne - ns)));
          cur = ne;
        }
        if (vals.size() >= 2) {
          symb_rows.push_back({kind, md_id, vals[0], vals[1],
                               vals.size() >= 3 ? vals[2] : -1});
        }
      }
    }
    if (symb_rows.empty() && orig_ir.find("!!*\"---") != std::string::npos) {
      std::map<int, std::pair<std::string, int>> md_kind_ord;
      std::istringstream liss(orig_ir);
      std::string lline;
      while (std::getline(liss, lline)) {
        std::string kind;
        if (lline.rfind("!symb.sinp = !{", 0) == 0) kind = "sinp";
        else if (lline.rfind("!symb.sout = !{", 0) == 0) kind = "sout";
        else continue;
        int ord = 0;
        size_t p_idx = lline.find('{');
        while (p_idx != std::string::npos && p_idx < lline.size()) {
          size_t bang = lline.find('!', p_idx);
          if (bang == std::string::npos) break;
          size_t ns = bang + 1, ne = ns;
          while (ne < lline.size() && std::isdigit(static_cast<unsigned char>(lline[ne]))) ++ne;
          if (ne > ns) {
            md_kind_ord[std::stoi(lline.substr(ns, ne - ns))] = {kind, ord++};
          }
          p_idx = ne;
        }
      }
      size_t pos = 0;
      while ((pos = orig_ir.find(" = !{!!*\"---\n", pos)) != std::string::npos) {
        size_t ls = orig_ir.rfind('\n', pos);
        ls = (ls == std::string::npos) ? 0 : ls + 1;
        if (ls < pos && orig_ir[ls] == '!') {
          int mid = std::stoi(orig_ir.substr(ls + 1, pos - (ls + 1)));
          auto it = md_kind_ord.find(mid);
          size_t end_y = orig_ir.find("\n...\n\"}", pos);
          if (it != md_kind_ord.end() && end_y != std::string::npos) {
            std::string body = orig_ir.substr(pos + 13, end_y - (pos + 13));
            int slots = 1, fixed_loc = -1;
            std::istringstream biss(body);
            std::string bl;
            while (std::getline(biss, bl)) {
              if (bl.rfind("296: ", 0) == 0) {
                int lv = std::stoi(trim_str(bl.substr(5)));
                if (lv < 65535) fixed_loc = lv;
              } else {
                std::string tr = trim_str(bl);
                if (tr.rfind("370: ", 0) == 0) {
                  slots = std::stoi(trim_str(tr.substr(5)));
                }
              }
            }
            symb_rows.push_back({it->second.first, mid, slots, it->second.second, fixed_loc});
          }
          pos = (end_y != std::string::npos) ? end_y + 7 : pos + 13;
        } else {
          pos += 13;
        }
      }
    }
    if (!symb_rows.empty()) {
      int next_symb_id = all_md_ids.empty() ? 100000 : (*all_md_ids.rbegin() + 1000);
      oss << "!__pyllvm_symb_slots = !{";
      for (size_t i = 0; i < symb_rows.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << "!" << (next_symb_id + static_cast<int>(i));
      }
      oss << "}\n";
      for (size_t i = 0; i < symb_rows.size(); ++i) {
        oss << "!" << (next_symb_id + static_cast<int>(i))
            << " = !{!\"" << symb_rows[i].kind << "\", i32 " << symb_rows[i].md_id
            << ", i32 " << symb_rows[i].slots << ", i32 " << symb_rows[i].ord
            << ", i32 " << symb_rows[i].fixed_loc << "}\n";
      }
    }
  }
  return oss.str();
}

/* Extract printed function from `M->print(os)` and remap printed `!<new_id>`
 * metadata numbers back to their original `!<orig_id>` numbers using the
 * `!<new_id> = !{!"__pyllvm_md_<orig_id>"}` table emitted at the bottom. */
std::string extract_and_remap_function(const std::string &printed_mod) {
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

/* Restore each BasicBlock's LLVM UseList order to match the input IR's
 * `; preds = %A, %B, ...` order BEFORE running any NewPM pass.
 * parseAssemblyString prepends branch uses in textual order, which reverses
 * predecessors(BB) relative to Mali's in-memory Module. Sorting each BB's
 * use-list up front ensures predecessors(BB) iterates in exact Oracle order
 * throughout SimplifyCFG / JumpThreading / GVN even when blocks are removed
 * or rewired. */
void restore_bb_use_lists_from_orig_preds(llvm::Function &F,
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
std::string restore_input_preds_order(const std::string &orig_fn,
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

}  // namespace pyllvm::newpm
