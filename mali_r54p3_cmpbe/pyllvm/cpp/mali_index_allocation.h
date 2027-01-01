#pragma once

#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace pyllvm_mali {

/* Mali::MaliIndexAllocation (libGLES_mali.so 0x024673c0 / 0x02467800 / 0x024685d4).
 *
 * Reads `!__pyllvm_symb_slots` (normalized from `!symb.sinp` and `!symb.sout`
 * by newpm_module_bridge.cpp), allocates concrete attribute/varying slot
 * indices per namespace using MaliIndexAllocationImpl's 6-bucket priority
 * order, replaces every `@llvm.bifrost.get.attribute.index(metadata !M)` call
 * with its allocated `i32` constant, and constant-folds any exposed
 * `add i32 C1, C2` instructions.
 */
struct MaliIndexAllocationPass
    : public llvm::PassInfoMixin<MaliIndexAllocationPass> {

  struct SymbEntry {
    int Slots = 1;
    int OrderIdx = 0;
    int FixedLoc = -1;  // -1 if unset
  };

  static int extractMetadataId(const llvm::Value *V,
                               const std::map<const llvm::MDNode *, int> &AnchorMap) {
    auto *MAV = llvm::dyn_cast<llvm::MetadataAsValue>(V);
    if (!MAV)
      return -1;
    auto *N = llvm::dyn_cast<llvm::MDNode>(MAV->getMetadata());
    if (!N)
      return -1;
    auto It = AnchorMap.find(N);
    if (It != AnchorMap.end())
      return It->second;
    if (N->getNumOperands() >= 1) {
      if (auto *MDS = llvm::dyn_cast<llvm::MDString>(N->getOperand(0))) {
        llvm::StringRef S = MDS->getString();
        if (S.startswith("__pyllvm_md_")) {
          int Id = -1;
          if (!S.drop_front(12).getAsInteger(10, Id))
            return Id;
        }
      }
    }
    return -1;
  }

  static std::map<int, int> allocateNamespace(
      const std::map<int, SymbEntry> &Entries,
      const std::set<int> &UsedMDs,
      const std::map<int, int> *Buckets) {
    std::map<int, int> SlotMap;
    std::vector<int> Packed;
    for (const auto &[MdId, E] : Entries) {
      if (!UsedMDs.count(MdId))
        continue;
      if (E.FixedLoc >= 0) {
        SlotMap[MdId] = E.FixedLoc;
      } else {
        Packed.push_back(MdId);
      }
    }

    if (Buckets != nullptr) {
      std::sort(Packed.begin(), Packed.end(), [&](int A, int B) {
        auto ItA = Buckets->find(A);
        auto ItB = Buckets->find(B);
        int BA = (ItA != Buckets->end()) ? ItA->second : 1;
        int BB = (ItB != Buckets->end()) ? ItB->second : 1;
        const auto &EA = Entries.at(A);
        const auto &EB = Entries.at(B);
        return std::make_tuple(BA, -EA.Slots, EA.OrderIdx) <
               std::make_tuple(BB, -EB.Slots, EB.OrderIdx);
      });
    } else {
      std::sort(Packed.begin(), Packed.end(), [&](int A, int B) {
        const auto &EA = Entries.at(A);
        const auto &EB = Entries.at(B);
        return std::make_tuple(-EA.Slots, EA.OrderIdx) <
               std::make_tuple(-EB.Slots, EB.OrderIdx);
      });
    }

    int CurSlot = 0;
    for (int MdId : Packed) {
      SlotMap[MdId] = CurSlot;
      CurSlot += Entries.at(MdId).Slots;
    }
    return SlotMap;
  }

  llvm::PreservedAnalyses run(llvm::Function &F,
                              llvm::FunctionAnalysisManager &) {
    llvm::Module &M = *F.getParent();

    // Build anchor map from !__pyllvm_id_<N> = !{!node}
    std::map<const llvm::MDNode *, int> AnchorMap;
    for (const llvm::NamedMDNode &NMD : M.named_metadata()) {
      llvm::StringRef Name = NMD.getName();
      if (Name.startswith("__pyllvm_id_") && NMD.getNumOperands() >= 1) {
        int OrigId = -1;
        if (!Name.drop_front(12).getAsInteger(10, OrigId)) {
          AnchorMap[NMD.getOperand(0)] = OrigId;
        }
      }
    }

    // Collect all @llvm.bifrost.get.attribute.index(metadata !M) calls.
    struct AttrCall {
      llvm::CallInst *CI;
      int MdId;
    };
    std::vector<AttrCall> AttrCalls;
    std::map<const llvm::Value *, int> ValToMd;
    std::set<int> UsedMDs;

    for (llvm::BasicBlock &BB : F) {
      for (llvm::Instruction &I : BB) {
        auto *CI = llvm::dyn_cast<llvm::CallInst>(&I);
        if (!CI)
          continue;
        llvm::Function *Callee = CI->getCalledFunction();
        if (!Callee || Callee->getName() != "llvm.bifrost.get.attribute.index" ||
            CI->arg_size() != 1)
          continue;
        int MdId = extractMetadataId(CI->getArgOperand(0), AnchorMap);
        if (MdId >= 0) {
          AttrCalls.push_back({CI, MdId});
          ValToMd[CI] = MdId;
          UsedMDs.insert(MdId);
        }
      }
    }

    if (AttrCalls.empty())
      return llvm::PreservedAnalyses::all();

    // Read normalized !__pyllvm_symb_slots metadata populated by newpm_module_bridge.cpp.
    std::map<int, SymbEntry> SinpEntries;
    std::map<int, SymbEntry> SoutEntries;
    if (llvm::NamedMDNode *SymbNMD = M.getNamedMetadata("__pyllvm_symb_slots")) {
      for (unsigned i = 0; i < SymbNMD->getNumOperands(); ++i) {
        llvm::MDNode *Node = SymbNMD->getOperand(i);
        if (!Node || Node->getNumOperands() < 5)
          continue;
        auto *KindS = llvm::dyn_cast<llvm::MDString>(Node->getOperand(0));
        auto *IdC = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(Node->getOperand(1));
        auto *SlotsC = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(Node->getOperand(2));
        auto *OrdC = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(Node->getOperand(3));
        auto *LocC = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(Node->getOperand(4));
        if (!KindS || !IdC || !SlotsC || !OrdC || !LocC)
          continue;
        SymbEntry E;
        E.Slots = static_cast<int>(SlotsC->getSExtValue());
        E.OrderIdx = static_cast<int>(OrdC->getSExtValue());
        E.FixedLoc = static_cast<int>(LocC->getSExtValue());
        if (KindS->getString() == "sinp")
          SinpEntries[static_cast<int>(IdC->getSExtValue())] = E;
        else if (KindS->getString() == "sout")
          SoutEntries[static_cast<int>(IdC->getSExtValue())] = E;
      }
    }

    // Classify !symb.sout buckets (matching MaliIndexAllocationImpl::run 0x24685d4).
    std::map<int, unsigned> MdAddrSpace;
    std::map<int, bool> MdIsScalarFP;
    std::map<int, std::string> MdLeaKind;

    for (llvm::BasicBlock &BB : F) {
      std::vector<llvm::Instruction *> BBInsts;
      for (llvm::Instruction &I : BB)
        BBInsts.push_back(&I);
      for (size_t i = 0; i < BBInsts.size(); ++i) {
        auto *CI = llvm::dyn_cast<llvm::CallInst>(BBInsts[i]);
        if (!CI || CI->arg_size() < 3)
          continue;
        llvm::Function *Callee = CI->getCalledFunction();
        if (!Callee || !Callee->getName().startswith("llvm.bifrost.lea.attr."))
          continue;
        auto It = ValToMd.find(CI->getArgOperand(2));
        if (It == ValToMd.end())
          continue;
        int MdId = It->second;
        if (!SoutEntries.count(MdId))
          continue;
        MdLeaKind[MdId] = Callee->getName().drop_front(22).str();
        for (size_t j = i + 1; j < std::min(i + 10, BBInsts.size()); ++j) {
          if (auto *ITP = llvm::dyn_cast<llvm::IntToPtrInst>(BBInsts[j])) {
            if (auto *PTy = llvm::dyn_cast<llvm::PointerType>(ITP->getType())) {
              MdAddrSpace[MdId] = PTy->getAddressSpace();
              llvm::Type *ElemTy = PTy->getNonOpaquePointerElementType();
              MdIsScalarFP[MdId] = (ElemTy->isHalfTy() || ElemTy->isFloatTy());
              break;
            }
          }
        }
      }
    }

    std::set<int> PosMDs;
    bool HasAS11 = false;
    for (const auto &[MdId, AS] : MdAddrSpace) {
      if (AS == 10)
        PosMDs.insert(MdId);
      if (AS == 11)
        HasAS11 = true;
    }
    std::set<int> IdvsCopyMDs;
    int MaxPosMD = PosMDs.empty() ? -1 : *PosMDs.rbegin();
    for (int PM : PosMDs) {
      if (SoutEntries.count(PM + 1)) {
        auto It = MdAddrSpace.find(PM + 1);
        if (It != MdAddrSpace.end() && It->second == 9)
          IdvsCopyMDs.insert(PM + 1);
      }
    }

    std::map<int, int> SoutBuckets;
    for (const auto &[MdId, E] : SoutEntries) {
      if (E.Slots > 1) {
        SoutBuckets[MdId] = 0;
        continue;
      }
      unsigned AS = MdAddrSpace.count(MdId) ? MdAddrSpace[MdId] : 9;
      bool IsScalarFP = MdIsScalarFP.count(MdId) ? MdIsScalarFP[MdId] : false;
      const std::string &LeaKind = MdLeaKind.count(MdId) ? MdLeaKind[MdId] : "";
      if (AS == 10)
        SoutBuckets[MdId] = 2;
      else if (AS == 11)
        SoutBuckets[MdId] = 3;
      else if (IdvsCopyMDs.count(MdId))
        SoutBuckets[MdId] = 5;
      else if (AS == 9 &&
               (LeaKind == "f16" ||
                (HasAS11 && !PosMDs.empty() && MdId > MaxPosMD + 1 && IsScalarFP)))
        SoutBuckets[MdId] = 4;
      else
        SoutBuckets[MdId] = 1;
    }

    std::map<int, int> SlotMap;
    for (const auto &KV : allocateNamespace(SinpEntries, UsedMDs, nullptr))
      SlotMap[KV.first] = KV.second;
    for (const auto &KV : allocateNamespace(SoutEntries, UsedMDs, &SoutBuckets))
      SlotMap[KV.first] = KV.second;

    int FallbackSlot = 0;
    for (int MdId : UsedMDs) {
      if (!SlotMap.count(MdId))
        SlotMap[MdId] = FallbackSlot++;
    }

    // Replace every get.attribute.index call with its allocated i32 immediate.
    llvm::Type *I32 = llvm::Type::getInt32Ty(F.getContext());
    for (auto &AC : AttrCalls) {
      AC.CI->replaceAllUsesWith(llvm::ConstantInt::get(I32, SlotMap[AC.MdId]));
      AC.CI->eraseFromParent();
    }

    // Constant-fold `add [nuw] [nsw] i32 C1, C2` exposed by immediate substitution.
    bool Folded = true;
    while (Folded) {
      Folded = false;
      llvm::SmallVector<llvm::BinaryOperator *, 8> ToFold;
      for (llvm::BasicBlock &BB : F) {
        for (llvm::Instruction &I : BB) {
          auto *BO = llvm::dyn_cast<llvm::BinaryOperator>(&I);
          if (BO && BO->getOpcode() == llvm::Instruction::Add &&
              BO->getType()->isIntegerTy(32) &&
              llvm::isa<llvm::ConstantInt>(BO->getOperand(0)) &&
              llvm::isa<llvm::ConstantInt>(BO->getOperand(1))) {
            ToFold.push_back(BO);
          }
        }
      }
      for (llvm::BinaryOperator *BO : ToFold) {
        auto *C0 = llvm::cast<llvm::ConstantInt>(BO->getOperand(0));
        auto *C1 = llvm::cast<llvm::ConstantInt>(BO->getOperand(1));
        llvm::APInt Sum = C0->getValue() + C1->getValue();
        BO->replaceAllUsesWith(llvm::ConstantInt::get(F.getContext(), Sum));
        BO->eraseFromParent();
        Folded = true;
      }
    }

    return llvm::PreservedAnalyses::none();
  }
};

}  // namespace pyllvm_mali
