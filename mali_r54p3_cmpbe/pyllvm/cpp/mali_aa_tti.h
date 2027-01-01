#pragma once

#include "newpm_internal.h"

#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/TargetTransformInfoImpl.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"

namespace pyllvm::newpm {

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
        // Distinct SSBO descriptor base pointers loaded via @llvm.bifrost.ld.uniform.p1i8(buf, off, flags)
        // correspond to separate MaliMemDeps alias scopes and do not alias each other.
        if (ASA == 1) {
          const llvm::Value *ObjA = llvm::getUnderlyingObject(LocA.Ptr);
          const llvm::Value *ObjB = llvm::getUnderlyingObject(LocB.Ptr);
          auto *CA = llvm::dyn_cast_or_null<llvm::CallBase>(ObjA);
          auto *CB = llvm::dyn_cast_or_null<llvm::CallBase>(ObjB);
          if (CA && CB && CA->getCalledFunction() && CB->getCalledFunction() &&
              CA->getCalledFunction()->getName() == "llvm.bifrost.ld.uniform.p1i8" &&
              CB->getCalledFunction()->getName() == "llvm.bifrost.ld.uniform.p1i8" &&
              CA->arg_size() >= 2 && CB->arg_size() >= 2) {
            auto *BufA = llvm::dyn_cast<llvm::ConstantInt>(CA->getArgOperand(0));
            auto *OffA = llvm::dyn_cast<llvm::ConstantInt>(CA->getArgOperand(1));
            auto *BufB = llvm::dyn_cast<llvm::ConstantInt>(CB->getArgOperand(0));
            auto *OffB = llvm::dyn_cast<llvm::ConstantInt>(CB->getArgOperand(1));
            if (BufA && OffA && BufB && OffB &&
                (BufA->getZExtValue() != BufB->getZExtValue() ||
                 OffA->getZExtValue() != OffB->getZExtValue())) {
              return llvm::AliasResult::NoAlias;
            }
          }
        }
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
        if (Name.startswith("llvm.fabs.")) {
          /* Valhall folds fabs into a free operand modifier (abs bit). */
          return llvm::TargetTransformInfo::TCC_Free;
        }
        if (Name.startswith("llvm.fma.") ||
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

  /* ValhallTargetLowering vtable 0x02f70948 (+0x420/+0x430/+0x438/+0x470/+0x490)
   * & ValhallTTIImpl::getUnrollingPreferences (0x01f66ea0). */
  /* MaliTTIImpl LoadStoreVectorizer hooks (Valhall 128-bit LS bus, supports
   * 32/64/96/128-bit chains including <3 x float> on addrspace 0/1/3/4/5). */
  unsigned getLoadStoreVecRegBitWidth(unsigned /*AddrSpace*/) const {
    return 128;
  }
  bool isLegalToVectorizeLoadChain(unsigned ChainSizeInBytes,
                                   llvm::Align Alignment,
                                   unsigned /*AddrSpace*/) const {
    return ChainSizeInBytes <= 16 && Alignment >= llvm::Align(4);
  }
  bool isLegalToVectorizeStoreChain(unsigned ChainSizeInBytes,
                                    llvm::Align Alignment,
                                    unsigned /*AddrSpace*/) const {
    return ChainSizeInBytes <= 16 && Alignment >= llvm::Align(4);
  }
  bool isLegalToVectorizeLoad(llvm::LoadInst *LI) const {
    return LI && LI->isSimple();
  }
  bool isLegalToVectorizeStore(llvm::StoreInst *SI) const {
    return SI && SI->isSimple();
  }

  bool isLegalAddImmediate(int64_t) const { return true; }
  bool isLegalICmpImmediate(int64_t) const { return true; }
  bool isProfitableToHoist(llvm::Instruction *) const { return true; }
  bool isTruncateFree(llvm::Type *, llvm::Type *) const { return false; }

  /* ValhallTTIImpl::isTypeLegal (0x01f67e60): Valhall native register types. */
  bool isTypeLegal(llvm::Type *Ty) const {
    if (!Ty)
      return false;
    if (Ty->isPointerTy())
      return true;
    if (Ty->isIntegerTy()) {
      unsigned BW = Ty->getIntegerBitWidth();
      return BW == 16 || BW == 32 || BW == 64;
    }
    if (Ty->isHalfTy() || Ty->isFloatTy() || Ty->isDoubleTy())
      return true;
    if (auto *VTy = llvm::dyn_cast<llvm::FixedVectorType>(Ty)) {
      unsigned NumElts = VTy->getNumElements();
      llvm::Type *Elt = VTy->getElementType();
      if (NumElts == 2 && (Elt->isIntegerTy(16) || Elt->isHalfTy()))
        return true;
      if (NumElts == 4 && Elt->isIntegerTy(8))
        return true;
    }
    return false;
  }

  bool isLegalAddressingMode(llvm::Type *, llvm::GlobalValue *BaseGV,
                             int64_t BaseOffset, bool /*HasBaseReg*/,
                             int64_t Scale, unsigned /*AddrSpace*/ = 0,
                             llvm::Instruction * /*I*/ = nullptr) const {
    if (BaseGV != nullptr || Scale != 0)
      return false;
    uint64_t UOff = static_cast<uint64_t>(BaseOffset) + 0x7fffULL;
    return UOff <= 0xfffdULL;
  }

  /* TargetLoweringBase::getScalingFactorCost (0x01ec0820): must dispatch to
   * MaliTTIImpl::isLegalAddressingMode rather than TargetTransformInfoImplBase's
   * non-virtual default. */
  llvm::InstructionCost getScalingFactorCost(
      llvm::Type *Ty, llvm::GlobalValue *BaseGV, int64_t BaseOffset,
      bool HasBaseReg, int64_t Scale, unsigned AddrSpace = 0) const {
    if (isLegalAddressingMode(Ty, BaseGV, BaseOffset, HasBaseReg, Scale,
                              AddrSpace))
      return 0;
    return -1;
  }

  /* ValhallTTIImpl::getRegisterBitWidth (0x01f68260). */
  llvm::TypeSize getRegisterBitWidth(
      llvm::TargetTransformInfo::RegisterKind K) const {
    return llvm::TypeSize::getFixed(
        K == llvm::TargetTransformInfo::RGK_Scalar ? 32u : 128u);
  }

  void getUnrollingPreferences(llvm::Loop *L, llvm::ScalarEvolution &SE,
                               llvm::TargetTransformInfo::UnrollingPreferences &UP,
                               llvm::OptimizationRemarkEmitter *ORE) const {
    bool HasLoweredCall = false;
    for (llvm::BasicBlock *BB : L->blocks()) {
      for (llvm::Instruction &I : *BB) {
        if (auto *CB = llvm::dyn_cast<llvm::CallBase>(&I)) {
          llvm::Function *Callee = CB->getCalledFunction();
          if (!Callee || !Callee->isIntrinsic()) {
            HasLoweredCall = true;
            break;
          }
        }
      }
      if (HasLoweredCall)
        break;
    }

    // On Valhall r54p3, Subtarget->partialUnrollThreshold() (*(+0xa0)+8) is 0
    // unless overridden by -mali-partial-unroll-threshold, so Runtime stays false.
    (void)HasLoweredCall;

    UP.Threshold = 300;
    UP.Partial = true;
    UP.AllowRemainder = true;
    UP.UpperBound = true;

    for (llvm::BasicBlock *BB : L->blocks()) {
      bool InSubLoop = false;
      for (llvm::Loop *SubL : L->getSubLoops()) {
        if (SubL->contains(BB)) {
          InSubLoop = true;
          break;
        }
      }
      if (InSubLoop)
        continue;
      for (llvm::Instruction &I : *BB) {
        if (auto *GEP = llvm::dyn_cast<llvm::GetElementPtrInst>(&I)) {
          const llvm::Value *Obj = llvm::getUnderlyingObject(GEP->getPointerOperand(), 6);
          if (const auto *AI = llvm::dyn_cast_or_null<llvm::AllocaInst>(Obj)) {
            if (AI->isStaticAlloca()) {
              UP.Threshold = 1000;
              return;
            }
          }
        }
      }
    }
  }
};

}  // namespace pyllvm::newpm
