import unittest
from mali_r54p3_cmpbe.llvm_passes.mali_ic import run_mali_ic


class TestV74MaliIC(unittest.TestCase):
    def test_fold_icmp_zext_const(self):
        ir = """define void @__start() {
  %1 = call i16 @src16()
  %2 = zext i16 %1 to i32
  %3 = icmp eq i32 %2, 0
  call void @use1(i1 %3)
  ret void
}"""
        out, _ = run_mali_ic(ir)
        self.assertIn("icmp eq i16 %1, 0", out)
        self.assertNotIn("zext i16", out)

    def test_fold_icmp_shl_signbit_and_select_invert(self):
        ir = """define void @__start() {
  %1 = call i32 @src32()
  %2 = call i32 @src32b()
  %3 = shl i32 %1, 12
  %4 = icmp ugt i32 %3, 2147483647
  %5 = select i1 %4, i32 0, i32 %2
  call void @use32(i32 %5)
  ret void
}"""
        out, _ = run_mali_ic(ir)
        self.assertIn("and i32 %1, 524288", out)
        self.assertIn("icmp eq i32", out)


if __name__ == "__main__":
    unittest.main()
