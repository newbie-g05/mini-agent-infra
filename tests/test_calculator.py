"""calculate 的安全边界：能算的算对，不能算的一律拒绝。"""

from __future__ import annotations

import unittest

from agent_infra.tools.calculator import safe_eval


class TestSafeEval(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(safe_eval("1+1"), 2)
        self.assertEqual(safe_eval("(23*7+5)/2"), 83.0)
        self.assertEqual(safe_eval("-3 + 4 * 2"), 5)
        self.assertEqual(safe_eval("2**10"), 1024)
        self.assertEqual(safe_eval("7 // 2"), 3)
        self.assertEqual(safe_eval("7 % 2"), 1)

    def test_math_functions(self):
        # 和 M1 main.py 里那个示例保持一致：sqrt(144)+cos(pi)
        self.assertAlmostEqual(safe_eval("sqrt(144)+cos(pi)"), 11.0)
        self.assertAlmostEqual(safe_eval("abs(-3) + max(1, 5)"), 8)
        self.assertAlmostEqual(safe_eval("log(e)"), 1.0)
        self.assertEqual(safe_eval("round(3.7)"), 4)

    def test_division_by_zero(self):
        with self.assertRaises(ZeroDivisionError):
            safe_eval("1/0")

    def test_rejects_code_execution(self):
        """最关键的测试：模型给的字符串绝不能变成可执行代码。"""
        for expr in [
            '__import__("os").system("calc")',
            "open('x','w')",
            "().__class__.__bases__",
            "[i for i in range(3)]",
            "lambda: 1",
            "eval('1+1')",
            "exec('x=1')",
            "getattr(1, 'real')",
        ]:
            with self.subTest(expr=expr):
                with self.assertRaises((ValueError, SyntaxError)):
                    safe_eval(expr)

    def test_rejects_non_numeric(self):
        for expr in ['"abc"', "True", "None", "x + 1"]:
            with self.subTest(expr=expr):
                with self.assertRaises(ValueError):
                    safe_eval(expr)

    def test_rejects_huge_power(self):
        with self.assertRaises(ValueError):
            safe_eval("9**9**9")


if __name__ == "__main__":
    unittest.main()
