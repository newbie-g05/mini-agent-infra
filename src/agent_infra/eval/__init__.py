"""评测子包：用例集 + 指标 + 运行器。

    python -m agent_infra.eval.runner

注意：这里**不要** import `.runner` —— 那会让 `python -m agent_infra.eval.runner`
出现 "found in sys.modules" 警告，并且可能执行两遍。
"""

from .metrics import Case, CaseResult, Report, judge, load_cases, percentile

__all__ = ["Case", "CaseResult", "Report", "judge", "load_cases", "percentile"]
