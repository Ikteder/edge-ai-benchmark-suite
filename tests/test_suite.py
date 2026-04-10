from __future__ import annotations

import pandas as pd

from edge_ai_benchmark.reporting import pareto_front


def test_pareto_front_marks_improving_tradeoffs() -> None:
    frame = pd.DataFrame(
        [
            {"model_name": "A", "latency_ms": 1.0, "composite_score": 0.70},
            {"model_name": "B", "latency_ms": 2.0, "composite_score": 0.68},
            {"model_name": "C", "latency_ms": 3.0, "composite_score": 0.82},
            {"model_name": "D", "latency_ms": 4.0, "composite_score": 0.78},
        ]
    )
    result = pareto_front(frame)
    assert result[result["is_pareto"]]["model_name"].tolist() == ["A", "C"]

