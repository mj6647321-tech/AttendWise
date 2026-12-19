"""Score cases with the project code found in the current directory.

Usage: python worker.py {V0|AI}   (JSON list of inputs on stdin, JSON results on stdout)
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))


def main():
    from core import service
    from core.traditional_method import calculate_rule_risk
    from core.validation import validate_input

    if sys.argv[1] == "V0":
        def assess(data):
            return calculate_rule_risk(validate_input(data))
    else:
        service.get_adapter()  # app.py also loads the model before serving requests
        assess = service.assess_appointment

    cases = json.load(sys.stdin)
    assess(cases[0])  # one untimed warm-up call
    results = []
    for case in cases:
        start = time.perf_counter()
        result = assess(case)
        elapsed = (time.perf_counter() - start) * 1000
        model_output = result.get("ai_candidate") or result
        results.append({
            "output": result["risk_level"],
            "source": result["source"],
            "rule_score": result.get("rule_score"),
            "ai_probability": model_output.get("probability"),
            "fallback_reason": result.get("fallback_reason"),
            "response_time_ms": round(elapsed, 4),
        })
    json.dump(results, sys.stdout)


if __name__ == "__main__":
    main()
