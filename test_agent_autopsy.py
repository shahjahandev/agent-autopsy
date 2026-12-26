from agent_autopsy import DEMO_TRACE, analyze


def titles(report):
    return [f.title for f in report.findings]


def test_demo_trace_is_critical():
    report = analyze(DEMO_TRACE)
    assert report.grade == "critical"
    assert "Tool-call loop" in titles(report)
    assert "Retry storm" in titles(report)
    assert "No final answer" in titles(report)


def test_healthy_run_scores_high():
    events = [
        {"type": "llm", "name": "planner", "tokens": 500, "cost_usd": 0.01, "duration_ms": 600},
        {"type": "tool", "name": "search_docs", "args": {"q": "hours"}, "status": "ok", "duration_ms": 200},
        {"type": "llm", "name": "planner", "tokens": 700, "cost_usd": 0.01, "duration_ms": 500},
        {"type": "final", "name": "answer"},
    ]
    report = analyze(events)
    assert report.score >= 85
    assert report.grade == "healthy"


def test_cost_hotspot_flagged():
    events = [
        {"type": "llm", "name": "big-model", "tokens": 9000, "cost_usd": 0.90, "duration_ms": 100},
        {"type": "tool", "name": "ping", "args": {}, "status": "ok", "duration_ms": 100},
        {"type": "llm", "name": "small-model", "tokens": 300, "cost_usd": 0.05, "duration_ms": 100},
        {"type": "final", "name": "answer"},
    ]
    assert "Cost hotspot" in titles(analyze(events))


def test_empty_trace_does_not_crash():
    report = analyze([])
    assert report.events == 0
    assert report.score == 100
