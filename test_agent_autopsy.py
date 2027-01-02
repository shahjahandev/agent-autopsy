from agent_autopsy import DEMO_TRACE, analyze, load_trace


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


def test_token_blowup_flagged():
    events = [
        {"type": "llm", "name": "planner", "tokens": 500},
        {"type": "llm", "name": "planner", "tokens": 900},
        {"type": "llm", "name": "planner", "tokens": 1600},
        {"type": "llm", "name": "planner", "tokens": 2800},
        {"type": "final", "name": "answer"},
    ]
    assert "Token blowup" in titles(analyze(events))


def test_load_trace_names_the_bad_line(tmp_path):
    trace = tmp_path / "trace.jsonl"
    trace.write_text('{"type": "llm"}\nnot json\n', encoding="utf-8")
    try:
        load_trace(str(trace))
        assert False, "expected ValueError"
    except ValueError as err:
        assert ":2:" in str(err)


def test_tool_thrashing_flagged():
    events = [
        {"type": "tool", "name": "search_docs", "args": {"q": q}, "status": "ok"}
        for q in ["refund", "refunds", "refund policy", "money back", "chargeback"]
    ] + [{"type": "final", "name": "answer"}]
    assert "Tool thrashing" in titles(analyze(events))


def test_identical_calls_are_a_loop_not_thrashing():
    events = [
        {"type": "tool", "name": "search_docs", "args": {"q": "refund"}, "status": "ok"}
        for _ in range(5)
    ] + [{"type": "final", "name": "answer"}]
    found = titles(analyze(events))
    assert "Tool-call loop" in found
    assert "Tool thrashing" not in found


def test_empty_final_answer_flagged():
    events = [
        {"type": "llm", "name": "planner", "tokens": 500},
        {"type": "final", "name": "answer", "text": "   "},
    ]
    assert "Empty final answer" in titles(analyze(events))


def test_real_final_answer_not_flagged():
    events = [
        {"type": "llm", "name": "planner", "tokens": 500},
        {"type": "final", "name": "answer", "text": "Your refund is on its way."},
    ]
    assert "Empty final answer" not in titles(analyze(events))


def test_final_without_recorded_text_not_flagged():
    # Older traces may not store the answer text at all. Missing
    # data is not the same thing as an empty reply.
    events = [
        {"type": "llm", "name": "planner", "tokens": 500},
        {"type": "final", "name": "answer"},
    ]
    assert "Empty final answer" not in titles(analyze(events))


def test_work_after_final_answer_flagged():
    events = [
        {"type": "llm", "name": "planner", "tokens": 500},
        {"type": "final", "name": "answer", "text": "Done."},
        {"type": "tool", "name": "search_docs", "args": {"q": "extra"}},
    ]
    assert "Work after final answer" in titles(analyze(events))


def test_final_answer_last_is_not_flagged():
    events = [
        {"type": "tool", "name": "search_docs", "args": {"q": "refund"}},
        {"type": "final", "name": "answer", "text": "Done."},
    ]
    assert "Work after final answer" not in titles(analyze(events))


def test_error_streak_across_tools_flagged():
    events = [
        {"type": "tool", "name": "search_docs", "args": {}, "status": "error"},
        {"type": "llm", "name": "planner", "tokens": 900},
        {"type": "tool", "name": "get_ticket", "args": {}, "status": "error"},
        {"type": "llm", "name": "planner", "tokens": 1100},
        {"type": "tool", "name": "send_email", "args": {}, "status": "error"},
        {"type": "final", "name": "answer", "text": "Sorry, that failed."},
    ]
    assert "Error streak" in titles(analyze(events))


def test_success_breaks_error_streak():
    events = [
        {"type": "tool", "name": "search_docs", "args": {}, "status": "error"},
        {"type": "tool", "name": "search_docs", "args": {}, "status": "error"},
        {"type": "tool", "name": "get_ticket", "args": {}, "status": "ok"},
        {"type": "tool", "name": "send_email", "args": {}, "status": "error"},
        {"type": "tool", "name": "send_email", "args": {}, "status": "error"},
        {"type": "final", "name": "answer", "text": "Done."},
    ]
    assert "Error streak" not in titles(analyze(events))
