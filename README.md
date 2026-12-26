# agent-autopsy

![agent-autopsy](visual.png)

**Your agent failed at 2am. This tells you why.**

When an LLM agent run goes sideways, the trace is usually a wall of
JSON and the real cause is one of a handful of patterns. `agent-autopsy`
reads a JSONL trace and names them in plain English, with a health
score out of 100.

![demo](demo.png)

## Run it

```bash
python3 agent_autopsy.py                      # built-in demo trace
python3 agent_autopsy.py sample_trace.jsonl   # your own trace
python3 agent_autopsy.py sample_trace.jsonl --json
```

No dependencies. Python 3.10+.

## What it catches

| Pattern | What it means |
|---|---|
| Tool-call loop | Same tool, same arguments, 3+ times. Stuck, not thinking. |
| Retry storm | A failing tool retried 3+ times with no backoff. |
| Error cascade | 30%+ of events are errors. Something upstream is broken. |
| Cost hotspot | One step was half the bill. |
| Latency hotspot | One step was half the wait. |
| Token blowup | Context grew every step until it ate the budget. |
| No final answer | The run ended and the user got silence. |

Exit code is 1 when the grade is critical, so it drops straight into CI
as a gate on agent eval runs.

## Trace format

One JSON object per line. Every field except `type` is optional:

```json
{"type": "llm", "name": "planner", "tokens": 800, "cost_usd": 0.01, "duration_ms": 700}
{"type": "tool", "name": "search_docs", "args": {"q": "refund"}, "status": "error", "error": "timeout", "duration_ms": 5000}
{"type": "final", "name": "answer"}
```

## Use it as a library

```python
from agent_autopsy import analyze, format_report

report = analyze(events)   # list of dicts
print(report.score, report.grade)
print(format_report(report))
```

## Tests

```bash
python3 -m pytest test_agent_autopsy.py -v
```

## Why I built this

I have owned production LLM agent behavior and reliability work -
tool calling, failure modes, on-call for customer-facing systems.
The 2am version of that job is always the same: stare at a trace,
find the loop. This automates the staring.

## Tools used

Built with Python, GitHub Copilot, Replit Agent, and my usual AI stack
for prototyping and testing. The checks themselves are plain rules -
no LLM in the loop, so the verdict is fast, free, and repeatable.

## Roadmap

- [ ] Adapters for common tracing formats (LangSmith, OpenTelemetry)
- [ ] Compare two runs and flag what got worse
- [ ] HTML report you can share with your team

---

Shah Jahan - Data Analyst | AI Support and Production Reliability | Python, SQL, LLM Agents

If this saves you one 2am trace-reading session, a star helps other
builders find it.
