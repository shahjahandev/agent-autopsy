"""agent-autopsy: find out why your LLM agent run went sideways.

Feed it a JSONL trace (one event per line) and it flags the usual
suspects: tool-call loops, retry storms, error cascades, cost and
latency hotspots, and runs that never produced a final answer.

No dependencies. No LLM in the loop. Just rules you can read.

Trace format (every field except type is optional):
    {"type": "llm",  "name": "gpt-4o", "tokens": 1200, "cost_usd": 0.02, "duration_ms": 900}
    {"type": "tool", "name": "search_docs", "args": {"q": "refund"}, "status": "ok", "duration_ms": 300}
    {"type": "tool", "name": "search_docs", "args": {"q": "refund"}, "status": "error", "error": "timeout"}
    {"type": "final", "name": "answer"}
"""

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field


@dataclass
class Finding:
    severity: str  # high, medium, low
    title: str
    detail: str


@dataclass
class Report:
    events: int = 0
    tool_calls: int = 0
    errors: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_duration_ms: float = 0.0
    findings: list = field(default_factory=list)

    @property
    def score(self):
        points = {"high": 25, "medium": 12, "low": 5}
        return max(0, 100 - sum(points[f.severity] for f in self.findings))

    @property
    def grade(self):
        s = self.score
        return "healthy" if s >= 85 else "shaky" if s >= 60 else "critical"


def _args_key(event):
    return json.dumps(event.get("args", {}), sort_keys=True, default=str)


def analyze(events):
    report = Report(events=len(events))
    tools = [e for e in events if e.get("type") == "tool"]
    report.tool_calls = len(tools)
    report.errors = sum(1 for e in events if e.get("status") == "error" or e.get("type") == "error")
    report.total_tokens = sum(int(e.get("tokens", 0) or 0) for e in events)
    report.total_cost_usd = sum(float(e.get("cost_usd", 0) or 0) for e in events)
    report.total_duration_ms = sum(float(e.get("duration_ms", 0) or 0) for e in events)

    # 1. Loop: same tool, same arguments, again and again.
    repeats = Counter((e.get("name", "?"), _args_key(e)) for e in tools)
    for (name, _), count in repeats.most_common():
        if count >= 3:
            report.findings.append(Finding(
                "high", "Tool-call loop",
                f"{name} was called {count} times with identical arguments. "
                "The agent is stuck, not thinking. Add a repeat guard or a step budget."))

    # 2. Retry storm: a tool that keeps failing and getting retried.
    failed = Counter(e.get("name", "?") for e in tools if e.get("status") == "error")
    for name, count in failed.most_common():
        if count >= 3:
            report.findings.append(Finding(
                "high", "Retry storm",
                f"{name} failed {count} times and kept being retried. "
                "Back off, cap retries, and surface the error to the model once, clearly."))

    # 3. Error cascade: errors are a large share of the run.
    if report.events and report.errors / report.events >= 0.3 and report.errors >= 2:
        report.findings.append(Finding(
            "medium", "Error cascade",
            f"{report.errors} of {report.events} events were errors. "
            "Something upstream is broken, not just unlucky."))

    # 4. Cost hotspot: one step ate most of the bill.
    if report.total_cost_usd > 0:
        worst = max(events, key=lambda e: float(e.get("cost_usd", 0) or 0))
        share = float(worst.get("cost_usd", 0) or 0) / report.total_cost_usd
        if share >= 0.5 and report.events > 2:
            report.findings.append(Finding(
                "medium", "Cost hotspot",
                f"{worst.get('name', worst.get('type', '?'))} was {share:.0%} of the "
                f"${report.total_cost_usd:.4f} run cost. Trim its context or use a smaller model there."))

    # 5. Latency hotspot: one step ate most of the wait.
    if report.total_duration_ms > 0:
        worst = max(events, key=lambda e: float(e.get("duration_ms", 0) or 0))
        share = float(worst.get("duration_ms", 0) or 0) / report.total_duration_ms
        if share >= 0.5 and report.events > 2:
            report.findings.append(Finding(
                "low", "Latency hotspot",
                f"{worst.get('name', worst.get('type', '?'))} took {share:.0%} of the "
                f"{report.total_duration_ms / 1000:.1f}s run. Cache it, parallelize it, or time it out sooner."))

    # 6. Token blowup: context keeps growing every LLM step.
    llm_tokens = [int(e.get("tokens", 0) or 0) for e in events if e.get("type") == "llm" and e.get("tokens")]
    if len(llm_tokens) >= 4 and all(b > a for a, b in zip(llm_tokens, llm_tokens[1:])):
        if llm_tokens[-1] >= 3 * llm_tokens[0]:
            report.findings.append(Finding(
                "medium", "Token blowup",
                f"LLM context grew every step, {llm_tokens[0]} to {llm_tokens[-1]} tokens. "
                "Summarize or prune tool results before they eat the budget."))

    # 7. Tool thrashing: one tool called over and over with different
    # arguments. Not a loop exactly, more like guessing. The agent is
    # searching without a plan, and every guess costs time and tokens.
    by_tool = {}
    for e in tools:
        by_tool.setdefault(e.get("name", "?"), []).append(_args_key(e))
    for name, arg_keys in by_tool.items():
        if len(arg_keys) >= 5 and len(set(arg_keys)) >= 4:
            report.findings.append(Finding(
                "medium", "Tool thrashing",
                f"{name} was called {len(arg_keys)} times with "
                f"{len(set(arg_keys))} different argument sets. It looks "
                "like guessing, not searching. Give the agent a plan, a "
                "better first query, or a cap on calls per tool."))

    # 8. Error streak: several failures in a row with no success in
    # between. One error is noise, a streak means the agent kept
    # pushing on a broken path instead of changing approach.
    streak = longest = 0
    for e in events:
        if e.get("status") == "error" or e.get("type") == "error":
            streak += 1
            longest = max(longest, streak)
        elif e.get("type") == "tool":
            # A successful tool call breaks the streak. LLM steps in
            # between do not, thinking about a failure is not the
            # same as recovering from it.
            streak = 0
    if longest >= 3:
        report.findings.append(Finding(
            "medium", "Error streak",
            f"{longest} errors in a row with no successful step in "
            "between. The agent needed a different approach, or a "
            "stop, not another try."))

    # 9. No final answer: the run just stopped.
    finals = [e for e in events if e.get("type") == "final"]
    if events and not finals:
        report.findings.append(Finding(
            "medium", "No final answer",
            "The trace ends without a final event. The user probably got silence, "
            "a timeout, or a half-finished reply."))

    # 10. Empty final answer: a final event exists, but the text the
    # user was meant to read is blank. Only judged when the trace
    # actually records the answer text, so older traces without a
    # text field do not get flagged for missing data.
    answer_fields = ("text", "output", "answer", "content")
    recorded = [str(e[field]) for e in finals for field in answer_fields
                if field in e and e[field] is not None]
    if recorded and not any(value.strip() for value in recorded):
        report.findings.append(Finding(
            "medium", "Empty final answer",
            "The run finished, but the final answer text is empty. "
            "Check for a swallowed generation error or a reply that "
            "was built and then dropped before sending."))

    # 11. Work after the final answer: events recorded after the
    # final event mean the agent kept running (and spending) after
    # it had already replied, or the trace was stitched together
    # from two runs. Either way it is worth a look.
    final_positions = [i for i, e in enumerate(events) if e.get("type") == "final"]
    if final_positions and final_positions[0] < len(events) - 1:
        trailing = len(events) - 1 - final_positions[0]
        report.findings.append(Finding(
            "low", "Work after final answer",
            f"{trailing} event(s) came after the final answer. The run "
            "kept going after replying, or two traces got mixed together."))

    order = {"high": 0, "medium": 1, "low": 2}
    report.findings.sort(key=lambda f: order[f.severity])
    return report


def format_report(report):
    lines = [
        f"agent-autopsy  score {report.score}/100  ({report.grade})",
        f"events {report.events}  tool calls {report.tool_calls}  errors {report.errors}  "
        f"tokens {report.total_tokens}  cost ${report.total_cost_usd:.4f}  "
        f"time {report.total_duration_ms / 1000:.1f}s",
        "",
    ]
    if not report.findings:
        lines.append("No problems found. This run looks healthy.")
    for f in report.findings:
        lines.append(f"[{f.severity.upper()}] {f.title}")
        lines.append(f"  {f.detail}")
    return "\n".join(lines)


DEMO_TRACE = [
    {"type": "llm", "name": "planner", "tokens": 800, "cost_usd": 0.01, "duration_ms": 700},
    {"type": "tool", "name": "search_docs", "args": {"q": "refund policy"}, "status": "error", "error": "timeout", "duration_ms": 5000},
    {"type": "llm", "name": "planner", "tokens": 1400, "cost_usd": 0.02, "duration_ms": 800},
    {"type": "tool", "name": "search_docs", "args": {"q": "refund policy"}, "status": "error", "error": "timeout", "duration_ms": 5000},
    {"type": "llm", "name": "planner", "tokens": 2200, "cost_usd": 0.03, "duration_ms": 900},
    {"type": "tool", "name": "search_docs", "args": {"q": "refund policy"}, "status": "error", "error": "timeout", "duration_ms": 5000},
    {"type": "llm", "name": "planner", "tokens": 3400, "cost_usd": 0.05, "duration_ms": 1100},
    {"type": "tool", "name": "search_docs", "args": {"q": "refund policy"}, "status": "error", "error": "timeout", "duration_ms": 5000},
]


def load_trace(path):
    events = []
    with open(path, encoding="utf-8") as fh:
        for number, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as err:
                raise ValueError(
                    f"{path}:{number}: not valid JSON ({err.msg})") from err
    return events


def main(argv=None):
    parser = argparse.ArgumentParser(description="Diagnose a failed LLM agent trace.")
    parser.add_argument("trace", nargs="?", help="JSONL trace file (omit for the built-in demo)")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)

    events = load_trace(args.trace) if args.trace else DEMO_TRACE
    report = analyze(events)
    if args.json:
        print(json.dumps({
            "score": report.score, "grade": report.grade, "events": report.events,
            "tool_calls": report.tool_calls, "errors": report.errors,
            "total_tokens": report.total_tokens,
            "total_cost_usd": round(report.total_cost_usd, 6),
            "findings": [vars(f) for f in report.findings],
        }, indent=2))
    else:
        print(format_report(report))
    return 0 if report.grade != "critical" else 1


if __name__ == "__main__":
    sys.exit(main())
