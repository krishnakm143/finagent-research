"""Markdown rendering of a research report (CLI output and README sample)."""
from __future__ import annotations

from .models import ResearchReport, format_value


def to_markdown(r: ResearchReport) -> str:
    ev = r.evidence
    upside = ev.get("dcf.upside")
    lines = [
        f"# {r.company} ({r.ticker}) - {r.rating.upper()}",
        "",
        f"*{r.sector} | as of {r.as_of} | run `{r.run_id}` | {r.llm_mode}*",
        "",
        "| Price | Target range | DCF value | Implied return | Groundedness | Revisions |",
        "|---|---|---|---|---|---|",
        f"| {format_value(r.current_price, 'usd')} | {format_value(r.target_low, 'usd')} - "
        f"{format_value(r.target_high, 'usd')} | {ev['dcf.value_per_share'].display() if 'dcf.value_per_share' in ev else '-'}"
        f" | {upside.display() if upside else '-'} | {r.groundedness.grounded_claims}/{r.groundedness.numeric_claims}"
        f" ({r.groundedness.rate:.0%}) | {r.revision_rounds} |",
        "",
        r.summary,
        "",
    ]
    if r.failed_analysts:
        lines += [f"> **Incomplete report:** the {', '.join(r.failed_analysts)} analysis failed and was skipped.", ""]
    lines += [
        "## Investment thesis",
    ]
    for t in r.thesis:
        lines.append(f"- {t.claim}  \n  <sub>sources: {', '.join(f'`{e}`' for e in t.evidence_ids)}</sub>")
    lines += ["", "## Risk factors"]
    for k in r.risks:
        src = f"  \n  <sub>sources: {', '.join(f'`{e}`' for e in k.evidence_ids)}</sub>" if k.evidence_ids else ""
        lines.append(f"- **{k.title}** ({k.severity}): {k.detail}{src}")
    if r.news_themes:
        lines += ["", "## News themes", *[f"- {t}" for t in r.news_themes]]
    lines += ["", "## Critic notes", *[f"- {n}" for n in r.critic_notes]]
    if r.unresolved_issues:
        lines += ["", "## Unresolved issues", *[f"- `{i.location}` {i.kind}: {i.message}" for i in r.unresolved_issues]]
    return "\n".join(lines) + "\n"
