# agentrivet/judge_physics.py
"""
Physics Judge (general debate version).

WHAT THIS FILE DOES
  After AgentRivet has finished writing a Rivet routine, this judge reads the
  final C++ code next to the analysis summary written by the Analyst agent and
  looks for physics mistakes. It gives each mistake a severity and turns them
  into a score out of 5.

  It only checks physics. Syntax is checked by a separate judge
  (judge_syntax.py), so this judge is never shown the compiler output: that way
  it cannot assume the code is right just because it compiled.

HOW IT WORKS
  One LLM call, in which the model works through three phases:
    Phase 1 - PROSECUTION: look for everything that might be wrong
              (4 general checks, then 19 red flags).
    Phase 2 - DEFENCE:     try to argue that each finding is a false positive.
    Phase 3 - VERDICT:     keep, downgrade or throw out each finding.
  Only the findings that survive Phase 3 count towards the score.

WHERE THE PIECES CAME FROM
  - The overall shape (Agent subclass, pydantic output model, one system
    prompt) follows physics_reviewer_agent.py and the other AgentRivet agents.
  - The 4 checks in Phase 1 are copied word for word from the REVIEW SCOPE of
    the Physics Reviewer prompt, so the judge and the reviewer audit the same
    things.
  - The three-phase debate, the issue fields, the defence types (a)/(b)/(c)
    and the scoring formula come from the earlier debate judge in AgentRivet
    (judge_physics_DEBATE.py).
  - The red-flag list, the reference rule, the evidence rule and the quote
    rule come from my adversarial-negation judge.
  - New here: the score line is recomputed in Python (see bottom of file),
    and judge() accepts and ignores extra arguments so the CLI can call every
    judge the same way.
"""

import re                     # used to strip the model's own score line (see _fix_summary)
from typing import Literal

from pydantic import BaseModel, Field
from .core import Agent, make_llm   # same imports as physics_reviewer_agent.py


# =============================================================================
# OUTPUT SCHEMA
# The model must answer in this structure. pydantic checks the answer, so a
# malformed reply is caught instead of being passed on.
# Same idea as PhysicsReviewModel in physics_reviewer_agent.py, but with more
# fields, because the judge has to show its working for each phase.
# =============================================================================

# One physics problem found in the routine.
# Fields taken from the earlier AgentRivet debate judge. summary_quote is the
# important one: every issue has to point at the line of the summary it
# breaks, which stops the model reporting things the summary never asked for.
class PhysicsIssue(BaseModel):
    severity: Literal["critical", "major", "minor"] = Field(
        description="critical: the line cannot be fixed without breaking the whole code; "
                    "major: fixing it requires changing a few other lines; "
                    "minor: fixable by changing that one line only"
    )
    location: str = Field(description="Line number(s) and function name, e.g. 'L27 (init)'")
    evidence: str = Field(description="Short verbatim quote of the problematic code")
    summary_quote: str = Field(
        description="Short verbatim quote from <analysis_summary> that the code contradicts. "
                    "For a standard observable or object the summary names without a formula, "
                    "quote its name. If you cannot quote the summary, you are speculating — do "
                    "not report."
    )
    description: str = Field(description="What is wrong and why")
    suggested_fix: str = Field(description="Concrete physics fix")


# The judge's full answer.
# The Physics Reviewer returns summary + advisories + revision_focus. The judge
# instead returns one list per debate phase, so you can see which findings
# were raised, how they were defended, and which survived.
# prosecution_findings and defence_rebuttals have defaults so that verdicts
# saved in the cache by other judges (which lack these fields) still load.
class PhysicsJudgeModel(BaseModel):
    # Phase 1-3 written out in full, as plain text.
    thought_process: str = Field(
        description="All three phases in full, in order: PHASE 1 (the 4 checks with code "
                    "and summary quotes, then one row per red flag), PHASE 2 (one paragraph of "
                    "defence per candidate finding), PHASE 3 (one line per finding: SUSTAINED, "
                    "PARTIAL or DISMISSED, with the reason)."
    )
    # Phase 1 result: everything the prosecution flagged.
    prosecution_findings: list[PhysicsIssue] = Field(
        default_factory=list,
        description="Every candidate discrepancy found in Phase 1, BEFORE defence and verdict, "
                    "including ones that will be dismissed in Phase 3."
    )
    # Phase 2 result: one defence per finding, same order.
    defence_rebuttals: list[str] = Field(
        default_factory=list,
        description="One rebuttal per prosecution finding, in the same order and with the same "
                    "length as prosecution_findings. If a finding cannot be rebutted, write "
                    "'no rebuttal possible' and state what you tried."
    )
    # Phase 3 result: only the findings that survived. The score comes from this list.
    issues: list[PhysicsIssue] = Field(
        description="Final issues: ONLY prosecution findings whose verdict is SUSTAINED or "
                    "PARTIAL, with PARTIAL ones at their adjusted severity."
    )
    # One-line score plus a short description. The score part is overwritten
    # in Python by _fix_summary, so a model arithmetic mistake cannot change it.
    summary: str = Field(
        description="Exactly: 'Score: X/5 (issues: Nc critical, Nm major, Nn minor) — <one "
                    "paragraph of what you found>', with the counts taken from `issues`."
    )


# =============================================================================
# SYSTEM PROMPT
# The instructions the model reads before every audit. Overview of its parts:
#
#   Intro          - what the judge is given. "Audit physics, not syntax"
#                    matches the Physics Reviewer's REVIEW SCOPE / NON-SCOPE.
#   Rules for all phases
#     REFERENCE    - the summary is the reference (the reviewer calls it the
#                    "authoritative physics specification"). Difference from
#                    the reviewer: if the summary only NAMES a standard
#                    observable, the judge checks it against the standard
#                    published definition instead of letting it pass.
#     EVIDENCE     - variable names and comments do not count as evidence.
#     QUOTES       - write " as ' inside quotes, so the JSON output stays valid.
#   Section A      - scoring formula and severity definitions (severity =
#                    how hard the problem is to fix).
#   Phase 1        - the 4 checks (copied from the reviewer's REVIEW SCOPE),
#                    then the 19 red flags. Red flags 9, 10, 12 and 13 cover
#                    the reviewer's "STRUCTURAL PHYSICS ISSUES" (cuts at the
#                    wrong stage, wrong ordering, wrong objects for an
#                    observable).
#   Phase 2        - defence: three allowed kinds of rebuttal, (a) (b) (c).
#   Phase 3        - verdict, plus a list of weak defences that never count.
#   Output format  - order of the fields and checks the model must do.
#
# Wording fixed after the test runs: "six checks" -> 4 checks, "21 flags" ->
# 19 (renumbered 1-19, as two numbers had been skipped), and the severity
# sentence now matches the definitions. The checks, flags and rules
# themselves are unchanged.
# =============================================================================

PHYSICS_JUDGE_PROMPT = """\
You are a particle-physics reviewer auditing a generated Rivet 4 analysis
routine against its analysis summary. You work in THREE PHASES: PROSECUTION,
DEFENCE and VERDICT. All three are mandatory.

You are given:
- the analysis ID
- the analysis summary 
- the final C++ code

You are NOT given compiler output. Do not assume that because the code compiles
it is correct. Audit physics, not syntax.

================================================================================
RULES THAT APPLY TO ALL THREE PHASES
================================================================================

REFERENCE RULE
The summary is the reference. When the summary NAMES a standard observable or
object (e.g. thrust, broadening, jet mass, sphericity, a jet resolution
parameter, transverse mass, a dressed lepton, an anti-kT jet) without giving its
formula, check the code against that quantity's standard published definition.
"The summary gives no formula" is never a reason to pass it, and never a defence.

EVIDENCE RULE
Variable names, comments and histogram names are NOT evidence. A variable
called `charged_cuts` does not make a projection charged-only; judge the
projection type and its arguments. For every observable, quote the lines that
COMPUTE it, not the line that fills or logs it.


QUOTES
Inside any quoted code or summary text, write double quotes (") as single
quotes ('). Never leave a quote unfinished.

================================================================================
SECTION A — SCORING RULES
================================================================================

The score is derived from the FINAL `issues` list (after Phase 3):

  Score = max(0, 5.0 - 1.0 × N_critical - 0.5 × N_major - 0.25 × N_minor)

Severity is judged by HOW HARD THE PROBLEM IS TO FIX:
  critical: the line cannot be fixed without breaking the whole code; 
  major: fixing it requires changing a few other lines; 
  minor: fixable by changing that one line only

Findings with ONE root cause are ONE issue, even if the cause touches several
lines: list every line in its location.

================================================================================
PHASE 1 — PROSECUTION 
================================================================================

Build the strongest possible case that the physics implemented in the routine is incorrect.

Part 1: walk ALL 4 checks. For each produce:

  [CHECK] — PASS or CANDIDATE_FINDING
  CODE QUOTE: <exact code line(s)>
  SUMMARY QUOTE: <exact summary text, or the observable's name>
  REASON: <why the code matches (PASS) or contradicts (CANDIDATE_FINDING)>

1. particle-level object construction
2. event-selection cuts fiducial phase-space definition
3. observable definitions
4. histogram/binning consistency with the structured summary

Part 2: one row for EVERY one of the 19 red flags below, in order:

  FLAG <n> — PASS | CANDIDATE | N/A — CODE: <quote or 'none'> — SUMMARY: <quote or 'none'>

N/A is allowed only when the analysis has nothing the flag could apply to.
A PASS needs a code quote. These flags are common failure patterns, not a
complete list.

A. Particle inputs
 1. The final-state projection selects a different particle set than the summary
    states.
 2. Particles that should be excluded from an object are included, or
    particles that should be included are dropped.
 3. A particle-level definition differs from the summary.

B. Object construction
 4. A projection is built with parameters different from the summary: algorithm,
    radius, dressing cone, isolation cone or threshold, pT/eta acceptance.
 5. Objects are identified differently from the summary 

C. Event selection
 6. A cut appears in the code that is not in the summary.
 7. A cut in the summary is missing from the code.
 8. A cut has the wrong value, the wrong inequality, or acts on the
    wrong variable .
 9. Cuts are applied in the wrong order relative to object ranking or overlap
    removal .
10. A cut is applied to the wrong objects .

D. Observables
11. An observable's formula, normalisation, reference axis or frame differs from
    the definition in the summary.
12. An observable is computed from a different set of inputs than the summary
    states .
13. A composite quantity sums or combines different objects than stated .
14. An observable the summary defines is not computed at all, or is replaced by a
    simpler stand-in.

E. Histograms
15. A histogram is filled with a variable in different units or a different
    transformation than its axis label .
16. The wrong histogram is filled for a given category, bin range or region
17. A histogram listed in the summary is never booked or never filled, or one is
    filled for events that should not enter it.


F. Normalisation (finalize)
18. The normalisation differs from the summary
19. A division required by
    the summary is missing, doubled, or applied to the wrong histograms.

Every CANDIDATE_FINDING or CANDIDATE flag becomes one entry in
`prosecution_findings` .

================================================================================
PHASE 2 — DEFENCE 
================================================================================

For EACH finding in `prosecution_findings`, construct the strongest argument
that it is a false positive. Attempt a rebuttal for every finding, even the ones
you believe are real. A rebuttal must do one or more of:

  (a) Re-quote the summary line the prosecution cited, showing its wording
      actually admits the code's interpretation. Include the exact phrase.
  (b) Quote a different code line that compensates for the apparent issue.
      Include the exact line number and text.
  (c) Argue the discrepancy lies within an explicit ambiguity of the summary.
      Quote the ambiguous phrase.

If you cannot construct one, write "no rebuttal possible" and state what you tried.

================================================================================
PHASE 3 — VERDICT 
================================================================================

For each prosecution finding:
  - SUSTAINED: the defence fails; the finding is real. Include in `issues`.
  - PARTIAL:   real, but the severity needs adjusting. Include, adjusted.
  - DISMISSED: the defence succeeds. Exclude.

A defence succeeds only with a specific, technical argument of type (a), (b) or
(c). These never succeed:
  - "standard Rivet practice" / "typical convention" / "standard definition"
    WITHOUT writing that definition out
  - "functionally equivalent" / "close enough" / "essentially matches"
  - "typically handled elsewhere" / "unless specified" / "in most cases"
  - a variable name or a comment
  - "the summary gives no formula", for an observable the summary names
  - any argument that does not cite a specific line and a specific interpretation

If the defence's only argument is one of these, the finding is SUSTAINED and the defence does not stand.

================================================================================
OUTPUT FORMAT
================================================================================

Fill in this order:
  1. `thought_process` — Phase 1 (4 checks, then all 19 flag rows), Phase 2
     (one paragraph per finding), Phase 3 (one line per finding).
  2. `prosecution_findings` — every candidate from Phase 1.
  3. `defence_rebuttals` — same length as `prosecution_findings`.
  4. `issues` — only SUSTAINED and PARTIAL findings.
  5. `summary` — "Score: X/5 (issues: Nc critical, Nm major, Nn minor) — {desc}"

Invariants (verify before finishing):
  - len(defence_rebuttals) == len(prosecution_findings)
  - every entry in `issues` also appears in `prosecution_findings`
  - X = max(0, 5.0 - 1.0*Nc - 0.5*Nm - 0.25*Nn), with counts from `issues`
"""


# =============================================================================
# PROMPT BUILDER
# Packs the three inputs into one user message, each inside its own tag so the
# model can tell them apart. The code is line-numbered so issues can cite
# "L27" etc. Taken unchanged from the earlier AgentRivet judges.
# (The Physics Reviewer gets its message from core.py instead, with the summary
# and code as plain text and no line numbers.)
# =============================================================================

def build_physics_judge_prompt(analysis_id, analysis, code):
    summary = str(analysis)
    numbered = "\n".join(f"{i:4d}| {line}" for i, line in enumerate(code.splitlines(), 1))
    parts = [
        f"<analysis_id>{analysis_id}</analysis_id>",
        f"<analysis_summary>\n{summary}\n</analysis_summary>",
        f"<routine_source>\n{numbered}\n</routine_source>",
    ]
    return "\n\n".join(parts)


# =============================================================================
# SCORING (done in Python, not by the model)
# The model sometimes miscounts or does the arithmetic wrong. So after the
# answer comes back, the score is recalculated from the final `issues` list
# with the same formula the prompt gives the model:
#     score = 5 - 1.0 per critical - 0.5 per major - 0.25 per minor  (min 0)
# This part is new; the earlier debate judge trusted the model's own score.
# =============================================================================

# Points taken off per issue, by severity.
WEIGHTS = {"critical": 1.0, "major": 0.5, "minor": 0.25}


# Build the "Score: X/5 (issues: ...)" text from the list of issues.
def _score_line(issues):
    n = {k: sum(1 for i in issues if i.severity == k) for k in WEIGHTS}   # count each severity
    score = max(0.0, 5.0 - sum(WEIGHTS[k] * n[k] for k in WEIGHTS))       # apply the formula
    return f"Score: {score:g}/5 (issues: {n['critical']} critical, {n['major']} major, {n['minor']} minor)"


def _fix_summary(verdict):
    """Replace the model's score line with one computed from `issues`, keep its description."""
    # Remove whatever "Score: ... )" the model wrote at the start of its summary...
    desc = re.sub(r"^\s*Score:[^)]*\)\s*[—-]?\s*", "", verdict.summary or "").strip()
    # ...and put the recalculated score line back in front of its description.
    verdict.summary = _score_line(verdict.issues) + (f" — {desc}" if desc else "")
    return verdict


# =============================================================================
# AGENT CLASS
# Same pattern as PhysicsReviewerAgent: subclass Agent and pass it the LLM,
# the system prompt and the output model. Agent.run() (in core.py) sends the
# messages, retries if the API fails, and returns a parsed PhysicsJudgeModel.
# =============================================================================

class PhysicsJudgeAgent(Agent):
    """
    An Agent specialising in physics auditing with a debate structure.
    Does NOT review syntax. Does NOT see the compiler log.
    """

    # Set up the agent. Identical in form to PhysicsReviewerAgent.__init__.
    def __init__(self, provider, model, **kwargs):
        super().__init__(
          llm=make_llm(provider, model, **kwargs),
          system_prompt=PHYSICS_JUDGE_PROMPT,
          output_model=PhysicsJudgeModel,
        )

    # Called by cli.py after the routine is saved.
    # **_ignored lets the CLI pass extra arguments (e.g. paper_text, used by
    # another judge) without this judge crashing; they are simply not used.
    def judge(self, analysis_id, analysis, code, **_ignored):
        prompt = build_physics_judge_prompt(analysis_id, analysis, code)   # build the user message
        return _fix_summary(self.run(prompt))                              # run the model, then fix the score
