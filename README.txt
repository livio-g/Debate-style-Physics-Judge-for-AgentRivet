PHYSICS JUDGE (GENERAL DEBATE VERSION)
======================================

File: debate_judge_general.py   (used in AgentRivet as agentrivet/judge_physics.py)

An LLM agent that reads a Rivet routine (C++) next to its structured analysis
summary, finds physics mistakes, and scores the routine out of 5. It checks
physics only and never sees the compiler output.


HOW A CALL WORKS
----------------
    PhysicsJudgeAgent(provider, model).judge(analysis_id, analysis, code)

      1. build_physics_judge_prompt()  packs the ID, summary and line-numbered
                                       code into one user message
      2. Agent.run()                   sends it with PHYSICS_JUDGE_PROMPT as the
                                       system prompt; the reply is parsed into a
                                       PhysicsJudgeModel
      3. _fix_summary()                recomputes the score from the final issues
                                       and rewrites the summary's score line
      4. returns the PhysicsJudgeModel


THE CODE, PART BY PART
----------------------

PhysicsIssue  (pydantic model)
  One physics problem. Fields:
    severity       critical / major / minor
    location       line number(s) and function, e.g. "L27 (init)"
    evidence       quote of the problematic code
    summary_quote  quote of the summary line the code contradicts (or the
                   name of a standard observable). No quote -> not reported.
    description    what is wrong
    suggested_fix  how to fix it

PhysicsJudgeModel  (pydantic model, the judge's full answer)
  One field per debate phase, so the reasoning can be inspected:
    thought_process       all three phases written out
    prosecution_findings  Phase 1: every candidate issue
    defence_rebuttals     Phase 2: one rebuttal per finding, same order
    issues                Phase 3: only findings that survived (scored)
    summary               "Score: X/5 (issues: ...) - <description>"
  prosecution_findings and defence_rebuttals default to empty lists, so cached
  verdicts from other judges (which lack them) still load.

PHYSICS_JUDGE_PROMPT  (system prompt)
  Rules for all phases:
    REFERENCE  the summary is the reference; a standard observable the summary
               only names (e.g. thrust) is checked against its standard
               definition
    EVIDENCE   variable names and comments are not evidence; quote the lines
               that compute a value, not the line that fills it
    QUOTES     write " as ' inside quotes so the JSON output stays valid
  Section A    score = max(0, 5 - 1.0*critical - 0.5*major - 0.25*minor);
               severity = how hard the problem is to fix
  Phase 1      PROSECUTION: 4 checks (code quote + summary quote each), then
               one row for each of 19 red flags
  Phase 2      DEFENCE: rebut each finding using only (a) the summary's wording,
               (b) another code line that compensates, or (c) an explicit
               ambiguity in the summary
  Phase 3      VERDICT: SUSTAINED / PARTIAL (severity adjusted) / DISMISSED;
               lists defences that never succeed ("standard practice",
               "close enough", a variable name, ...)
  Output       field order and consistency checks the model must satisfy

build_physics_judge_prompt(analysis_id, analysis, code)
  Returns the user message:
    <analysis_id>...</analysis_id>
    <analysis_summary>...</analysis_summary>
    <routine_source>   1| line one
                       2| line two ...</routine_source>
  Line numbers let issues point at exact lines.

WEIGHTS, _score_line(issues), _fix_summary(verdict)
  The model's own score is not trusted. _score_line counts issues by severity
  and applies WEIGHTS = {critical: 1.0, major: 0.5, minor: 0.25}.
  _fix_summary strips the model's "Score: ...)" prefix with a regex and puts
  the recomputed line in front of the model's description.

PhysicsJudgeAgent(Agent)
  __init__  creates the LLM with make_llm() and passes the system prompt and
            output model to Agent.
  judge()   builds the prompt, runs it, fixes the score. Extra keyword
            arguments are accepted and ignored (**_ignored), so the CLI can
            call every judge the same way.


WHAT CAME FROM THE PHYSICS REVIEWER (physics_reviewer_agent.py)
---------------------------------------------------------------
  Taken from the reviewer                     Where it is in the judge
  -----------------------------------------   -------------------------------
  Agent subclass, make_llm(), system prompt   PhysicsJudgeAgent.__init__
  + pydantic output model                     (same form)

  Pydantic model with Field descriptions      PhysicsIssue, PhysicsJudgeModel
  guiding the LLM's output

  REVIEW SCOPE, copied word for word:         Phase 1, checks 1-4
   - particle-level object construction
   - event-selection cuts fiducial
     phase-space definition
   - observable definitions
   - histogram/binning consistency with
     the structured summary

  "Treat the structured analysis summary as   REFERENCE rule: "The summary is
  the authoritative physics specification"    the reference"

  REVIEW ONLY physics fidelity; syntax and    "Audit physics, not syntax"; no
  compile issues are out of scope             compiler output is passed in

  STRUCTURAL PHYSICS ISSUES (cuts at the      Red flags 9, 10, 12, 13
  wrong stage, wrong ordering, wrong objects
  for an observable)

  What the judge does differently from the reviewer:
  - returns scored issues with line numbers and quotes, not free-text
    advisories with a revision_focus
  - works in three phases (prosecution, defence, verdict) instead of one pass
  - may check a named observable against its standard definition; the
    reviewer is told not to go beyond the summary
  - gets tagged, line-numbered input from its own prompt builder; the
    reviewer's message is built in core.py as plain text
  - runs once on the final routine and its output is not sent back to the
    Coder; the reviewer runs inside the review loop


OTHER SOURCES
-------------
  From AgentRivet's earlier debate judge (judge_physics_DEBATE.py): the three
  phases, PhysicsIssue fields, defence types (a)/(b)/(c), the list of failing
  defences, the scoring formula, and build_physics_judge_prompt().
  From an earlier adversarial-negation judge: the 19 red flags and the
  REFERENCE, EVIDENCE and QUOTES rules.
  New in this version: Python-side score (_score_line, _fix_summary),
  **_ignored in judge(), and default values on the new output fields.


USAGE
-----
  from agentrivet.judge_physics import PhysicsJudgeAgent

  verdict = PhysicsJudgeAgent("google", "gemini-3.5-flash-lite").judge(
      analysis_id="2603.22478", analysis=analysis_model, code=routine_source)
  print(verdict.summary)
  for issue in verdict.issues:
      print(issue.severity, issue.location, issue.description)

  Requires agentrivet.core (Agent, make_llm) and pydantic.
 
