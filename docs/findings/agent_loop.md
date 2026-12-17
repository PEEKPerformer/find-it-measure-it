# A Claude agent drives the replay through the MCP tools

December 17, 2026. Script: `scripts/agent_loop.py` (`run`, then `score`). Raw session streams stay in
`outputs/agent_loop/` (not tracked).

## What was run

One headless Claude Code session (`claude -p`, model claude-fable-5-2) per benchmark request: the 13
requests of the replay test, each on its field, tile offset (0, 0). The session has no built-in tools.
Its only tools are the six MCP tools of `fimi.loop_tools` (list_fields, describe_field, parse_request,
plan, measure, state), so it cannot read files, run code, or see AFM data for a tile it has not
measured. The prompt gives the request and the goal (three places that satisfy it, in as little AFM
time as possible) and lets the agent choose its scans and decide when to stop, with a 40-minute cap.

The protocol was written into the script before any session ran: one session per request, no reruns
for a bad score, every scan charged, and the same evaluator as the replay test
(`fimi.loop_eval.Evaluator`) deciding afterward which measured tiles satisfy the request. One pilot
session (brass, sponsor request) was run first to check the plumbing, with the same prompt as the
rest; it is included, not rerun.

## Result

Minutes are AFM minutes charged by the twin when the third satisfying scan completes.

| field, request | agent: scans, of which satisfy | agent min to 3 | agent min in all | one-shot ranking | SE texture | whole area |
|---|---|---|---|---|---|---|
| brass/main, roughest | 4, 3 | 5.2 | 5.2 | 5.2 | 6.9 | 14.4 |
| brass/main, highest_relief | 5, 4 | 5.2 | 6.9 | 5.2 | 5.2 | 14.4 |
| brass/main, smoothest | 23, 5 | 8.7 | 39.9 | 6.9 | 5.2 | 14.4 |
| brass/main, sponsor | 5, 4 | 5.2 | 8.7 | 5.2 | 6.9 | 14.4 |
| polymer/fine, roughest | 12, 3 | 11.8 | 23.7 | 13.8 | 35.5 | 32.9 |
| polymer/fine, highest_relief | 8, 4 | 13.8 | 15.8 | 15.8 | 15.8 | 32.9 |
| polymer/fine, smoothest | 17, 5 | 19.7 | 33.5 | 13.8 | 21.7 | 32.9 |
| polymer/broad, roughest | 6, 3 | 13.5 | 13.5 | 9.0 | 49.3 | 32.8 |
| polymer/broad, highest_relief | 3, 3 | 6.7 | 6.7 | 6.7 | 13.5 | 32.8 |
| polymer/broad, smoothest | 8, 4 | 13.5 | 17.9 | 9.0 | 42.6 | 32.8 |
| wire/60um, roughest | 5, 1 | stopped at 1 of 3 (9.6 min) | 9.6 | 21.1 | 28.8 | 15.2 |
| wire/60um, highest_relief | 4, 1 | stopped at 1 of 3 (7.7 min) | 7.7 | 13.4 | 7.7 | 15.2 |
| wire/60um, smoothest | 15, 4 | 21.1 | 28.8 | 34.5 | 17.2 | 15.2 |

- **Three BSD fields (10 sessions):** the agent reached three targets in all 10, in 5.2 to 19.7 AFM
  minutes (mean 10.3). The one-shot ranking on the same cells takes 5.2 to 15.8 (mean 9.1), and one
  scan of the whole area takes 14.4, 32.9 and 32.8. The agent was faster than the one-shot ranking in
  2 sessions, equal in 4 and slower in 4.
- **Wire (3 sessions):** the agent stopped with one target of three in two sessions, after 9.6 and
  7.7 minutes. In both it believed it had three: the planner's match probabilities were 0.71 to 0.87
  for the tiles it counted that do not qualify. The wire has no BSD, and the percentile cutoff is
  estimated from few scans; the cause was not tested further. In the third session it reached three
  targets in 21.1 minutes (one-shot ranking 34.5, whole area 15.2).
- **Stopping.** The score stops the clock at the third true target, which the agent cannot see. It
  often kept scanning past that point to be sure: 5.2 to 39.9 minutes in all on the BSD fields, more
  than one whole-area scan in 2 of the 10 sessions. On brass "smoothest" it reached the 40-minute cap
  after 23 scans, still unsure of its third tile, because the cutoff sat inside a cluster of
  near-equal tiles.

## What this does and does not show

It shows that the tool interface is sufficient for a general-purpose agent, with no code access and
no task-specific training, to run the plan, measure, update loop end to end and decide when to
stop (it stopped wrongly in two wire sessions). It does not show that the agent plans better than the rules: it mostly followed the planner's
proposals, and it is about a minute slower on average on the BSD fields. One session per request is
a small sample, and these are the fields the planner was developed on.
