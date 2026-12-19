<!-- Posted 2026-12-19; links to the Medium article published 2026-12-19: https://medium.com/@cjhuanglab/a-pick-and-place-robot-that-knows-when-it-missed-fd7ec8445d62
     Numbers from results/N3/20261218T225136Z_seed2063777319/. -->

Milestone 3 of my vision-guided robot cell: pick and place in simulation. It passed every check, but on the normal trials you can't tell it apart from a script that checks nothing.

On 50 normal trials, my policy and a blind reference script both placed 50 of 50 boxes. The script was even faster: it never stops to check.

Only the 10 miss trials separate them. There the estimated box position is 20–30 mm off, so the gripper closes on nothing. The script lifted an empty gripper, "placed" nothing and said "done", 10 times out of 10. My policy said "failed" all 10 times, right after closing, by reading how far the gripper joint closed.

A test where nothing goes wrong can't tell you whether a system notices when something does.

Two honest caveats. My first miss-trial design penalised honesty: some long boxes could still be gripped by one end, so I amended the spec so every miss trial is a sure miss. And an off-centre grip still reads like a good one, a gap the gate doesn't measure. The worst placement was 8.86 mm off; only the median (2.49 mm) is gated.

How it was built: I wrote the spec; a builder agent (Claude) wrote the policy under a rule not to read the tests; an independent evaluator agent ran the gate once on a fresh seed.

Code and raw results: https://github.com/chenjin-huang/vision-robot-cell

#robotics #MuJoCo #manipulation #AIagents #simulation
