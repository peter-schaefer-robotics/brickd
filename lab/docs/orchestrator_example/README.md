# Gemma orchestrator: example input (sim seed 91005)

The first request the orchestrator sends to Gemma (OpenAI-compatible `/v1/chat/completions`):

| File | What |
|---|---|
| `overlay.png` | Image Gemma sees: overhead camera, robot at the bottom, IDs B# (bricks), G# (goals), Q<col><row> (quadrants) |
| `raw.png` | Same frame without the overlay (for comparison only, not sent) |
| `system_prompt.txt` | `gemma.SYSTEM_PROMPT` |
| `user_message.txt` | Text part of we turn: instruction + scene table + investigate routines |
| `request.json` | Full request body (tools, settings); the base64 image is truncated |

Instruction: *"Inspect both red bricks: good ones on the good plate, defective ones on the reject plate."*

Expected reply (tool calls, with what the tools answer for this scene):

```
choose_targets(pairs=[{"pick": "B2", "drop": "inspect"}, {"pick": "B3", "drop": "inspect"}],
               reasoning="The red bricks are B2 and B3 in Q21; destination depends on the inspection.")
  -> ok; drop_desc "decided by IK investigate (reject -> G1, good -> G2)"
submit_command_chain(commands=["Pick up B2", "IK investigate"],
                     explanation="Inspect B2 first; the drop-off follows the inspection report.")
  -> ok; "The chain pauses after the inspection; you will get the inspection report and decide the drop-off."
```

Then the closed loop: the executor picks B2 and inspects it, and the report (`verdict` clean/defect/uncertain,
`score` 0..1, thresholds, `reason`) comes back as the next user turn. Gemma answers
`continue_chain(commands=["Drop off at goal object G2"])` (clean) or `G1` (defect), or
`rerun_inspection(version=2)` if uncertain, then repeats the same for B3.

Regenerate: `direnv exec so101-lab python -m src.orchestrator --overlay-only --seed 91005 --count 4 --out <dir>`.
