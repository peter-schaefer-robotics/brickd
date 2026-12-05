#!/usr/bin/env bash
# The sorting demo on the robot laptop (~/sort_demo): the simulation-trained SmolVLA (s4) picks each brick off the table,
# IK carries it to the plate of its colour (green -> green, blue -> cyan, others -> pink) and a scripted release puts it in.
# Lay 2x2 and 2x4 bricks, studs up, at least 4 cm apart, in s4's work zone: x 21-28 cm from the base's turning axis, at
# most 6.5 cm to the side (sort run 2026-12-05: 14 of 17 held there, 6 of 13 outside). Bricks outside are named once
# ("please move") and left alone. s4 has never seen 1x2.
# A missed brick is tried again (at most 3 times). At the end (or Ctrl+C, which parks the arm) a summary: grasps, bricks
# taken, releases.
# Web view: http://localhost:8790 on the laptop (from the Mac: ssh -N -L 8790:localhost:8790 intel@<laptop>).
#
#   ~/sort_demo                    # 30 grasps at most
#   TRIALS=10 ~/sort_demo
#   ~/sort_demo --release policy   # learned release (3 of 5 on 2026-12-05; falls back to script after 2 failures)
#   ~/sort_demo --any-zone         # also try bricks outside the work zone
#   ~/sort_demo --scripted         # fallback: scripted grasp and release (IK only), same loop and sorting
exec ~/grasp -c s4 --go --sort --release script --trials "${TRIALS:-30}" "$@"
