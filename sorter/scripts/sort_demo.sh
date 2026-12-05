#!/usr/bin/env bash
# The sorting demo on the robot laptop (~/sort_demo): the simulation-trained SmolVLA (s4) picks each brick off the table
# and releases it into the plate of its colour (green -> green, blue -> cyan, others -> pink); IK carries in between.
# Lay 2x2 and 2x4 bricks, studs up, 5 cm apart, x 21-27 cm from the base's turning axis; s4 has never seen 1x2.
# A missed brick is tried again (at most 3 times); the learned release falls back to script after 2 failures.
# At the end (or Ctrl+C, which parks the arm) a summary: grasps, bricks taken, releases.
# Web view: http://localhost:8790 on the laptop (from the Mac: ssh -N -L 8790:localhost:8790 intel@<laptop>).
#
#   ~/sort_demo                    # 30 grasps at most
#   TRIALS=10 ~/sort_demo
#   ~/sort_demo --release script   # learned grasp, scripted release
#   ~/sort_demo --scripted         # fallback: scripted grasp and release (IK only), same loop and sorting
exec ~/grasp -c s4 --go --sort --trials "${TRIALS:-30}" "$@"
