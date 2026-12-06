#!~/so101-vla-env/bin/python
"""One top frame (writes ~/compare/table_bricks.json for policy_compare.py table): where the bricks lie (fitted map), as the grasp test would see them. No arm."""
import sys, json, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.home())); sys.path.insert(0, str(Path.home() / 'ik_teacher'))
import pyrealsense2 as rs
import ik_start as iks
from ik_teacher_lib import FittedTopView
pipe, cfg = rs.pipeline(), rs.config()
cfg.enable_device('349222060289'); cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.rgb8, 30)
pipe.start(cfg)
try:
    for _ in range(20):
        f = pipe.wait_for_frames(3000)
    rgb = np.asanyarray(f.get_color_frame().get_data()).copy()
finally:
    pipe.stop()
view = FittedTopView(Path.home() / 'ik_teacher/ik_teacher_calib.json', Path.home() / 'ik_teacher/ref_top.jpg')
bricks, td, _ = iks.find_bricks(rgb, view)
out = [dict(x=round(float(b['xy'][0]) * 100, 1), y=round(float(b['xy'][1]) * 100, 1), colour=b['colour'], shape=b['shape'],
            yaw=round(float(np.degrees(b['yaw'])))) for b in bricks]
print(json.dumps(out))
(Path.home() / 'compare/table_bricks.json').write_text(json.dumps(out, indent=1))
import cv2
cv2.imwrite(str(Path.home() / 'compare/table_now.jpg'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
