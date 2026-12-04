"""Audit actual accepted disturbance distribution; fail on missing requested coverage."""
import argparse
from collections import Counter
import json
from pathlib import Path
from src.sim.hand import HAND_KINDS

def audit(accepted: list[dict], failed: list[dict]) -> dict:
    def counts(rows: list[dict]) -> dict:
        return dict(Counter(r.get('disturbance') or 'clean' for r in rows))
    a=counts(accepted);f=counts(failed)
    hand=[r for r in accepted if r.get('disturbance') in HAND_KINDS]
    verified=[r for r in hand if not r.get('hand_robot_contacts') and (r.get('hand_active_frames',0)>0 if r['disturbance']=='hand_occlude' else r.get('hand_contacts',0)>0 and (r.get('hand_rotation_rad',0)>=.15 if r['disturbance']=='hand_rotate' else r.get('hand_shift_m',0)>=.025)) and (r['disturbance']!='hand_repeat' or r.get('hand_repetitions',0)>=2)]
    return {'accepted':a,'failed':f,'accepted_total':len(accepted),'disturbed_accepted':len(accepted)-a.get('clean',0),'verified_hand_episodes':len(verified),'invalid_hand_episodes':len(hand)-len(verified),'external_slips_verified':sum(r.get('external_slip_verified') is True for r in accepted)}

def main() -> None:
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--output',type=Path);p.add_argument('--min-hand',type=int,default=0);p.add_argument('--min-disturbed',type=int,default=0);p.add_argument('--min-external-slip',type=int,default=0);a=p.parse_args()
    def load(suffix):
        path=a.root.parent/(a.root.name+suffix);return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    r=audit(load('_accepted.jsonl'),load('_failed.jsonl'));r['passed']=r['verified_hand_episodes']>=a.min_hand and r['disturbed_accepted']>=a.min_disturbed and r['external_slips_verified']>=a.min_external_slip and not r['invalid_hand_episodes'];s=json.dumps(r,indent=2);print(s)
    if a.output:a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(s+'\n')
    raise SystemExit(0 if r['passed'] else 1)
if __name__=='__main__':main()
