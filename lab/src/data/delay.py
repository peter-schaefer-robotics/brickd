"""Causal observation delay augmentation, without crossing inspection reveal."""
import numpy as np

def delay_rows(rows: list[dict],delay: int) -> list[dict]:
    if not 0<=delay<=6:raise ValueError('delay must be 0..6 frames')
    if not delay:return rows
    result=[]
    for i,row in enumerate(rows):
        previous=rows[max(0,i-delay)];current_state=np.asarray(row['observation.state']);old_state=np.asarray(previous['observation.state'])
        # Avoid mixing different target or hidden/revealed destination phases.
        if bool(np.any(current_state[-3:]))!=bool(np.any(old_state[-3:])) or row['task']!=previous['task']:previous=row
        result.append({**row,**{k:v for k,v in previous.items() if k.startswith('observation.')}})
    return result
