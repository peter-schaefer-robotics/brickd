"""Exact empirical quantiles over numeric LeRobot parquet channels."""
from pathlib import Path
import json
import numpy as np

def quantiles(values: np.ndarray, coordinate_floor: float=.02) -> dict:
    x=np.asarray(values,dtype=np.float64)
    if x.ndim!=2 or len(x)==0 or not np.isfinite(x).all():raise ValueError('invalid numeric samples')
    lo,hi=np.quantile(x,[.01,.99],axis=0); center=(lo+hi)/2
    floor=np.full(x.shape[1],1e-5)
    if x.shape[1] in (13,19,25):floor[[-7,-6,-5,-3,-2,-1]]=coordinate_floor
    half=np.maximum((hi-lo)/2,floor)
    return {'q01':(center-half).tolist(),'q99':(center+half).tolist()}

def update_quantiles(root: Path) -> dict:
    import pyarrow.parquet as pq
    root=Path(root);path=root/'meta/stats.json';stats=json.loads(path.read_text()); keys=('observation.state','action'); vals={k:[] for k in keys}
    for f in sorted((root/'data').rglob('*.parquet')):
        for batch in pq.ParquetFile(f).iter_batches(columns=list(keys)):
            for k,v in batch.to_pydict().items():vals[k].extend(v)
    for k in keys:stats[k].update(quantiles(np.asarray(vals[k])))
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(stats,indent=2));temp.replace(path);return stats
