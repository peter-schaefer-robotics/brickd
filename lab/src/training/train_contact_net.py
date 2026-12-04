"""Train on captured contact windows, optionally export static ONNX/OpenVINO."""
import argparse
from pathlib import Path
import numpy as np
from src.control.contact_net import make_model

def train(x: np.ndarray,y: np.ndarray,epochs: int=15,seed: int=42):
    import torch
    torch.manual_seed(seed); torch.set_num_threads(2); model=make_model(); x=torch.as_tensor(x,dtype=torch.float32); y=torch.as_tensor(y,dtype=torch.long)
    if x.ndim!=3 or x.shape[1:]!=(24,10) or len(x)!=len(y) or len(x)<5 or y.min()<0 or y.max()>4: raise ValueError('invalid contact dataset')
    opt=torch.optim.AdamW(model.parameters(),lr=.002); weight=1/torch.bincount(y,minlength=5).float().clamp(min=1); weight/=weight.mean()
    for _ in range(epochs):
        for ids in torch.randperm(len(x)).split(64):
            loss=torch.nn.functional.cross_entropy(model(x[ids]),y[ids],weight=weight); opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('data'); p.add_argument('--output',default='contact.pt'); p.add_argument('--epochs',type=int,default=15); p.add_argument('--ir'); a=p.parse_args(); import torch
    paths=sorted(Path(a.data).glob('*.npz')) if Path(a.data).is_dir() else [Path(a.data)]; arrays=[np.load(p) for p in paths]; x=np.concatenate([d['x'] for d in arrays]); y=np.concatenate([d['y'] for d in arrays]); model=train(x,y,a.epochs); torch.save(model.state_dict(),a.output)
    if a.ir:
        import openvino as ov
        ir=ov.convert_model(model,example_input=torch.from_numpy(x[:1])); ov.save_model(ir,a.ir)
if __name__=='__main__':main()
