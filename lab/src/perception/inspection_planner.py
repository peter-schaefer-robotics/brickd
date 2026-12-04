"""Conservative per-face quality and anomaly evidence tracking."""
from collections import defaultdict,deque
import cv2
import numpy as np
FACES=('top','side_a','side_b')
class CoverageTracker:
    def __init__(self,clean: float=.25,reject: float=.65,blur: float=15.):
        self.clean=clean; self.reject=reject; self.blur=blur; self.history=defaultdict(lambda:deque(maxlen=5))
    def observe(self,key: str,face: str,crop: np.ndarray,score: float) -> bool:
        if face not in FACES:raise ValueError(face)
        gray=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY); valid=np.any(crop,axis=-1)
        if valid.sum()<100 or cv2.Laplacian(gray,cv2.CV_32F)[valid].var()<self.blur:return False
        self.history[key,face].append(float(score));return True
    def decision(self,key: str,required: tuple=FACES) -> tuple[str,str|None]:
        med={f:float(np.median(self.history[key,f])) for f in required if len(self.history[key,f])>=3}
        if any(s>=self.reject for s in med.values()):return 'REJECT',None
        for f in required:
            if f not in med or med[f]>self.clean:return 'UNKNOWN',f
        return 'CLEAN_INSPECT',None

class PatchMemory:
    """AnomalyDINO-style cosine nearest-patch memory; encoder returns N x D features."""
    def __init__(self,encoder,max_patches: int=4096):self.encoder=encoder;self.max_patches=max_patches;self.bank=None
    @staticmethod
    def norm(x):
        x=np.asarray(x,np.float32);return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)
    def fit(self,crops: list[np.ndarray]) -> None:
        if not crops:raise ValueError('normal reference crops required')
        bank=self.norm(np.concatenate([self.encoder(c) for c in crops]));self.bank=bank[np.linspace(0,len(bank)-1,min(len(bank),self.max_patches),dtype=int)]
    def score(self,crop: np.ndarray) -> tuple[float,np.ndarray]:
        if self.bank is None:raise RuntimeError('fit reference bank first')
        p=self.norm(self.encoder(crop));dist=np.clip(1-(p@self.bank.T).max(1),0,2); side=int(np.sqrt(len(dist)))
        if side*side!=len(dist):raise ValueError('square patch grid required')
        heat=cv2.resize(dist.reshape(side,side),(256,256));return float(np.quantile(dist,.95)),heat

class DinoOVEncoder:
    """Static exported DINOv2 patch-token model (no CLS token in output)."""
    def __init__(self,xml,device: str='GPU'):
        import openvino as ov
        self.model=ov.Core().compile_model(str(xml),device); self.shape=tuple(self.model.input().shape)
    def __call__(self,crop: np.ndarray) -> np.ndarray:
        h,w=self.shape[-2:]; x=cv2.resize(crop,(w,h)).astype(np.float32)/255; x=(x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32); return np.asarray(self.model([x.transpose(2,0,1)[None]])[self.model.output(0)])[0]

def export_dino(output: str,model_id: str='facebook/dinov2-small') -> None:
    import torch,openvino as ov
    from transformers import AutoModel
    model=AutoModel.from_pretrained(model_id).eval()
    class Tokens(torch.nn.Module):
        def __init__(self):super().__init__();self.model=model
        def forward(self,x):return self.model(pixel_values=x).last_hidden_state[:,1:]
    wrapper=Tokens().eval(); x=torch.zeros((1,3,224,224),dtype=torch.float32)
    ir=ov.convert_model(wrapper,example_input=x);ir.reshape([1,3,224,224]);ov.save_model(ir,output)

def load_reference_bank(xml: str, folder: str,device: str='GPU') -> PatchMemory:
    from pathlib import Path
    crops=[]
    for p in sorted(Path(folder).iterdir()):
        im=cv2.imread(str(p));
        if im is not None:crops.append(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
    if not 5<=len(crops)<=10:raise ValueError('provide 5–10 clean reference crops for one object type')
    memory=PatchMemory(DinoOVEncoder(xml,device));memory.fit(crops);return memory

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--export',required=True);p.add_argument('--model-id',default='facebook/dinov2-small');a=p.parse_args();export_dino(a.export,a.model_id)
