"""External heads consuming detached, deep self-attention K/V, not flow outputs."""
import math
import torch
from torch import nn
from torch.nn import functional as F

class KVProjector(nn.Module):
 def __init__(self,dim=5120,width=256):
  super().__init__();self.kn=nn.LayerNorm(dim);self.vn=nn.LayerNorm(dim)
  self.k=nn.Linear(dim,width);self.v=nn.Linear(dim,width)
  self.position=nn.Parameter(torch.randn(1,1960,width)*.02)
 def forward(self,k,v):
  return self.k(self.kn(k.float()))+self.position,self.v(self.vn(v.float()))

class QueryHead(nn.Module):
 def __init__(self):
  super().__init__();self.project=KVProjector();self.query=nn.Parameter(torch.randn(1,1,256)*.02)
  self.norm=nn.LayerNorm(256);self.mlp=nn.Sequential(nn.Linear(256,256),nn.GELU(),nn.Linear(256,4))
 def forward(self,k,v):
  keys,values=self.project(k,v);q=self.query.expand(k.shape[0],-1,-1)
  weights=(q@keys.transpose(-1,-2)/math.sqrt(256)).softmax(-1)
  z=self.mlp(self.norm(q+weights@values)).squeeze(1).sigmoid()
  # Ordered corners with differentiable positive width/height.
  lo=z[:,:2];hi=lo+(1-lo)*z[:,2:]
  return torch.cat([lo,hi],-1)

class MaskHead(nn.Module):
 def __init__(self):
  super().__init__();self.project=KVProjector();self.mlp=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,128),nn.GELU(),nn.Linear(128,1))
 def forward(self,k,v):
  keys,values=self.project(k,v)
  x=(keys+values).reshape(-1,5,14,28,256)
  x=(x[:,:,:,:14]+x[:,:,:,14:])*.5
  return self.mlp(x.mean(1)).squeeze(-1)

def overlap(pred,target):
 lo=torch.maximum(pred[:,:2],target[:,:2]);hi=torch.minimum(pred[:,2:],target[:,2:])
 inter=(hi-lo).clamp(min=0).prod(-1)
 pa=(pred[:,2:]-pred[:,:2]).prod(-1);ta=(target[:,2:]-target[:,:2]).prod(-1)
 union=pa+ta-inter;iou=inter/union.clamp(min=1e-6)
 enclosing=(torch.maximum(pred[:,2:],target[:,2:])-torch.minimum(pred[:,:2],target[:,:2])).prod(-1)
 giou=iou-(enclosing-union)/enclosing.clamp(min=1e-6)
 return iou,giou,inter/ta.clamp(min=1e-6),pa

def box_mask(box):
 # Any token intersecting box is positive, matching conservative oracle rasterization.
 grid=torch.arange(14,device=box.device)/14
 x=(grid[None,:]<box[:,2,None])&((grid+1/14)[None,:]>box[:,0,None])
 y=(grid[None,:]<box[:,3,None])&((grid+1/14)[None,:]>box[:,1,None])
 return y[:,:,None]&x[:,None,:]

def losses(box,mask,target):
 _,giou,_,_=overlap(box,target)
 q=5*F.l1_loss(box,target)+2*(1-giou).mean()
 truth=box_mask(target).float();prob=mask.sigmoid()
 dice=1-(2*(prob*truth).sum((1,2))+1)/(prob.sum((1,2))+truth.sum((1,2))+1)
 m=F.binary_cross_entropy_with_logits(mask,truth)+dice.mean()
 return q,m
