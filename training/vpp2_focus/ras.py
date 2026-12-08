"""Oracle or predicted ROI sparse refresh: original RoPE positions, cached full-context K/V.
All latents keep following the original scheduler. No training or weight edits.
"""
import types
import torch


class RegionRefresh:
    def __init__(self, dit, active):
        self.dit=dit; self.active=active; self.cache={}; self.patch_cache=None
        self.original=dit.forward; self.attention_originals=[]; self.calls=0
        self.trace=[]

    def __enter__(self):
        from vpp2.models.wan21_14b.wan_video_dit import rope_apply, flash_attention
        owner=self
        for idx,block in enumerate(self.dit.blocks):
            attn=block.self_attn
            self.attention_originals.append(attn.forward)
            def attention(this,x,freqs,self_attn_mask=None,layer=idx):
                assert self_attn_mask is None
                q=rope_apply(this.norm_q(this.q(x)),freqs,this.num_heads)
                k=rope_apply(this.norm_k(this.k(x)),freqs,this.num_heads)
                v=this.v(x)
                if owner.calls==0:
                    owner.cache[layer]=(k.clone(),v.clone())
                else:
                    ck,cv=owner.cache[layer]
                    ck[:,owner.ids]=k;cv[:,owner.ids]=v
                    k,v=ck,cv
                return this.o(flash_attention(q,k,v,this.num_heads))
            attn.forward=types.MethodType(attention,attn)
        def forward(this,**kwargs):
            pre=this.pre_dit(**kwargs)
            tokens=pre['tokens']; full=tokens.shape[1]
            owner.ids=torch.arange(full,device=tokens.device) if owner.calls==0 else owner.active.to(tokens.device)
            ids=owner.ids
            x=tokens[:,ids];freqs=pre['freqs'][ids]
            tmod=pre['t_mod']
            if tmod.ndim==4: tmod=tmod[:,ids]
            context_mask=pre['context_mask']
            if context_mask is not None and context_mask.ndim>=3:
                context_mask=context_mask.index_select(-2,ids)
            for block in this.blocks:
                x=block(x,pre['context'],tmod,freqs,context_mask=context_mask)
            t=pre['t']
            if t.ndim==3:t=t[:,ids]
            patches=this.head(x,t)
            if owner.calls==0:owner.patch_cache=patches.clone()
            else:owner.patch_cache[:,ids]=patches
            result=this.unpatchify(owner.patch_cache,pre['meta']['grid_size'])
            if owner.calls==0 and callable(owner.active):
                # Selector sees only model-produced K/V, never labels or future RGB.
                owner.active=owner.active(*owner.cache[len(this.blocks)-1])
                if owner.active.ndim!=1 or owner.active.numel()==0:
                    raise ValueError('ROI selector must return nonempty flat token indices')
            owner.trace.append(dict(step=owner.calls+1,active_tokens=len(ids),total_tokens=full))
            owner.calls+=1
            return result
        self.dit.forward=types.MethodType(forward,self.dit)
        return self

    def __exit__(self,*args):
        self.dit.forward=self.original
        for block,original in zip(self.dit.blocks,self.attention_originals):block.self_attn.forward=original
        self.cache.clear();self.patch_cache=None
