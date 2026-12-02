"""Opt-in activation-memory fix, leaving every original training file unchanged.

Split independent KEV question branches into bounded-size chunks, checkpoint
whole chunk forwards, and concatenate differentiable pointer logits before the
unchanged signed expectation and constraint loss. No parameters are added.
"""
import os
import torch
from torch.utils.checkpoint import checkpoint
from .potential_training import KevPotentialModel,LEVELS


def split_encoding(enc,chunk_size):
    if chunk_size<1:
        raise ValueError('Predicate chunk size must be positive')
    count=len(enc['decide_idx'])
    if not count:
        raise ValueError('No predicate questions')
    prefix=next(i for i,s in enumerate(enc['seg']) if s!=0)
    chunks=[]
    for start in range(0,count,chunk_size):
        end=min(count,start+chunk_size)
        indices=list(range(prefix))
        segments=[0]*prefix
        for local,q in enumerate(range(start,end),1):
            left=prefix if q==0 else enc['decide_idx'][q-1]+1
            right=enc['decide_idx'][q]+1
            indices.extend(range(left,right));segments.extend([local]*(right-left))
        remap={old:new for new,old in enumerate(indices)}
        part={k:v for k,v in enc.items() if k not in ('ids','seg','pos','opt','decide_idx','opt_idx','labels')}
        for key in ('ids','pos','opt'):
            part[key]=[enc[key][i] for i in indices]
        part['seg']=segments
        part['decide_idx']=[remap[enc['decide_idx'][q]] for q in range(start,end)]
        part['opt_idx']=[[remap[i] for i in enc['opt_idx'][q]] for q in range(start,end)]
        part['labels']=enc['labels'][start:end]
        chunks.append(part)
    return chunks


def chunk_logits(model,chunks,use_checkpoint=True):
    device=next(model.parameters()).device
    # Passing a device tensor lets checkpoint preserve this rank's CUDA RNG,
    # including LoRA dropout, during backward recomputation.
    marker=torch.empty(0,device=device)
    outputs=[]
    for enc in chunks:
        # Bind enc now: a late-bound loop closure would replay the LAST chunk
        # during backward, silently producing the wrong gradients.
        def forward(_marker,encoding=enc):
            return torch.stack(model(encoding)).float()
        if use_checkpoint and torch.is_grad_enabled():
            z=checkpoint(forward,marker,use_reentrant=False,preserve_rng_state=True)
        else:
            z=forward(marker)
        outputs.append(z)
    return torch.cat(outputs,dim=0)


class ChunkedKevPotentialModel(KevPotentialModel):
    def __init__(self,*args,**kwargs):
        self.predicate_chunk_size=int(os.environ.get('KEV_PREDICATE_CHUNK_SIZE','4'))
        if self.predicate_chunk_size<1:
            raise ValueError('KEV_PREDICATE_CHUNK_SIZE must be positive')
        super().__init__(*args,**kwargs)
        self._chunk_encodings={}

    def forward(self,problem):
        key=problem.record['problem_id']
        if key not in self._chunk_encodings:
            self._chunk_encodings[key]=split_encoding(super().encode(problem),self.predicate_chunk_size)
        z=chunk_logits(self.kev,self._chunk_encodings[key])
        if len(z)!=len(problem.predicates):
            raise ValueError('Predicate/question ordering mismatch')
        return z.softmax(-1).double() @ z.new_tensor(LEVELS).double()
