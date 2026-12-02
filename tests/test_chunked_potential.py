import copy
import unittest
import torch
from planning_dataset.chunked_potential import split_encoding,chunk_logits,ChunkedKevPotentialModel
from planning_dataset.potential_training import load_split,features,potential_loss,LEVELS
from planning_dataset.constraints import blocksworld_layer


def encoding(count):
    ids=[1,2,3];seg=[0]*3;pos=[0,1,2];opt=[-1]*3;decide=[];options=[]
    for q in range(count):
        base=len(ids)
        branch=[10+q]+list(range(100,109))+[200+q]
        ids+=branch;seg+=[q+1]*len(branch);pos+=list(range(3,3+len(branch)))
        opt+=[-1]+list(range(9))+[-2]
        decide.append(len(ids)-1);options.append(list(range(base+1,base+10)))
    return dict(ids=ids,seg=seg,pos=pos,opt=opt,decide_idx=decide,opt_idx=options,
                labels=[0]*count,state_tokens=3,state_truncated=False,option_isolation=False)


class FakePointer(torch.nn.Module):
    def __init__(self,dropout=0.):
        super().__init__()
        self.embedding=torch.nn.Embedding(512,32)
        self.head=torch.nn.Linear(32,9)
        self.dropout=torch.nn.Dropout(dropout)

    def forward(self,enc):
        ids=torch.tensor([enc['ids'][d] for d in enc['decide_idx']])
        h=self.dropout(torch.tanh(self.embedding(ids)))
        return list(self.head(h).unbind())


class ChunkedPotentialTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def test_split_keeps_prefix_order_positions_and_option_pointers(self):
        enc=encoding(11)
        parts=split_encoding(enc,4)
        self.assertEqual([len(p['decide_idx']) for p in parts],[4,4,3])
        decisions=[];options=[]
        for part in parts:
            self.assertEqual(part['ids'][:3],enc['ids'][:3])
            self.assertEqual(part['seg'][:3],[0,0,0])
            self.assertEqual(part['state_tokens'],3)
            for d,opts in zip(part['decide_idx'],part['opt_idx']):
                decisions.append(part['ids'][d]);options.append([part['ids'][i] for i in opts])
                self.assertEqual(part['pos'][d],enc['pos'][enc['ids'].index(part['ids'][d])])
        self.assertEqual(decisions,[enc['ids'][d] for d in enc['decide_idx']])
        self.assertEqual(options,[[enc['ids'][i] for i in opts] for opts in enc['opt_idx']])

    def test_full_loss_gradients_and_update_match_unchunked(self):
        problem=load_split('blocksworld-repair-v1','train')[0]
        enc=encoding(len(problem.predicates))
        reference=FakePointer();chunked=copy.deepcopy(reference)
        results=[]
        for model,use_chunks in [(reference,False),(chunked,True)]:
            logits=chunk_logits(model,split_encoding(enc,4)) if use_chunks else torch.stack(model(enc)).float()
            weights=logits.softmax(-1).double() @ logits.new_tensor(LEVELS).double()
            out=blocksworld_layer(problem.record)(weights,features(problem.states,problem.predicates))
            loss=potential_loss(out,problem.labels)[0]
            loss.backward()
            results.append((weights.detach(),loss.detach(),[p.grad.clone() for p in model.parameters()]))
        for a,b in zip(results[0][:2],results[1][:2]):torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
        for a,b in zip(results[0][2],results[1][2]):torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
        for model in (reference,chunked):torch.optim.AdamW(model.parameters(),lr=.001).step()
        for a,b in zip(reference.parameters(),chunked.parameters()):torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)

    def test_checkpoint_preserves_dropout_rng_and_gradients(self):
        plain=FakePointer(.3);checked=copy.deepcopy(plain);parts=split_encoding(encoding(13),4)
        outputs=[];gradients=[];rng=[]
        for model,checkpointed in [(plain,False),(checked,True)]:
            torch.manual_seed(123)
            z=chunk_logits(model,parts,use_checkpoint=checkpointed)
            z.square().sum().backward()
            outputs.append(z.detach());gradients.append([p.grad.clone() for p in model.parameters()]);rng.append(torch.get_rng_state())
        torch.testing.assert_close(*outputs,rtol=0,atol=0)
        for a,b in zip(*gradients):torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertTrue(torch.equal(*rng))

    def test_saved_activation_references_are_reduced(self):
        totals=[]
        for use_checkpoint in (False,True):
            model=FakePointer();saved=[]
            def pack(tensor):saved.append(tensor.numel());return tensor
            with torch.autograd.graph.saved_tensors_hooks(pack,lambda x:x):
                z=chunk_logits(model,split_encoding(encoding(121),4),use_checkpoint=use_checkpoint)
                z.square().sum().backward()
            totals.append(sum(saved))
        self.assertLess(totals[1],totals[0])

    def test_wrapper_keeps_state_keys_and_uses_no_inference_api(self):
        model=ChunkedKevPotentialModel.__new__(ChunkedKevPotentialModel)
        torch.nn.Module.__init__(model)
        model.kev=FakePointer();model.predicate_chunk_size=4;model._chunk_encodings={}
        problem=load_split('blocksworld-repair-v1','train')[0]
        model.encodings={problem.record['problem_id']:encoding(len(problem.predicates))}
        keys=set(model.state_dict())
        weights=model(problem)
        self.assertEqual(weights.shape,(len(problem.predicates),))
        self.assertTrue(weights.requires_grad)
        weights.sum().backward()
        self.assertEqual(keys,set(model.state_dict()))
        self.assertGreater(model.kev.head.weight.grad.abs().sum(),0)
        with self.assertRaises(ValueError):split_encoding(encoding(2),0)


if __name__=='__main__':unittest.main()
