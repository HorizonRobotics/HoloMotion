"""CPU structure only. Fake streams/graphs do not establish CUDA capture support."""
import ast
from pathlib import Path
from threading import RLock
import unittest
from unittest.mock import patch
import torch

SOURCE=Path(__file__).resolve().parents[1]/'holomotion/src/env/reference_tracking/_stationary_native_mma.py'


def actual_dispatch_methods():
    tree=ast.parse(SOURCE.read_text())
    cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='NativeMmaState')
    methods=[x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name in ('body_targets','_body_targets_on_stream')]
    for method in methods:method.decorator_list=[]
    module=ast.Module(body=methods,type_ignores=[])
    scope={'torch':torch,'NativeMmaPrepared':CpuPrepared}
    exec(compile(ast.fix_missing_locations(module),str(SOURCE),'exec'),scope)
    return type('CpuState',(),{m.name:scope[m.name] for m in methods})


class Stream:
    def __init__(self,handle):self.cuda_stream=handle;self.waits=[]
    def wait_event(self,event):self.waits.append(event)


class CpuPrepared:
    def __init__(self,owner,n):
        self.ids=torch.empty(n,dtype=torch.int64)
        self.targets=tuple(torch.empty((n,14)+shape) for shape in ((3,),(3,3),(3,),(3,)))
    def run(self,ids):
        self.ids.copy_(ids)
        for target in self.targets:
            values=ids.float().reshape((len(ids),)+(1,)*(target.ndim-1))
            target.copy_(values.expand_as(target))
        return tuple(value.clone() for value in self.targets)


class StreamOwnership(unittest.TestCase):
    def make_state(self):
        state=actual_dispatch_methods()()
        state._stream_lock=RLock();state._stream_owners={};state.root_p_tensor=torch.zeros(17,3)
        state.prepared={};state.capture_enabled=True;state.tracked=list(range(14))
        return state

    def query(self,state,stream,frames,capturing=False):
        with patch.object(torch.cuda,'current_stream',return_value=stream),patch.object(torch.cuda,'is_current_stream_capturing',return_value=capturing):
            return state.body_targets(frames)

    def test_same_shape_different_streams_own_distinct_mutable_buffers(self):
        state=self.make_state();a,b=Stream(11),Stream(22);ids=torch.arange(17)
        first=self.query(state,a,ids)
        saved=tuple(x.clone() for x in first)
        self.query(state,b,ids+100)
        self.query(state,a,ids+200)
        self.assertEqual(set(state.prepared),{(17,11),(17,22)})
        owners=list(state.prepared.values())
        self.assertNotEqual(owners[0].ids.data_ptr(),owners[1].ids.data_ptr())
        self.assertTrue(set(x.data_ptr() for x in owners[0].targets).isdisjoint(x.data_ptr() for x in owners[1].targets))
        self.assertIs(state._stream_owners[11],a);self.assertIs(state._stream_owners[22],b)
        self.assertEqual(a.waits,[])
        self.assertEqual(b.waits,[])
        for x,y in zip(first,saved,strict=True):torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_cold_external_capture_rejected_before_workspace_creation(self):
        state=self.make_state();s=Stream(11);ids=torch.arange(17)
        with self.assertRaisesRegex(RuntimeError,'Warm stationary query shape'):
            self.query(state,s,ids,capturing=True)
        self.assertEqual(state.prepared,{})
        self.query(state,s,ids)
        self.query(state,s,ids,capturing=True)
        self.assertEqual(len(state.prepared),1)
        with self.assertRaisesRegex(RuntimeError,'Warm stationary query shape'):
            self.query(state,Stream(22),ids,capturing=True)
        self.assertEqual(set(state.prepared),{(17,11)})

    def test_three_warm_dispatch_capture_replay_actor_alternation_structure(self):
        state=self.make_state();label,actor=Stream(11),Stream(0)
        ids=torch.arange(17)
        for _ in range(3):self.query(state,label,ids)
        held=self.query(state,label,ids,capturing=True)
        saved=tuple(x.clone() for x in held)
        for step in range(4):
            actor_out=self.query(state,actor,ids+step)
            self.query(state,label,ids+step+10)
            for x,y in zip(held,saved,strict=True):torch.testing.assert_close(x,y,rtol=0,atol=0)
            self.assertFalse(any(x.data_ptr()==y.data_ptr() for x in actor_out for y in held))
        self.assertFalse(torch.cuda.is_initialized())

if __name__=='__main__':unittest.main()
