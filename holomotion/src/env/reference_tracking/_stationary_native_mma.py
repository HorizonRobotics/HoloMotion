"""Experimental native arithmetic reconstruction; qualification is per runtime.

UNQUALIFIED stationary candidate. Arithmetic is carried from ae5382, but
current source/device/population and every consumer require fresh qualification.
"""
from threading import RLock

import torch
import warp as wp
wp.set_module_options({"fuse_fp":False,"enable_backward":False})

@wp.func_native('\nint lane=tid&31, warp=tid>>5, group=lane>>2, t=lane&3;\nint row0=warp*16+group,row1=row0+8,rows=count*3;\nfloat x0=(row0<rows && t<3)?parent_R[row0*3+t]:0.0f;\nfloat x1=(row1<rows && t<3)?parent_R[row1*3+t]:0.0f;\nfloat y0=(t<3 && group<3)?off_R[t*3+group]:0.0f;\nunsigned int ux0=__float_as_uint(x0); unsigned int a0=(ux0+(rounding==0?0x1000u:0xfffu+((ux0>>13)&1u)))&0xffffe000u;\nunsigned int ux1=__float_as_uint(x1); unsigned int a1=(ux1+(rounding==0?0x1000u:0xfffu+((ux1>>13)&1u)))&0xffffe000u;\nunsigned int uy0=__float_as_uint(y0); unsigned int b0=(uy0+(rounding==0?0x1000u:0xfffu+((uy0>>13)&1u)))&0xffffe000u;\nfloat d0=0,d1=0,d2=0,d3=0;\nasm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3):"r"(a0),"r"(a1),"r"(0),"r"(0),"r"(b0),"r"(0));\nfloat r00=__shfl_sync(0xffffffffu,d0,group*4);\nfloat r01=__shfl_sync(0xffffffffu,d1,group*4);\nfloat r02=__shfl_sync(0xffffffffu,d0,group*4+1);\nfloat r10=__shfl_sync(0xffffffffu,d2,group*4);\nfloat r11=__shfl_sync(0xffffffffu,d3,group*4);\nfloat r12=__shfl_sync(0xffffffffu,d2,group*4+1);\nfloat ax=axis[0],ay=axis[1],az=axis[2];\n#pragma unroll\nfor(int half=0;half<2;half++){\n int row=half==0?row0:row1;\n if(row<rows){\n  int frame=row/3,component=row%3;\n  float angle=q[frames[frame]*29+joint];\n  float c=cosf(angle),sn=sinf(angle),C=__fsub_rn(1.0f,c);\n  float rr0=half==0?r00:r10,rr1=half==0?r01:r11,rr2=half==0?r02:r12;\n  #pragma unroll\n  for(int ci=0;ci<2;ci++){\n   int col=t*2+ci;\n   if(col<3){\n    float u0,u1,u2;\n    if(col==0){\n     u0=__fadd_rn(c,__fmul_rn(__fmul_rn(ax,ax),C));\n     u1=__fadd_rn(__fmul_rn(__fmul_rn(ay,ax),C),__fmul_rn(az,sn));\n     u2=__fsub_rn(__fmul_rn(__fmul_rn(az,ax),C),__fmul_rn(ay,sn));\n    }else if(col==1){\n     u0=__fsub_rn(__fmul_rn(__fmul_rn(ax,ay),C),__fmul_rn(az,sn));\n     u1=__fadd_rn(c,__fmul_rn(__fmul_rn(ay,ay),C));\n     u2=__fadd_rn(__fmul_rn(__fmul_rn(az,ay),C),__fmul_rn(ax,sn));\n    }else{\n     u0=__fadd_rn(__fmul_rn(__fmul_rn(ax,az),C),__fmul_rn(ay,sn));\n     u1=__fsub_rn(__fmul_rn(__fmul_rn(ay,az),C),__fmul_rn(ax,sn));\n     u2=__fadd_rn(c,__fmul_rn(__fmul_rn(az,az),C));\n    }\n    float value=__fadd_rn(__fmaf_rn(rr1,u1,__fmul_rn(rr0,u0)),__fmul_rn(rr2,u2));\n    child_R[row*3+col]=value;\n    if(tracked>=0)body_R[(frame*bodies+tracked)*9+component*3+col]=value;\n   }\n  }\n  if(t==0){\n   float dp=__fadd_rn(__fmaf_rn(parent_R[row*3+1],off_p[1],__fmul_rn(parent_R[row*3],off_p[0])),__fmul_rn(parent_R[row*3+2],off_p[2]));\n   dp=__fadd_rn(dp,0.0f);\n   float pi=__fadd_rn(parent_p[row],dp);\n   child_p[row]=pi;\n   if(tracked>=0)body_p[(frame*bodies+tracked)*3+component]=pi;\n   float axis_world=__fadd_rn(__fmaf_rn(rr1,ay,__fmul_rn(rr0,ax)),__fmul_rn(rr2,az));\n   axis_world=__fadd_rn(axis_world,0.0f);\n   float joint_velocity=qd[frames[frame]*29+joint];\n   float wi=__fadd_rn(parent_w[row],__fmul_rn(axis_world,joint_velocity));\n   int k1=(component+1)%3,k2=(component+2)%3;\n   int pr1=frame*9+k1*3,pr2=frame*9+k2*3;\n   float dp1=__fadd_rn(__fmaf_rn(parent_R[pr1+1],off_p[1],__fmul_rn(parent_R[pr1],off_p[0])),__fmul_rn(parent_R[pr1+2],off_p[2]));\n   float dp2=__fadd_rn(__fmaf_rn(parent_R[pr2+1],off_p[1],__fmul_rn(parent_R[pr2],off_p[0])),__fmul_rn(parent_R[pr2+2],off_p[2]));\n   dp1=__fadd_rn(dp1,0.0f);dp2=__fadd_rn(dp2,0.0f);\n   float oldp1=parent_p[frame*3+k1],oldp2=parent_p[frame*3+k2];\n   float delta1=__fsub_rn(__fadd_rn(oldp1,dp1),oldp1);\n   float delta2=__fsub_rn(__fadd_rn(oldp2,dp2),oldp2);\n   float cross=__fmaf_rn(parent_w[frame*3+k1],delta2,-__fmul_rn(parent_w[frame*3+k2],delta1));\n   float vi=__fadd_rn(parent_v[row],cross);\n   child_v[row]=vi;child_w[row]=wi;\n   if(tracked>=0){body_v[(frame*bodies+tracked)*3+component]=vi;body_w[(frame*bodies+tracked)*3+component]=wi;}\n  }\n }\n}\n')
def state_step_native(parent_R:wp.array(dtype=float),parent_p:wp.array(dtype=float),parent_v:wp.array(dtype=float),parent_w:wp.array(dtype=float),q:wp.array(dtype=float),qd:wp.array(dtype=float),frames:wp.array(dtype=wp.int64),axis:wp.array(dtype=float),off_R:wp.array(dtype=float),off_p:wp.array(dtype=float),child_R:wp.array(dtype=float),child_p:wp.array(dtype=float),child_v:wp.array(dtype=float),child_w:wp.array(dtype=float),body_R:wp.array(dtype=float),body_p:wp.array(dtype=float),body_v:wp.array(dtype=float),body_w:wp.array(dtype=float),tid:int,count:int,joint:int,tracked:int,bodies:int,rounding:int): ...

@wp.kernel
def state_step(parent_R:wp.array(dtype=float),parent_p:wp.array(dtype=float),parent_v:wp.array(dtype=float),parent_w:wp.array(dtype=float),q:wp.array(dtype=float),qd:wp.array(dtype=float),frames:wp.array(dtype=wp.int64),axis:wp.array(dtype=float),off_R:wp.array(dtype=float),off_p:wp.array(dtype=float),child_R:wp.array(dtype=float),child_p:wp.array(dtype=float),child_v:wp.array(dtype=float),child_w:wp.array(dtype=float),body_R:wp.array(dtype=float),body_p:wp.array(dtype=float),body_v:wp.array(dtype=float),body_w:wp.array(dtype=float),count:int,joint:int,tracked:int,bodies:int,rounding:int):
 state_step_native(parent_R,parent_p,parent_v,parent_w,q,qd,frames,axis,off_R,off_p,child_R,child_p,child_v,child_w,body_R,body_p,body_v,body_w,wp.tid(),count,joint,tracked,bodies,rounding)

class NativeMmaState:
 def __init__(self,motion,kin,*,special_targets=None,input_rounding="rna",capture=False):
  wp.init()
  if input_rounding not in ("rna","rne"):raise ValueError("Unknown TF32 reconstruction input rounding")
  self._stream_lock=RLock()
  self._stream_owners={}
  self.input_rounding=input_rounding;self.rounding_mode=0 if input_rounding=="rna" else 1
  self.capture_enabled=capture;self.prepared={}
  self.num_frames,self.device=motion.num_frames,motion.device
  self.kin=kin
  for name in ("root_p","root_R","root_v","root_w","q","qd"):
   setattr(self,name+"_tensor",getattr(motion,name))
  self.tracked={i:row for row,i in enumerate(kin.tracked_idx)}
  self.special_ids=torch.arange(65535,(motion.num_frames//65536)*65536,65536,device=motion.device)
  self.special_targets=tuple(v.clone() for v in special_targets) if special_targets is not None else tuple(getattr(motion,n)[self.special_ids].clone() for n in ("body_p","body_R","body_v","body_w"))
  self.q_wp=wp.from_torch(self.q_tensor.reshape(-1));self.qd_wp=wp.from_torch(self.qd_tensor.reshape(-1))
  self.axes_wp=[wp.from_torch(v) for v in kin.axes]
  self.off_R_wp=[wp.from_torch(v.reshape(-1)) for v in kin.off_R]
  self.off_p_wp=[wp.from_torch(v) for v in kin.off_p]
  # Publish the immutable source only after its initialization is complete.
  # Captured queries can then read it on any stream without a graph-external wait.
  source_ready = torch.cuda.Event()
  source_ready.record(torch.cuda.current_stream(self.root_p_tensor.device))
  source_ready.synchronize()

 @torch.no_grad()
 def body_targets(self,frames,*,return_intermediates=False):
  current=torch.cuda.current_stream(self.root_p_tensor.device)
  # Serialize host enqueue sequences. Different streams retain independent
  # ids/slots/targets, so asynchronous GPU work cannot overwrite another bank.
  with self._stream_lock:
   self._stream_owners.setdefault(current.cuda_stream,current)
   return self._body_targets_on_stream(frames,current,return_intermediates=return_intermediates)

 def _body_targets_on_stream(self,frames,current,*,return_intermediates=False):
  shape=tuple(frames.shape);ids=frames.long().reshape(-1).contiguous();n=len(ids);b=len(self.tracked)
  if self.capture_enabled and not return_intermediates and n:
   key=(n,current.cuda_stream)
   if key not in self.prepared:
    if torch.cuda.is_current_stream_capturing():
     raise RuntimeError("Warm stationary query shape on this stream before external CUDA capture")
    self.prepared[key]=NativeMmaPrepared(self,n)
   values=self.prepared[key].run(ids)
   return tuple(v.reshape(shape+tuple(v.shape[1:])) for v in values)
  P=[self.root_p_tensor[ids]];R=[self.root_R_tensor[ids]];V=[self.root_v_tensor[ids]];W=[self.root_w_tensor[ids]]
  targets=tuple(torch.empty((n,b)+s,device=ids.device) for s in ((3,),(3,3),(3,),(3,)))
  outp,outR,outv,outw=targets
  if not n:
   return (targets,(P,R,V,W)) if return_intermediates else tuple(v.reshape(shape+tuple(v.shape[1:])) for v in targets)
  if 0 in self.tracked:
   for target,value in zip(targets,(P[0],R[0],V[0],W[0])):target[:,self.tracked[0]].copy_(value)
  stream=wp.stream_from_torch(torch.cuda.current_stream(ids.device));wpids=wp.from_torch(ids)
  for i in range(1,self.kin.num_bodies):
   par=self.kin.parent[i]
   p=torch.empty((n,3),device=ids.device);r=torch.empty((n,3,3),device=ids.device)
   v=torch.empty((n,3),device=ids.device);ww=torch.empty((n,3),device=ids.device)
   wp.launch(state_step,dim=((n*3+15)//16)*32,
    inputs=[wp.from_torch(R[par].reshape(-1)),wp.from_torch(P[par].reshape(-1)),wp.from_torch(V[par].reshape(-1)),wp.from_torch(W[par].reshape(-1)),self.q_wp,self.qd_wp,wpids,self.axes_wp[i],self.off_R_wp[i],self.off_p_wp[i],wp.from_torch(r.reshape(-1)),wp.from_torch(p.reshape(-1)),wp.from_torch(v.reshape(-1)),wp.from_torch(ww.reshape(-1)),wp.from_torch(outR.reshape(-1)),wp.from_torch(outp.reshape(-1)),wp.from_torch(outv.reshape(-1)),wp.from_torch(outw.reshape(-1)),n,self.kin.joint_idx[i],self.tracked.get(i,-1),b,self.rounding_mode],
    device=str(ids.device),stream=stream,block_dim=128)
   P.append(p);R.append(r);V.append(v);W.append(ww)
  wp.launch(restore_special,dim=n,inputs=[wpids,*[wp.from_torch(v.reshape(-1)) for v in self.special_targets],*[wp.from_torch(v.reshape(-1)) for v in targets],(self.num_frames//65536)*65536],device=str(ids.device),stream=stream)
  if return_intermediates:return targets,(P,R,V,W)
  return tuple(v.reshape(shape+tuple(v.shape[1:])) for v in targets)


@wp.kernel
def gather_roots(ids:wp.array(dtype=wp.int64),source_p:wp.array(dtype=float),source_R:wp.array(dtype=float),source_v:wp.array(dtype=float),source_w:wp.array(dtype=float),p:wp.array(dtype=float),r:wp.array(dtype=float),v:wp.array(dtype=float),w:wp.array(dtype=float),outp:wp.array(dtype=float),outR:wp.array(dtype=float),outv:wp.array(dtype=float),outw:wp.array(dtype=float),bodies:int,tracked:int):
 tid=wp.tid();frame=tid//9;col=tid%9;src=ids[frame]
 value=source_R[src*wp.int64(9)+wp.int64(col)];r[frame*9+col]=value
 if tracked>=0:outR[(frame*bodies+tracked)*9+col]=value
 if col<3:
  pp=source_p[src*wp.int64(3)+wp.int64(col)];vv=source_v[src*wp.int64(3)+wp.int64(col)];ww=source_w[src*wp.int64(3)+wp.int64(col)]
  p[frame*3+col]=pp;v[frame*3+col]=vv;w[frame*3+col]=ww
  if tracked>=0:
   outp[(frame*bodies+tracked)*3+col]=pp;outv[(frame*bodies+tracked)*3+col]=vv;outw[(frame*bodies+tracked)*3+col]=ww

@wp.kernel
def restore_special(ids:wp.array(dtype=wp.int64),cachep:wp.array(dtype=float),cacheR:wp.array(dtype=float),cachev:wp.array(dtype=float),cachew:wp.array(dtype=float),outp:wp.array(dtype=float),outR:wp.array(dtype=float),outv:wp.array(dtype=float),outw:wp.array(dtype=float),tail_start:int):
 row=wp.tid();f=ids[row]
 if f<wp.int64(tail_start) and f%wp.int64(65536)==wp.int64(65535):
  slot=wp.int32(f//wp.int64(65536))
  for j in range(42):
   outp[row*42+j]=cachep[slot*42+j];outv[row*42+j]=cachev[slot*42+j];outw[row*42+j]=cachew[slot*42+j]
  for j in range(126):outR[row*126+j]=cacheR[slot*126+j]

class NativeMmaPrepared:
 """Own all captured pointers; return fresh copies for asynchronous consumers."""
 def __init__(self,owner,n):
  self.owner=owner;self.n=n;b=len(owner.tracked);device=owner.root_p_tensor.device
  self.ids=torch.zeros(n,dtype=torch.int64,device=device)
  from .workspace_liveness import plan_workspace_slots
  self.workspace_plan=plan_workspace_slots(owner.kin.parent)
  # Slots own storage for the graph lifetime. Node lists are pointer views;
  # no parent/output pair shares a slot within one state_step launch.
  self.slot_buffers=tuple([torch.empty((n,)+shape,device=device) for _ in range(self.workspace_plan.slot_count)] for shape in ((3,),(3,3),(3,),(3,)))
  self.nodes=tuple([slots[self.workspace_plan.node_slots[i]] for i in range(owner.kin.num_bodies)] for slots in self.slot_buffers)
  P,R,V,W=self.nodes
  self.targets=tuple(torch.empty((n,b)+shape,device=device) for shape in ((3,),(3,3),(3,),(3,)))
  outp,outR,outv,outw=self.targets;wpids=wp.from_torch(self.ids)
  self.commands=[]
  self.commands.append(wp.launch(gather_roots,dim=n*9,inputs=[wpids,*[wp.from_torch(v.reshape(-1)) for v in (owner.root_p_tensor,owner.root_R_tensor,owner.root_v_tensor,owner.root_w_tensor)],*[wp.from_torch(v.reshape(-1)) for v in (P[0],R[0],V[0],W[0])],*[wp.from_torch(v.reshape(-1)) for v in self.targets],b,owner.tracked.get(0,-1)],device=str(device),record_cmd=True))
  for i in range(1,owner.kin.num_bodies):
   par=owner.kin.parent[i]
   self.commands.append(wp.launch(state_step,dim=((n*3+15)//16)*32,
    inputs=[wp.from_torch(R[par].reshape(-1)),wp.from_torch(P[par].reshape(-1)),wp.from_torch(V[par].reshape(-1)),wp.from_torch(W[par].reshape(-1)),owner.q_wp,owner.qd_wp,wpids,owner.axes_wp[i],owner.off_R_wp[i],owner.off_p_wp[i],wp.from_torch(R[i].reshape(-1)),wp.from_torch(P[i].reshape(-1)),wp.from_torch(V[i].reshape(-1)),wp.from_torch(W[i].reshape(-1)),wp.from_torch(outR.reshape(-1)),wp.from_torch(outp.reshape(-1)),wp.from_torch(outv.reshape(-1)),wp.from_torch(outw.reshape(-1)),n,owner.kin.joint_idx[i],owner.tracked.get(i,-1),b,owner.rounding_mode],device=str(device),block_dim=128,record_cmd=True))
  self.commands.append(wp.launch(restore_special,dim=n,inputs=[wpids,*[wp.from_torch(v.reshape(-1)) for v in owner.special_targets],*[wp.from_torch(v.reshape(-1)) for v in self.targets],(owner.num_frames//65536)*65536],device=str(device),record_cmd=True))
  self.capture_torch_stream=torch.cuda.Stream(device=device)
  self.capture_wp_stream=wp.stream_from_torch(self.capture_torch_stream)
  self.capture_torch_stream.wait_stream(torch.cuda.current_stream(device))
  for command in self.commands:command.launch(stream=self.capture_wp_stream)
  self.capture_torch_stream.synchronize()
  with wp.ScopedCapture(stream=self.capture_wp_stream,force_module_load=False) as capture:
   for command in self.commands:command.launch(stream=self.capture_wp_stream)
  self.graph=capture.graph

 def run(self,ids):
  self.ids.copy_(ids)
  stream = wp.stream_from_torch(torch.cuda.current_stream(ids.device))
  if torch.cuda.is_current_stream_capturing():
   # Record the same prebuilt kernels directly into the outer transition graph.
   for command in self.commands:
    command.launch(stream=stream)
  else:
   wp.capture_launch(self.graph, stream=stream)
  # JAX may borrow every result after the next preparation begins. Never
  # expose the mutable graph outputs through DLPack.
  return tuple(value.clone() for value in self.targets)
