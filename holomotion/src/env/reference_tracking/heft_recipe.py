"""HEFT G1 finetune recipe at Axellwppr/motion_tracking 731c3c41, without contact terms."""
RECIPE = "heft_finetune_no_contact"
# The first three are the parents of the fixed markers in the released g1.xml.
PARENTS = ("torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link")
BODIES = PARENTS + tuple(side+"_"+part+"_link" for side in ("left","right")
                         for part in ("wrist_roll","shoulder_yaw","hip_yaw","knee","ankle_roll"))
HISTORY = 50
KILL_FRAMES = 5


def norm(xp, vector):
    sq = (vector**2).sum(-1)
    return xp.where(sq > 0, xp.sqrt(xp.clip(sq, 1e-24, None)), 0.)


def apply(rotation, vector):
    return (rotation @ vector[..., None])[..., 0]


def markers(xp, bodies):
    p, r, v, w = bodies
    # head_mimic, left_hand_mimic and right_hand_mimic are fixed, identity-rotation links.
    shift = xp.stack((.01*r[...,0,:,0]+.41*r[...,0,:,2],
                      .116*r[...,1,:,0], .116*r[...,2,:,0]), -2)
    def append(virtual, remaining):
        return xp.concatenate((virtual, remaining), -2)
    a = w[..., :3, :]
    cross = xp.stack((a[...,1]*shift[...,2]-a[...,2]*shift[...,1],
                      a[...,2]*shift[...,0]-a[...,0]*shift[...,2],
                      a[...,0]*shift[...,1]-a[...,1]*shift[...,0]), -1)
    return append(p[...,:3,:]+shift,p[...,3:,:]), r, append(v[...,:3,:]+cross,v[...,3:,:]), w


def objective(xp, angle, state, bodies, ref, targets, action, prev, lo, hi, xy_offset,
              torque, effort, velocity):
    p,r,v,w,q,qd = state
    rp,rr,rv,rw,rq,rqd = ref
    bp,br,bv,bw = markers(xp,bodies)
    tp,tr,tv,tw = markers(xp,targets)
    inv, rinv = r.swapaxes(-1,-2), rr.swapaxes(-1,-2)
    def angular(a,b):
        error = angle(xp,a,b)
        return xp.where(error>0, xp.sqrt(xp.clip(error,1e-24,None)),0.)
    delta = p-rp
    e_root = norm(xp,xp.concatenate((delta[...,:2]-xy_offset,delta[...,2:]),-1))
    track = .5*xp.exp(-e_root/.3) + .5*xp.exp(-angular(r,rr)/.4)
    for actual,target,std in ((v,rv,1.),(w,rw,3.)):
        track = track + xp.exp(-norm(xp,apply(inv,actual)-apply(rinv,target))/std)
    def local_error(a,b,root_a,root_b):
        return norm(xp,apply(inv[...,None,:,:],a-root_a[...,None,:])
                    -apply(rinv[...,None,:,:],b-root_b[...,None,:])).mean(-1)
    e_pos = local_error(bp,tp,p,rp)
    e_ori = angular(inv[...,None,:,:]@br,rinv[...,None,:,:]@tr).mean(-1)
    track = (track + 2*xp.exp(-e_pos/.3) + 2*xp.exp(-e_ori/.4)
             + xp.exp(-local_error(bv,tv,v,rv)) + xp.exp(-local_error(bw,tw,w,rw)/3.)
             + xp.exp(-abs(q-rq).mean(-1)/.5) + .5*xp.exp(-abs(qd-rqd).mean(-1)/3.))
    rate = ((action-prev)**2).sum(-1)
    limit = (xp.clip(q-hi,0.,None)+xp.clip(lo-q,0.,None)).sum(-1)
    excess = xp.clip(abs(torque)/(.75*effort)-1,0.,None).sum(-1)
    reward = .02*(track+3 - .0005*(velocity**2).sum(-1) - .1*rate - 10*limit - .01*excess)
    z = [p[...,2]]
    rz = [rp[...,2]]
    for i in (0,1,2,BODIES.index("left_ankle_roll_link"),BODIES.index("right_ankle_roll_link")):
        z.append(bp[...,i,2])
        rz.append(tp[...,i,2])
    diff = xp.stack(z,-1)-xp.stack(rz,-1)
    relax = xp.clip(xp.amin(xp.stack(rz,-1),-1)-.1,0.,.2)
    height = xp.maximum(xp.amax(diff,-1)/.35, xp.amax(-diff,-1)/(.25+relax))
    gravity = norm(xp,r[...,2,:]-rr[...,2,:])
    return reward, dict(track=.02*track, e_body_pos=e_pos,e_body_ori=e_ori,e_root_pos=e_root,
                        action_rate=rate,joint_limit=limit,heft_height=height,heft_gravity=gravity)
