"""Build one training env with all randomisation off; save scene, joint/action/obs settings and a short reference run."""
import os,sys,json,math,numpy as np,torch,mujoco,pickle
import mjlab.tasks, microdog.tasks
CUTE=("bow","waddle","realduck")  # run with MICRODOG_CUTE=bow, waddle or realduck
from mjlab.envs import ManagerBasedRlEnv
which,ck,steps=sys.argv[1],sys.argv[2],int(sys.argv[3]); D="cpu"
if which=="skate": from microdog.tasks.skate import microdog_skate_env_cfg as mk
if which=="run": from microdog.tasks.run import microdog_run_env_cfg as mk
if which in CUTE: from microdog.tasks.cute import microdog_cute_env_cfg as mk
cfg=mk(play=True); cfg.scene.num_envs=1; cfg.episode_length_s=1e6
print("events",list(cfg.events)); cfg.observations["actor"].enable_corruption=False
keep=("expand_bam_friction_fields","reset_action_history","reset_base","reset_robot_joints","reset_scene_to_default","wheel_friction")
for k in list(cfg.events):
    if k not in keep: cfg.events.pop(k)
if "wheel_friction" in cfg.events: cfg.events["wheel_friction"].params["ranges"]=(.001,.001)
for ac in cfg.scene.entities["robot"].articulation.actuators: ac.vin_range=(7.35,7.35); ac.vin_drop_gain_range=(.1,.1); ac.delay_min_lag=ac.delay_max_lag=4
for k,g in cfg.observations["actor"].terms.items():
    print(k,getattr(g.func,"__name__",g.func),g.params,g.delay_max_lag,g.history_length)
    if k in("base_ang_vel","projected_gravity"): g.params={"max_angle_deg":0.0}; g.delay_max_lag=0
cfg.terminations={k:v for k,v in cfg.terminations.items() if k=="time_out"}
env=ManagerBasedRlEnv(cfg,device=D); r=env.scene["robot"]; m=env.sim.mj_model; t=env.action_manager.get_term("joint_pos")
open(f"/tmp/exp_{which}.xml","w").write(env.scene.spec.to_xml()); mujoco.mj_saveModel(m,f"/tmp/exp_{which}.mjb")
sd=torch.load(ck,map_location=D,weights_only=False)["actor_state_dict"]; mean,std=sd["obs_normalizer._mean"],sd["obs_normalizer._std"]
L=[(sd[f"mlp.{i}.weight"],sd[f"mlp.{i}.bias"]) for i in (0,2,4,6)]
def pol(o):
    x=(o-mean)/(std+1e-2)
    for j,(w,b) in enumerate(L):
        x=x@w.T+b
        if j<3: x=torch.nn.functional.elu(x)
    return x
l=lambda x:np.asarray(x).astype(float).round(6).tolist()
clip=getattr(t,"_clip",None)
info=dict(joints=list(r.joint_names),default=l(r.data.default_joint_pos[0]),root=l(r.data.default_root_state[0]),targets=list(t._target_names),scale=l(torch.as_tensor(t._scale).expand(1,len(t._target_names))[0]),offset=l(torch.as_tensor(t._offset).expand(1,len(t._target_names))[0]),
 clip=None if clip is None else l(clip[0]),soft=l(r.data.soft_joint_pos_limits[0]),terms=env.observation_manager.active_terms["actor"],dims=[list(x) for x in env.observation_manager.group_obs_term_dim["actor"]],nin=int(mean.shape[-1]),opt={k:float(getattr(m.opt,k)) for k in("timestep","impratio","iterations","ls_iterations","integrator","cone")},decim=cfg.decimation)
if which in CUTE:
    c=env.command_manager.get_term("cute"); from mjlab.utils.lab_api.math import quat_apply_inverse,yaw_quat
    info["clip_table"]=dict(J=l(c.J),G=l(c.G),V=l(torch.cat([quat_apply_inverse(yaw_quat(c.R),c.PV)[:,:2],c.YV[:,None]],1)),P=l(c.P))
json.dump(info,open(f"/tmp/exp_{which}.json","w")); print({k:v for k,v in info.items() if k!="clip_table"},flush=True)
obs,_=env.reset(); R=[]
for k in range(steps):
    cm={"skate":(.7,0,.3 if k>25 else 0),"run":(1.0,0,0),"bow":(0,0,0),"waddle":(0,0,0),"realduck":(0,0,0)}[which]
    tw=env.command_manager.get_term("twist"); tw.vel_command_b[:]=torch.tensor([cm]); tw.is_standing_env[:]=False; env.command_manager.get_term("head_pose").command[:]=0
    o=obs["actor"]
    with torch.no_grad(): a=pol(o)
    row=dict(qpos=l(env.sim.data.qpos[0]),qvel=l(env.sim.data.qvel[0]),obs=l(o[0]),act=l(a[0]),cmd=list(cm),frame=int(env.command_manager.get_term("cute").frame[0]) if which in CUTE else 0)
    obs,*_=env.step(a); row["tgt"]=l(t._processed_actions[0]); R.append(row)
    if k%10==0: print(k,row["qpos"][:3],flush=True)
    json.dump(R,open(f"/tmp/ref_{which}.json","w"))
os._exit(0)
