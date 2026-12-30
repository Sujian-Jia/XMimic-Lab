import mujoco as m,numpy as np
model=m.MjModel.from_xml_path('xmimic/assets/g1/scene.xml')
d=m.MjData(model)
rows=[]
for i in range(201):
 t=i/30
 s=np.sin(np.pi*t/3)**2
 d.qpos[:]=model.key_qpos[0]
 a=d.qpos[7:]
 k=.28+1.02*s
 for j in [0,6]:
  a[j:j+6]=[-.54*k,0,0,k,-.46*k,0]
 a[12:15]=[.38*np.sin(2*np.pi*t/3)*s,0,.14*s]
 for j,sign in [(15,1),(22,-1)]:
  a[j:j+4]=[.12-1.42*s,sign*(.19+.28*s),0,.88-.99*s]
 m.mj_forward(model,d)
 foot=d.body('robot/left_ankle_roll_link').xpos
 d.qpos[0]-=foot[0]
 d.qpos[2]+=.035-foot[2]
 rows.append(np.r_[d.qpos[:3],0,0,0,1,a])
np.savetxt('tmp/synthetic/reach.csv',rows,delimiter=',')
