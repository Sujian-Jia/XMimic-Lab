from PIL import Image,ImageDraw,ImageFont
import mujoco as mj,numpy as np,os
from pathlib import Path
xml=Path('xmimic/assets/g1/scene.xml').read_text().replace('meshdir="assets"','meshdir="xmimic/assets/g1/assets"').replace('8192','2048').replace('0.2 0.3 0.4','0.075 0.126 0.18').replace('0.1 0.2 0.3','0.071 0.115 0.16').replace('0.8 0.8 0.8','0.15 0.26 0.34').replace('reflectance="0.2"','reflectance="0.04"').replace('0.7 0.7 0.7 1','0.77 0.82 0.86 1')
xml=xml.replace('<asset>', '<asset><texture type="skybox" builtin="gradient" rgb1="0.035 0.078 0.12" rgb2="0.09 0.14 0.195" width="256" height="1536"/>')
model=mj.MjModel.from_xml_string(xml)
data=mj.MjData(model)
camera=mj.MjvCamera()
camera.distance=2.05
camera.elevation=-16
camera.lookat[:]=[0,0,.685]
ref=np.loadtxt('tmp/synthetic/reach.csv',delimiter=',')
real=np.load('tmp/reach.npz')['qpos']
def font(size,bold=False):
 return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',size)
teal='#51ead1'
frames=[]
with mj.Renderer(model,height=440,width=480) as renderer:
 for i in range(75):
  canvas=Image.new('RGB',(960,510),'#0b1421')
  draw=ImageDraw.Draw(canvas)
  for j in range(2):
   t=3+i/25
   u=t*30
   r=ref[int(u)]*(1-u%1)+ref[int(u)+1]*(u%1)
   data.qpos[:]=real[round(t*50)] if j else np.r_[r[:3],1.,0.,0.,0.,r[7:]]
   mj.mj_forward(model,data)
   camera.azimuth=150+12*np.sin(i*2*np.pi/75)
   renderer.update_scene(data,camera=camera)
   panel=Image.fromarray(renderer.render())
   canvas.paste(panel,(480*j,48))
   x=480*j+18
   draw.text((x,14),['01   /   REFERENCE','02   /   POLICY'][j],font=font(16,True),fill=[(186,204,220),teal][j])
   draw.text((x+440,16),['SYNTHETIC','ITER 600'][j],font=font(13,True),anchor='rt',fill='#a0b3c5')
  draw.line((480,0,480,489),fill='#354453',width=2)
  draw.rectangle((18,497,941,500),fill='#304454')
  draw.rectangle((18,497,18+int(923*i/74),500),fill=teal)
  frames.append(canvas.quantize(colors=96,method=Image.Quantize.MEDIANCUT,dither=Image.Dither.NONE))
frames[0].save('tmp/tracking.gif',save_all=True,append_images=frames[1:],duration=40,loop=0,optimize=True)
