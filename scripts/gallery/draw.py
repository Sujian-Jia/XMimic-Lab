"""Render time-aligned reference / actual pose pairs from the last three seconds."""
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from motions import NAMES, OUT

ANGLES = dict(stride=117, step=147, punch=128, sway=176, press=153, bow=120)


def scene():
    base = Path('xmimic/assets/g1')
    xml = (base/'scene.xml').read_text().replace('meshdir="assets"', f'meshdir="{base}/assets"')
    xml = xml.replace('8192','2048').replace('0.2 0.3 0.4','0.075 0.126 0.18')
    xml = xml.replace('0.1 0.2 0.3','0.071 0.115 0.16').replace('0.8 0.8 0.8','0.15 0.26 0.34')
    xml = xml.replace('reflectance="0.2"','reflectance="0.04"')
    sky = '<texture type="skybox" builtin="gradient" rgb1="0.035 0.078 0.12" rgb2="0.09 0.14 0.195" width="256" height="1536"/>'
    return mj.MjModel.from_xml_string(xml.replace('<asset>', '<asset>'+sky))


def draw(name, model, renderer):
    ref = np.loadtxt(OUT/'refs'/f'{name}.csv', delimiter=',')
    with np.load(OUT/f'{name}.npz') as z:
        real = z['qpos']
        assert real.shape == (301, 36) and np.isfinite(real).all() and z['alive'].all()
    d = mj.MjData(model)
    camera = mj.MjvCamera()
    camera.azimuth, camera.elevation = ANGLES[name], -13
    camera.distance = 2.45 if name in ('press','sway') else 2.08
    label = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 15)
    frames = []
    for i in range(75):
        idx = 150+2*i
        u = idx*30/50
        a = u-int(u)
        target = (1-a)*ref[int(u)] + a*ref[int(u)+1]
        im = Image.new('RGB', (600,334), '#0b1421')
        pen = ImageDraw.Draw(im)
        for side, q in enumerate([np.r_[target[:3],1.,0.,0.,0.,target[7:]], real[idx]]):
            d.qpos[:] = q
            mj.mj_forward(model,d)
            camera.lookat[:] = [q[0] if name=='stride' else 0, 0, .81 if name=='press' else .68]
            if name=='step':
                camera.lookat[:2] = real[150:,:2].mean(axis=0) if side else 0
            renderer.update_scene(d,camera=camera)
            panel = Image.fromarray(renderer.render()).resize((300,288),Image.Resampling.LANCZOS)
            im.paste(panel,(300*side,34))
            pen.text((150+300*side,17), ['REFERENCE','POLICY   /   600'][side],
                     font=label,anchor='mm',fill=['#cadaec','#51ead1'][side])
        pen.line((299,0,299,321),fill='#384b60',width=2)
        pen.rectangle((10,326,589,328),fill='#304454')
        pen.rectangle((10,326,10+int(579*i/74),328),fill='#51ead1')
        frames.append(im)
    palette = Image.new('RGB',(600,334*6))
    for i in range(6):
        palette.paste(frames[12*i],(0,334*i))
    palette = palette.quantize(colors=128)
    gif = [f.quantize(palette=palette,dither=Image.Dither.NONE) for f in frames]
    gif[0].save(OUT/f'{name}.gif',save_all=True,append_images=gif[1:],duration=40,loop=0)
    print(name,flush=True)


if __name__ == '__main__':
    model = scene()
    with mj.Renderer(model,height=576,width=600) as renderer:
        for name in sys.argv[1:] or NAMES:
            draw(name,model,renderer)
