"""Render policy states only, tracking the horizontal path with a smoothed camera."""
import sys
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.ndimage import gaussian_filter1d
from PIL import Image

OUT = Path('tmp/showcase')
SHOTS = [
    ('sprint1_subject4','sprint',199.0, 256,2.66),
    ('jumps1_subject1','jump',221.8, 98,2.69),
    ('dance1_subject1','dance',103.8, 60,2.8),
    ('fight1_subject2','fight',220.6, 213,2.78),
    ('dance1_subject2','dance2',68.6, 195,2.67),
    ('fightAndSports1_subject4','kick',27.0, 126,2.8),
]


def scene():
    base = Path('xmimic/assets/g1')
    xml = (base/'scene.xml').read_text().replace('meshdir="assets"', f'meshdir="{base}/assets"')
    xml = xml.replace('8192','2048').replace('0.2 0.3 0.4','0.57 0.67 0.74')
    xml = xml.replace('0.1 0.2 0.3','0.56 0.66 0.73').replace('0.8 0.8 0.8','0.39 0.50 0.58')
    xml = xml.replace('reflectance="0.2"','reflectance="0" specular="0"')
    xml = xml.replace('0.2 0.2 0.2 1','0.10 0.14 0.19 1')
    xml = xml.replace('dir="0 0 -1" type="directional"', 'dir="0 0 -1" type="directional" diffuse="0.50 0.50 0.50"')
    xml = xml.replace('ambient="0.3 0.3 0.3" diffuse="0.6 0.6 0.6"', 'ambient="0.45 0.45 0.45" diffuse="0.37 0.37 0.37"')
    sky = '<texture type="skybox" builtin="flat" rgb1="0.77 0.82 0.87" rgb2="0.77 0.82 0.87" width="256" height="1536"/>'
    return mj.MjModel.from_xml_string(xml.replace('<asset>', '<asset>'+sky))


def render(model, renderer, shot, preview):
    name, label, start, angle, dist = shot
    with np.load(OUT/f'{name}.npz') as z:
        q = z['qpos']
        assert q.shape == (251,36) and np.isfinite(q).all() and z['alive'].all()
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = angle, -25, dist
    q[:,:2] -= q[130,:2].copy()
    model.stat.extent = 7.0
    model.vis.map.shadowclip = 2.0
    model.vis.map.shadowscale = 1.2
    path = gaussian_filter1d(q[:,:2], 9, axis=0, mode='nearest')
    frames = []
    for i in range(0,100,10 if preview else 1):
        idx = 30+2*i
        data.qpos[:] = q[idx]
        model.light_pos[0] = [*path[idx], 4.]
        mj.mj_forward(model,data)
        cam.lookat[:] = [*path[idx],.73]
        renderer.update_scene(data,camera=cam)
        im = Image.fromarray(renderer.render()).resize((480,320),Image.Resampling.LANCZOS)
        frames.append(im)
    if preview:
        return frames
    samples = Image.new('RGB',(480,320*10))
    for k in range(10):
        samples.paste(frames[k*10],(0,320*k))
    palette = samples.quantize(colors=128)
    gif = [f.quantize(palette=palette,dither=Image.Dither.NONE) for f in frames]
    gif[0].save(OUT/f'{label}.gif',save_all=True,append_images=gif[1:],duration=40,loop=0)
    print(label,flush=True)


if __name__=='__main__':
    if '--list' in sys.argv:
        for clip, _, start, *_ in SHOTS:
            print(clip, start)
        sys.exit(0)
    preview = '--preview' in sys.argv
    model = scene()
    sheet = Image.new('RGB',(1500,len(SHOTS)*102))
    with mj.Renderer(model,height=640,width=960) as renderer:
        for j, shot in enumerate(SHOTS):
            frames = render(model,renderer,shot,preview)
            if preview:
                for i,im in enumerate(frames):
                    sheet.paste(im.resize((150,100)),(150*i,102*j))
    if preview:
        sheet.save(OUT/'preview.jpg',quality=94)
