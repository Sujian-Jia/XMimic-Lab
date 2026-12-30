import jax, jax.numpy as j, os, sys, ctypes, importlib.metadata as md
from pathlib import Path
from xmimic import ffi_kernels as f
r=Path(os.environ["R"])
print(sys.executable,sys.version,jax.__file__,jax.__version__,jax.devices(),os.getenv('XLA_PYTHON_CLIENT_PREALLOCATE'))
assert jax.__version__=='0.7.2' and jax.default_backend()=='gpu'
if sys.version_info.minor==12:
    import nablaengine
    print(nablaengine.__file__,md.version('nablaengine'))
    assert md.version('nablaengine')=='1.0.5'
for path in sys.path:
    assert not path or Path(path).resolve().is_relative_to(r),path
x=j.ones((32,32))
print((x@x).block_until_ready()[0,0])
assert float((x@x)[0,0])==32
for lib in ['libxmk','libxmf','libxmdev']:
    print(ctypes.CDLL(str(Path('native/bin',lib+'.so').resolve())))
assert f.available(),f.why_not()
y=jax.jit(f.bias_elu_fwd)(x.astype(j.bfloat16),j.ones(32)).block_until_ready()
assert bool((y==2).all())
print('FFI',f.why_not(),y[0,0])
