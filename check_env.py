import importlib
import os
import sys

MODS = [
    "torch", "torchvision", "transformers", "deepspeed", "numpy", "h5py",
    "hydra", "omegaconf", "einops", "PIL", "imageio", "cv2",
    "diffusers", "swanlab", "wandb", "accelerate", "flash_attn",
]
print("=== env check on", os.uname().nodename, "===")
print("python:", sys.version.split()[0])
print("exec  :", sys.executable)

for m in MODS:
    try:
        mod = importlib.import_module(m)
        ver = getattr(mod, "__version__", "?")
        print("OK   %-14s %s" % (m, ver))
    except Exception as e:  # noqa: BLE001
        print("FAIL %-14s %s: %s" % (m, type(e).__name__, e))

print("--- openwam ---")
try:
    import openwam
    print("OK   openwam ->", openwam.__file__)
except Exception as e:  # noqa: BLE001
    print("FAIL openwam: %s: %s" % (type(e).__name__, e))

print("--- openwam.model ---")
try:
    import openwam.model  # noqa: F401
    print("OK   openwam.model")
except Exception as e:  # noqa: BLE001
    print("FAIL openwam.model: %s: %s" % (type(e).__name__, e))

print("--- openwam.model.architectures.dual_system.depth_group ---")
try:
    import openwam.model.architectures.dual_system.depth_group  # noqa: F401
    print("OK   depth_group")
except Exception as e:  # noqa: BLE001
    print("FAIL depth_group: %s: %s" % (type(e).__name__, e))
