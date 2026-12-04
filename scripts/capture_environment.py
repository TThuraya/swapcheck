"""Write registry/environments.json: hardware and package versions for this machine."""
import json, platform, subprocess, sys, datetime
import torch, transformers, numpy, PIL, cv2, sklearn, matplotlib

def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()

env = {
    "captured_at": datetime.datetime.now().isoformat(timespec="seconds"),
    "machine": {"cpu": sh("sysctl -n machdep.cpu.brand_string"),
                "ram_gb": int(sh("sysctl -n hw.memsize")) / 2**30,
                "os": platform.platform()},
    "python": sys.version.split()[0],
    "packages": {"torch": torch.__version__, "transformers": transformers.__version__,
                 "numpy": numpy.__version__, "pillow": PIL.__version__, "opencv": cv2.__version__,
                 "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__},
    "accelerator": {"mps_available": torch.backends.mps.is_available()},
}
json.dump({"environments": {"m1max-local": env}}, open("registry/environments.json", "w"), indent=2)
print(json.dumps(env, indent=2))
