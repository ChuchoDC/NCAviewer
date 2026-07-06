"""Inspecciona un modelo .pth y muestra su estructura."""
import sys, torch, numpy as np

path = "models/modelo.pth"
data = torch.load(path, map_location="cpu", weights_only=False)

print("Tipo raíz:", type(data).__name__)

if isinstance(data, dict):
    print(f"\nKeys del dict ({len(data)}):")
    for k, v in data.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: Tensor shape={list(v.shape)}, dtype={v.dtype}")
        elif isinstance(v, np.ndarray):
            print(f"  {k}: ndarray shape={v.shape}, dtype={v.dtype}")
        elif hasattr(v, 'state_dict'):
            sd = v.state_dict()
            print(f"  {k}: {type(v).__name__} con {len(sd)} parámetros")
            for sk, sv in list(sd.items())[:5]:
                print(f"    {sk}: {list(sv.shape)}")
            if len(sd) > 5:
                print(f"    ... y {len(sd)-5} más")
        else:
            print(f"  {k}: {type(v).__name__} = {v}")

elif hasattr(data, 'state_dict'):
    print(f"\nModelo: {type(data).__name__}")
    sd = data.state_dict()
    print(f"Parámetros ({len(sd)}):")
    for k, v in sd.items():
        print(f"  {k}: {list(v.shape)}")

elif isinstance(data, torch.Tensor):
    print(f"Tensor puro: shape={list(data.shape)}, dtype={data.dtype}")

try:
    print(f"\nCuda disponible: {torch.cuda.is_available()}")
except:
    pass
