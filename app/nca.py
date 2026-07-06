import sys
import torch
import numpy as np


# ── Arquitectura del modelo ─────────────────────────────

class SEBlock3D(torch.nn.Module):

    def __init__(self, channels, reduction=4):
        super().__init__()
        self.pool = torch.nn.AdaptiveAvgPool3d(1)
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(channels, channels // reduction, bias=False),
            torch.nn.ReLU(),
            torch.nn.Linear(channels // reduction, channels, bias=False),
            torch.nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, *spatial = x.shape
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1, 1)
        return x * y


class NCA3D(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.hidden_channels = 8
        self.fire_rate = 0.5
        self.step_size = 0.5

        self.perception = torch.nn.Sequential(
            torch.nn.Conv3d(8, 8, 3, padding=1, bias=False),
            torch.nn.ReLU(),
            torch.nn.Conv3d(8, 24, 3, padding=1, bias=False),
        )
        self.se = SEBlock3D(24)
        self.update = torch.nn.Sequential(
            torch.nn.Conv3d(24, 32, 1, bias=True),
            torch.nn.GELU(),
            torch.nn.Conv3d(32, 32, 1, bias=True),
            torch.nn.GELU(),
            torch.nn.Conv3d(32, 8, 1, bias=True),
        )
        self.decoder = torch.nn.Sequential(
            torch.nn.Conv3d(8, 4, 1, bias=True),
            torch.nn.GELU(),
            torch.nn.Conv3d(4, 1, 1, bias=True),
        )

    def forward(self, state):
        feats = self.perception(state)
        feats = self.se(feats)
        delta = self.update(feats)
        mask = (torch.rand_like(delta) < self.fire_rate).float()
        return state + self.step_size * mask * delta


class NCAEngine:

    def __init__(self, model_path="models/modelo.pth"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._load(model_path)

    def _load(self, path):
        sys.modules["__main__"].NCA3D = NCA3D
        sys.modules["__main__"].SEBlock3D = SEBlock3D
        model = torch.load(path, map_location=self.device, weights_only=False)
        model.eval()
        return model

    def init_state(self, volume):
        vol = torch.as_tensor(volume, dtype=torch.float32, device=self.device)
        b, c = 1, self.model.hidden_channels
        state = torch.zeros(b, c, *vol.shape, device=self.device)
        state[:, 0:1] = vol
        return state

    @torch.no_grad()
    def step(self, state):
        return self.model(state)

    @torch.no_grad()
    def run(self, volume, steps=64):
        state = self.init_state(volume)
        history = [self._decode(state)]
        for _ in range(steps):
            state = self.model(state)
            history.append(self._decode(state))
        return np.stack(history)

    def _decode(self, state):
        alive = self.model.decoder(state)[0, 0].detach().cpu().numpy()
        return (alive > 0.5).astype(np.uint8)

    @torch.no_grad()
    def reconstruct(self, volume, steps=64):
        state = self.init_state(volume)
        for _ in range(steps):
            state = self.model(state)
        return self._decode(state)

    @torch.no_grad()
    def reconstruct_masked(self, volume, original, steps=64):
        state = self.init_state(volume)
        orig_state = self.init_state(original)

        if np.issubdtype(original.dtype, np.floating):
            mask = np.abs(volume.astype(np.float32) - original.astype(np.float32)) > 1e-6
        else:
            mask = volume != original

        mask_t = torch.as_tensor(mask, dtype=torch.float32, device=self.device)
        mask_bc = mask_t[None, None, :, :, :]

        for _ in range(steps):
            state = self.model(state)
            state = state * mask_bc + orig_state * (1 - mask_bc)

        return self._decode(state)
