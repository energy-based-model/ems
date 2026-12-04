"""Time-independent PointMaze chunk energy and its EqM objective."""
import torch
from torch import nn

HORIZON = 160
OVERLAP = 56
COND_DIM = 2 * 256 + 2 * 32


class Mish(nn.Module):
    def forward(self, x):
        # EqM needs double backward. Native Mish can overflow there for large positive inputs.
        return x * nn.functional.softplus(x).tanh()


def conv_block(inputs, outputs, kernel=5):
    return nn.Sequential(nn.Conv1d(inputs, outputs, kernel, padding=kernel // 2),
                         nn.GroupNorm(8, outputs), Mish())


class ResidualBlock(nn.Module):
    def __init__(self, inputs, outputs, conditioned=False, dropout=0.0):
        super().__init__()
        self.dropout = dropout
        self.first = conv_block(inputs, outputs)
        self.second = conv_block(outputs, outputs)
        self.skip = nn.Identity() if inputs == outputs else nn.Conv1d(inputs, outputs, 1)
        if conditioned:
            self.cond = nn.Sequential(nn.Linear(COND_DIM, 2 * COND_DIM), Mish(),
                                      nn.Linear(2 * COND_DIM, outputs))

    def forward(self, x, condition=None):
        hidden = self.first(x)
        if condition is not None:
            hidden = hidden + self.cond(condition).unsqueeze(-1)
        if self.training and self.dropout:
            hidden = nn.functional.dropout1d(hidden, p=self.dropout)
        return self.skip(x) + self.second(hidden)


def encoder_stages(widths, conditioned=False, dropout=0.0):
    stages = nn.ModuleList()
    for index, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
        down = (nn.Conv1d(outputs, outputs, 3, stride=2, padding=1)
                if index < len(widths) - 2 else nn.Identity())
        stages.append(nn.ModuleList([ResidualBlock(inputs, outputs, conditioned, dropout),
                                     ResidualBlock(outputs, outputs, conditioned, dropout), down]))
    return stages


class OverlapEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stages = encoder_stages([2, 32, 64, 96, 128])
        self.middle = nn.Sequential(ResidualBlock(128, 128), ResidualBlock(128, 128),
                                    conv_block(128, 128, 3), nn.Conv1d(128, 128, 1))
        self.readout = nn.Sequential(nn.Linear(OVERLAP // 8 * 128, 1280), Mish(),
                                     nn.Linear(1280, 512), Mish(), nn.Linear(512, 256))

    def forward(self, overlap):
        x = overlap.transpose(1, 2)
        for first, second, down in self.stages:
            x = down(second(first(x)))
        return self.readout(self.middle(x).transpose(1, 2).flatten(1))


class ChunkEnergy(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.left = OverlapEncoder()
        self.right = OverlapEncoder()
        widths = [2, 128, 256, 512, 1024]
        self.downs = encoder_stages(widths, conditioned=True, dropout=dropout)
        self.middle = nn.ModuleList([ResidualBlock(1024, 1024, True, dropout) for _ in range(2)])
        self.ups = nn.ModuleList()
        for narrow, wide in reversed(list(zip(widths[1:-1], widths[2:]))):
            self.ups.append(nn.ModuleList([
                ResidualBlock(2 * wide, narrow, True, dropout), ResidualBlock(narrow, narrow, True, dropout),
                nn.ConvTranspose1d(narrow, narrow, 4, stride=2, padding=1)]))
        self.head = nn.Sequential(conv_block(128, 128), nn.Conv1d(128, 2, 1))

    def condition(self, pins, left=None, right=None, use_overlap=None):
        """Two distinct overlap embeddings followed by the two inpainting tokens."""
        features = []
        for side, (encoder, context) in enumerate(((self.left, left), (self.right, right))):
            if context is None:
                emb = self.head[-1].weight.new_zeros((len(pins), 256))
            else:
                emb = encoder(context)
                if use_overlap is not None:
                    emb = emb * use_overlap[:, side:side+1]
            features.append(emb)
        tokens = pins.to(features[0].dtype).repeat_interleave(32, dim=1)
        return torch.cat([*features, tokens], dim=1)

    def forward(self, chunk, condition):
        x = chunk.transpose(1, 2)
        skips = []
        for first, second, down in self.downs:
            x = second(first(x, condition), condition)
            skips.append(x)
            x = down(x)
        for block in self.middle:
            x = block(x, condition)
        for first, second, up in self.ups:
            x = torch.cat((x, skips.pop()), dim=1)
            x = up(second(first(x, condition), condition))
        return 0.5 * self.head(x).square().sum(dim=(1, 2))


def eqm_loss(model, clean, target_scale):
    gamma = torch.rand_like(clean[:, :1, :1])
    noise = torch.randn_like(clean)
    noisy = torch.lerp(noise, clean, gamma)
    target = target_scale * (1 - gamma) * (noise - clean)

    # Draw the three mutually exclusive modes independently for each endpoint.
    mode = torch.rand((len(clean), 2), device=clean.device)
    pins = mode < 0.4
    use_overlap = (mode >= 0.4) & (mode < 0.8)
    noisy[:, (0, -1)] = torch.where(pins[..., None], clean[:, (0, -1)], noisy[:, (0, -1)])
    left, right = clean[:, :OVERLAP], clean[:, -OVERLAP:]
    # Neighbors share the chunk's corruption level, with fresh noise for each side.
    condition = model.condition(pins, torch.lerp(torch.randn_like(left), left, gamma),
                                torch.lerp(torch.randn_like(right), right, gamma), use_overlap)
    noisy.requires_grad_()
    grad, = torch.autograd.grad(model(noisy, condition).sum(), noisy, create_graph=True)
    error = (grad - target).square()
    weights = torch.ones_like(clean[:, :, :1])
    weights[:, (0, -1), 0] = (~pins).to(clean.dtype)
    return (weights * error).mean()
