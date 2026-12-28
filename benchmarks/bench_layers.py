"""Measure time per component."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench_core import MaskedCrossEntropy, build_model, make_diffusion, prepare_step
from bench_core import layers
from benchmarks._device import (ROOT, Sampler, clock, emit, memory_stats, parser_for,
                                reset_peak_memory_stats, resolve_device, synchronize)
from fixture import load_fixture
from model_config import PARAMETERS, settings
from train import batch_for_draw, prepared_loss

PARTS = ("input_patch_embed", "attention_L", "attention_N", "mlp", "norm_rope",
         "readout_masked_ce", "residual_and_layout")


class RotaryProbe(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, cache):
        return self.fn(x, cache)


class LayerTimer:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.handles = []
        self.elapsed = defaultdict(float)
        self.stack = []
        self.direction = "forward"
        self.part = None
        self.steps = 0
        axes = model.config.attention_axes
        self.instances = dict(input_patch_embed=1, attention_L=sum(a == "L" for a in axes),
                              attention_N=sum(a == "N" for a in axes), mlp=len(axes),
                              norm_rope=len(axes), readout_masked_ce=1, residual_and_layout=len(axes))

    def switch(self, part):
        synchronize(self.device)
        now = clock()
        if self.part:
            self.elapsed[self.direction, self.part] += (now - self.begin) * 1000
        self.part, self.begin = part, now

    def watch(self, module, label):
        def enter(*_):
            self.stack.append(self.part)
            self.switch(label)

        def leave(layer, args, output):
            outer = self.stack.pop()
            self.switch(outer)
            # Tensor hooks preserve the original computation graph.
            output.register_hook(lambda grad: self.switch(label))
            if label == "norm_rope":
                args[0].register_hook(lambda grad: self.switch(outer))

        self.handles.extend([module.register_forward_pre_hook(enter), module.register_forward_hook(leave)])

    def first_input(self, module, args):
        self.switch("residual_and_layout")

    def first_output(self, module, args, output):
        args[0].register_hook(lambda grad: self.switch("input_patch_embed"))

    def last_output(self, module, args, output):
        self.switch("readout_masked_ce")
        output.register_hook(lambda grad: self.switch("residual_and_layout"))

    def __enter__(self):
        blocks = self.model.transformer.h
        self.handles.append(blocks[0].register_forward_pre_hook(self.first_input))
        self.handles.append(blocks[0].register_forward_hook(self.first_output))
        self.handles.append(blocks[-1].register_forward_hook(self.last_output))
        for axis, block in zip(self.model.config.attention_axes, blocks):
            self.watch(block.attn, "attention_" + axis)
            self.watch(block.mlp, "mlp")
            self.watch(block.norm_1, "norm_rope")
            self.watch(block.norm_2, "norm_rope")
        self.rotate = layers.rotate
        layers.rotate = RotaryProbe(self.rotate)
        self.watch(layers.rotate, "norm_rope")
        return self

    def __exit__(self, *_):
        layers.rotate = self.rotate
        for handle in self.handles:
            handle.remove()

    def microstep(self, inputs, context, criterion, precision):
        self.model.zero_grad(set_to_none=True)
        self.direction = "forward"
        self.switch("input_patch_embed")
        loss = prepared_loss(self.model, inputs, context, criterion, self.device, precision)
        self.switch("readout_masked_ce")
        self.direction = "backward"
        loss.backward()
        self.switch(None)
        if self.stack:
            raise RuntimeError("Unbalanced timing hooks")
        self.steps += 1
        return loss.item()

    def report(self):
        total = sum(self.elapsed.values()) / self.steps
        rows = []
        for part in PARTS:
            fwd = self.elapsed["forward", part] / self.steps
            bwd = self.elapsed["backward", part] / self.steps
            rows.append(dict(part=part, instances=self.instances[part], forward_ms=fwd, backward_ms=bwd,
                             ms=fwd + bwd, share_pct=100 * (fwd + bwd) / total))
        return dict(microstep_ms=total, breakdown=rows, steps=self.steps)


def main():
    parser = parser_for(__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/fixture.npz")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--warmup", type=int)
    args = parser.parse_args()
    steps = args.steps if args.steps is not None else (1 if args.smoke else 5)
    warmup = args.warmup if args.warmup is not None else (0 if args.smoke else 2)
    if steps < 1 or warmup < 0:
        parser.error("Invalid step or warmup size")
    device = resolve_device(args.device, args.plugin)
    torch.manual_seed(3407)
    torch.use_deterministic_algorithms(True)
    model = build_model(settings()).to(device).train()
    if sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise ValueError("Unexpected model configuration")
    criterion = MaskedCrossEntropy(model.layout)
    batch = batch_for_draw(load_fixture(args.data), model.layout, 1, 3407, device)
    inputs, context = prepare_step(batch, make_diffusion(model.layout.group_size))
    for _ in range(warmup):
        model.zero_grad(set_to_none=True)
        prepared_loss(model, inputs, context, criterion, device, args.precision).backward()
    reset_peak_memory_stats(device)
    with Sampler(args.smi_cmd) as sampler, LayerTimer(model, device) as timer:
        for _ in range(steps):
            loss = timer.microstep(inputs, context, criterion, args.precision)
    emit(args, stage="layers", device=str(device), precision=args.precision, loss=loss,
         telemetry=sampler.samples, **timer.report(), **memory_stats(device))


if __name__ == "__main__":
    main()
