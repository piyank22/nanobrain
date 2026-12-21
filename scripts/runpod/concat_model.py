"""Diagnostic two-checkpoint concatenated-embedding wrapper for brainmarks-smri Open Eval.

Loads two trained ViTMAE3D checkpoints, shares transform_cuda + patchify3d once per scan,
concatenates their per-patch token features along the channel dimension (1024 + 1024 = 2048),
and returns both global_embedding [2048] and dense_embedding [*patch_grid, 2048].
Diagnostic only (NOT submitted to Labless).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from brainmarks_smri.models import EmbeddingOutput, ImageInput, register_model
from torch.nn.attention import SDPBackend, sdpa_kernel

from nanobrain.model import ViTMAE3D, patchify3d, vit_mae_3d


class ConcatViTMAE3D(nn.Module):
    name = "concat_vit_mae_3d"

    def __init__(self, m1: ViTMAE3D, m2: ViTMAE3D):
        super().__init__()
        assert m1.grid_size == m2.grid_size and m1.patch_size == m2.patch_size
        self.m1 = m1
        self.m2 = m2
        self.grid_size = m1.grid_size
        self.target_spacing = m1.target_spacing
        self.patch_size = m1.patch_size
        self.embed_dim = int(m1.embed_dim) + int(m2.embed_dim)

    def transform(self, sample: ImageInput) -> dict[str, torch.Tensor]:
        return self.m1.transform(sample)

    @torch.inference_mode()
    def forward_embeddings(
        self, samples: list[dict], return_dense: bool = False
    ) -> list[EmbeddingOutput]:
        device = self.m1.coord_grid.device
        patch_grid_size = [size // self.patch_size[0] for size in self.grid_size]

        outputs: list[EmbeddingOutput] = []
        for sample in samples:
            s_gpu = {
                "values": sample["values"].to(device),
                "mask": sample["mask"].to(device),
                "affine": sample["affine"],
            }
            s_gpu = self.m1.transform_cuda(s_gpu)
            patches = patchify3d(s_gpu["image"][None], self.patch_size[0])
            in_mask = (patchify3d(s_gpu["mask"][None], self.patch_size[0]) > 0).any(dim=2)[0]
            del s_gpu["image"], s_gpu["mask"]

            p_in = patches[:, in_mask]
            c_in = self.m1.coord_grid[:, in_mask]
            with (
                sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]),
                torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
            ):
                t1 = self.m1.forward_encoder(p_in, c_in)[0, self.m1.class_tokens :].float()
                t2 = self.m2.forward_encoder(p_in, c_in)[0, self.m2.class_tokens :].float()
            del patches, p_in
            tokens = torch.cat([t1, t2], dim=-1)
            del t1, t2

            output = EmbeddingOutput(
                global_embedding=tokens.mean(dim=0),
                dense_embedding=None,
                dense_affine=None,
                dense_mask=None,
            )
            if return_dense:
                dense = tokens.new_zeros(len(in_mask), self.embed_dim)
                dense[in_mask] = tokens
                output["dense_embedding"] = dense.reshape(*patch_grid_size, self.embed_dim)
                output["dense_affine"] = s_gpu["affine"]
                output["dense_mask"] = in_mask.reshape(patch_grid_size)
            del tokens, in_mask
            outputs.append(output)

        if device.type == "cuda":
            torch.cuda.empty_cache()
        return outputs


@register_model
def concat_vit_mae_3d(checkpoint1: str, checkpoint2: str) -> ConcatViTMAE3D:
    m1 = vit_mae_3d(checkpoint1)
    m2 = vit_mae_3d(checkpoint2)
    return ConcatViTMAE3D(m1, m2)
