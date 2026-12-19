from typing import Dict, Iterable, Tuple

import torch

from lib.models.ostrack.base_backbone import BaseBackbone
from lib.models.ostrack.utils import combine_tokens, recover_tokens
from lib.models.ostrack.vit import VisionTransformer


class VisionTransformerP(VisionTransformer):

    def __init__(self, *args, return_layers: Iterable[int] = (3, 7, 11), **kwargs):
        super().__init__(*args, **kwargs)
        self.return_layers: Tuple[int, ...] = tuple(sorted(set(int(v) for v in return_layers)))

    def forward_features(
        self,
        z: torch.Tensor,
        x: torch.Tensor,
        return_last_attn: bool = False,
    ):
        batch_size = x.shape[0]

        x = self.patch_embed(x)
        z = self.patch_embed(z)

        if self.add_cls_token:
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)
            cls_tokens = cls_tokens + self.cls_pos_embed

        z = z + self.pos_embed_z
        x = x + self.pos_embed_x

        if self.add_sep_seg:
            x = x + self.search_segment_pos_embed
            z = z + self.template_segment_pos_embed

        x = combine_tokens(z, x, mode=self.cat_mode)
        if self.add_cls_token:
            x = torch.cat([cls_tokens, x], dim=1)
        x = self.pos_drop(x)

        intermediate_combined: Dict[int, torch.Tensor] = {}
        last_attn = None
        last_layer_index = len(self.blocks) - 1

        for layer_index, block in enumerate(self.blocks):
            if return_last_attn and layer_index == last_layer_index:
                x, last_attn = block(x, return_attention=True)
            else:
                x = block(x)

            if layer_index in self.return_layers:
                intermediate_combined[layer_index] = x

        lens_z = self.pos_embed_z.shape[1]
        lens_x = self.pos_embed_x.shape[1]

        final_tokens = recover_tokens(x, lens_z, lens_x, mode=self.cat_mode)
        final_tokens = self.norm(final_tokens)

        intermediate_features = {
            layer_index: recover_tokens(tokens, lens_z, lens_x, mode=self.cat_mode)
            for layer_index, tokens in intermediate_combined.items()
        }

        aux_dict = {
            "attn": last_attn,
            "intermediate_features": intermediate_features,
        }
        return final_tokens, aux_dict

    def forward(
        self,
        z: torch.Tensor,
        x: torch.Tensor,
        search_bbox_xyxy=None,
        ce_template_mask=None,
        ce_keep_rate=None,
        tnc_keep_rate=None,
        return_last_attn: bool = False,
        **kwargs,
    ):
        return self.forward_features(z, x, return_last_attn=return_last_attn)


def _create_vision_transformer(pretrained=False, **kwargs):
    if kwargs.get("features_only", None):
        raise RuntimeError("features_only is not implemented for VisionTransformerP")

    model = VisionTransformerP(**kwargs)
    if pretrained:
        checkpoint = torch.load(pretrained, map_location="cpu")
        state_dict = checkpoint.get("model", checkpoint)
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        print("Load pretrained ViT from:", pretrained)
        print("missing_keys:", missing_keys)
        print("unexpected_keys:", unexpected_keys)
    return model


def vit_base_patch16_224(pretrained=False, **kwargs):
    model_kwargs = dict(
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        **kwargs,
    )
    return _create_vision_transformer(pretrained=pretrained, **model_kwargs)
