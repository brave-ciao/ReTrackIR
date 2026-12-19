import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups(channels: int) -> int:
    for groups in (16, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ConvGNAct(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
                      padding=padding, bias=False),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.GELU(),
        )


class InfraredDetailEncoder(nn.Module):

    def __init__(self, out_channels: int = 96):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvGNAct(3, 32, stride=2),
            ConvGNAct(32, 48, stride=2),
            ConvGNAct(48, out_channels, stride=2),
            ConvGNAct(out_channels, out_channels),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        gray = image.mean(dim=1, keepdim=True)
        contrast_5 = gray - F.avg_pool2d(gray, 5, stride=1, padding=2)
        contrast_9 = gray - F.avg_pool2d(gray, 9, stride=1, padding=4)
        return self.encoder(torch.cat((gray, contrast_5, contrast_9), dim=1))


class RecoverySpatialRefiner(nn.Module):

    def __init__(self, token_dim: int = 768, semantic_dim: int = 128,
                 detail_dim: int = 96, hidden_dim: int = 192):
        super().__init__()
        self.final_projection = nn.Sequential(
            nn.Conv2d(token_dim, semantic_dim, 1, bias=False),
            nn.GroupNorm(_groups(semantic_dim), semantic_dim),
            nn.GELU(),
        )
        self.mid_projection = nn.Sequential(
            nn.Conv2d(token_dim, semantic_dim, 1, bias=False),
            nn.GroupNorm(_groups(semantic_dim), semantic_dim),
            nn.GELU(),
        )
        self.detail_encoder = InfraredDetailEncoder(detail_dim)

        fusion_dim = semantic_dim * 2 + detail_dim + 4 + 1 + 2 + 2
        self.fusion = nn.Sequential(
            ConvGNAct(fusion_dim, hidden_dim),
            ConvGNAct(hidden_dim, hidden_dim),
            ConvGNAct(hidden_dim, 128),
        )
        self.response_logits = nn.Conv2d(128, 1, 1)
        self.offset_residual = nn.Conv2d(128, 2, 1)
        self.log_size_residual = nn.Conv2d(128, 2, 1)
        self.quality_logits = nn.Conv2d(128, 1, 1)

        nn.init.normal_(self.response_logits.weight, std=0.01)
        nn.init.constant_(self.response_logits.bias, -1.5)
        nn.init.zeros_(self.offset_residual.weight)
        nn.init.zeros_(self.offset_residual.bias)
        nn.init.zeros_(self.log_size_residual.weight)
        nn.init.zeros_(self.log_size_residual.bias)
        nn.init.zeros_(self.quality_logits.weight)
        nn.init.constant_(self.quality_logits.bias, -0.5)

    @staticmethod
    def _tokens_to_maps(tokens: torch.Tensor, template_len: int, search_len: int):
        template_side = int(round(math.sqrt(template_len)))
        search_side = int(round(math.sqrt(search_len)))
        if template_side * template_side != template_len:
            raise ValueError(f"template token count {template_len} is not square")
        if search_side * search_side != search_len:
            raise ValueError(f"search token count {search_len} is not square")
        template = tokens[:, :template_len].transpose(1, 2).reshape(
            tokens.shape[0], tokens.shape[-1], template_side, template_side
        )
        search = tokens[:, template_len:template_len + search_len].transpose(1, 2).reshape(
            tokens.shape[0], tokens.shape[-1], search_side, search_side
        )
        return template, search

    @staticmethod
    def _target_context_prototypes(template_map: torch.Tensor):
        side = template_map.shape[-1]
        center_side = max(2, side // 2)
        start = (side - center_side) // 2
        end = start + center_side
        center = template_map[:, :, start:end, start:end]
        target = center.mean(dim=(2, 3))

        mask = torch.ones((side, side), dtype=torch.bool, device=template_map.device)
        mask[start:end, start:end] = False
        context = template_map[:, :, mask].mean(dim=2)
        return target, context

    @staticmethod
    def _correlation(search_map: torch.Tensor, target: torch.Tensor,
                     context: torch.Tensor) -> torch.Tensor:
        search_n = F.normalize(search_map, dim=1)
        target_n = F.normalize(target, dim=1)
        context_n = F.normalize(context, dim=1)
        target_corr = torch.einsum("bchw,bc->bhw", search_n, target_n).unsqueeze(1)
        context_corr = torch.einsum("bchw,bc->bhw", search_n, context_n).unsqueeze(1)
        discriminative = target_corr - 0.25 * context_corr
        return torch.cat((target_corr, discriminative), dim=1)

    @staticmethod
    def _coordinate_maps(batch: int, side: int, device, dtype):
        coord = torch.linspace(-1.0, 1.0, side, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(coord, coord, indexing="ij")
        return torch.stack((xx, yy), dim=0).unsqueeze(0).expand(batch, -1, -1, -1)

    @staticmethod
    def _decode(response: torch.Tensor, size_field: torch.Tensor,
                offset_delta: torch.Tensor, size_delta: torch.Tensor):
        batch, _, side, _ = response.shape
        _, flat_index = response.flatten(1).max(dim=1)
        gather2 = flat_index.view(batch, 1, 1).expand(-1, 2, -1)
        x_index = (flat_index % side).to(response.dtype)
        y_index = (flat_index // side).to(response.dtype)

        learned_offset = 0.45 * torch.tanh(
            offset_delta.flatten(2).gather(2, gather2).squeeze(-1)
        )
        center_x = (x_index + 0.5 + learned_offset[:, 0]) / side
        center_y = (y_index + 0.5 + learned_offset[:, 1]) / side

        base_size = size_field.flatten(2).gather(2, gather2).squeeze(-1).clamp(1e-4, 1.0)
        selected_size_delta = 0.40 * torch.tanh(
            size_delta.flatten(2).gather(2, gather2).squeeze(-1)
        )
        size = (base_size * torch.exp(selected_size_delta)).clamp(1e-4, 1.0)
        boxes = torch.cat((center_x[:, None], center_y[:, None], size), dim=1)
        return boxes.clamp(1e-4, 1.0), flat_index

    def forward(self, search_image: torch.Tensor, final_tokens: torch.Tensor,
                mid_tokens: Optional[torch.Tensor], coarse_score_map: torch.Tensor,
                coarse_size_map: torch.Tensor, template_len: int,
                search_len: int) -> Dict[str, torch.Tensor]:
        final_template, final_search = self._tokens_to_maps(
            final_tokens, template_len, search_len
        )
        if mid_tokens is None:
            mid_template, mid_search = final_template, final_search
        else:
            mid_template, mid_search = self._tokens_to_maps(
                mid_tokens, template_len, search_len
            )

        final_template = self.final_projection(final_template)
        final_search = self.final_projection(final_search)
        mid_template = self.mid_projection(mid_template)
        mid_search = self.mid_projection(mid_search)

        final_target, final_context = self._target_context_prototypes(final_template)
        mid_target, mid_context = self._target_context_prototypes(mid_template)
        final_corr = self._correlation(final_search, final_target, final_context)
        mid_corr = self._correlation(mid_search, mid_target, mid_context)

        detail = self.detail_encoder(search_image)
        recovery_side = detail.shape[-1]
        final_search_up = F.interpolate(final_search, size=(recovery_side, recovery_side),
                                        mode="bilinear", align_corners=False)
        mid_search_up = F.interpolate(mid_search, size=(recovery_side, recovery_side),
                                      mode="bilinear", align_corners=False)
        final_corr_up = F.interpolate(final_corr, size=(recovery_side, recovery_side),
                                      mode="bilinear", align_corners=False)
        mid_corr_up = F.interpolate(mid_corr, size=(recovery_side, recovery_side),
                                    mode="bilinear", align_corners=False)
        coarse_response = F.interpolate(
            coarse_score_map.detach(), size=(recovery_side, recovery_side),
            mode="bilinear", align_corners=False
        )
        size_field = F.interpolate(
            coarse_size_map.detach(), size=(recovery_side, recovery_side),
            mode="bilinear", align_corners=False
        ).clamp(1e-4, 1.0)
        coords = self._coordinate_maps(
            search_image.shape[0], recovery_side, search_image.device, search_image.dtype
        )

        fused = self.fusion(torch.cat(
            (final_search_up, mid_search_up, detail, final_corr_up, mid_corr_up,
             coarse_response, size_field, coords), dim=1
        ))
        recovery_logits = self.response_logits(fused)
        recovery_response = torch.sigmoid(recovery_logits)
        quality_map_logits = self.quality_logits(fused)
        boxes, peak_index = self._decode(
            recovery_response, size_field,
            self.offset_residual(fused), self.log_size_residual(fused)
        )

        gather1 = peak_index.view(-1, 1, 1)
        selected_quality_logit = quality_map_logits.flatten(2).gather(
            2, gather1
        ).squeeze(-1).squeeze(1)

        selected_corr = final_corr_up[:, :1].flatten(2).gather(
            2, gather1
        ).squeeze(-1).squeeze(1)
        selected_similarity = ((selected_corr + 1.0) * 0.5).clamp(0.0, 1.0)

        flat_response = recovery_response.flatten(1)
        top_values = torch.topk(flat_response, k=min(2, flat_response.shape[1]), dim=1).values
        top1 = top_values[:, 0]
        top2 = top_values[:, 1] if top_values.shape[1] > 1 else top1
        response_margin = (top1 - top2).clamp(min=0.0)

        return {
            "recovery_boxes": boxes.unsqueeze(1),
            "recovery_response": recovery_response,
            "recovery_response_logits": recovery_logits,
            "recovery_quality_map_logits": quality_map_logits,
            "recovery_quality_logit": selected_quality_logit,
            "recovery_quality": torch.sigmoid(selected_quality_logit),
            "recovery_similarity": selected_similarity,
            "recovery_margin": response_margin,
            "recovery_peak_index": peak_index,
        }
