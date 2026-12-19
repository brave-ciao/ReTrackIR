import torch
import torchvision.transforms as transforms
from lib.utils import TensorDict
import lib.train.data.processing_utils as prutils
import torch.nn.functional as F


def stack_tensors(x):
    if isinstance(x, (list, tuple)) and isinstance(x[0], torch.Tensor):
        return torch.stack(x)
    return x


class BaseProcessing:
    def __init__(self, transform=transforms.ToTensor(), template_transform=None, search_transform=None, joint_transform=None):
        self.transform = {'template': transform if template_transform is None else template_transform,
                          'search':  transform if search_transform is None else search_transform,
                          'joint': joint_transform}

    def __call__(self, data: TensorDict):
        raise NotImplementedError


class STARKProcessing(BaseProcessing):

    def __init__(self, search_area_factor, output_sz, center_jitter_factor, scale_jitter_factor,
                 mode='pair', settings=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.search_area_factor = search_area_factor
        self.output_sz = output_sz
        self.center_jitter_factor = center_jitter_factor
        self.scale_jitter_factor = scale_jitter_factor
        self.mode = mode
        self.settings = settings

    def _get_jittered_box(self, box, mode):

        jittered_size = box[2:4] * torch.exp(torch.randn(2) * self.scale_jitter_factor[mode])
        max_offset = (jittered_size.prod().sqrt() * torch.tensor(self.center_jitter_factor[mode]).float())
        jittered_center = box[0:2] + 0.5 * box[2:4] + max_offset * (torch.rand(2) - 0.5)

        return torch.cat((jittered_center - 0.5 * jittered_size, jittered_size), dim=0)

    def __call__(self, data: TensorDict):
        if self.transform['joint'] is not None:
            data['template_images'], data['template_anno'] = self.transform['joint'](
                image=data['template_images'], bbox=data['template_anno'])
            target_count = len(data['search_anno'])
            combined_boxes = list(data['search_anno']) + list(
                data.get('search_anchor', data['search_anno'])
            )
            data['search_images'], combined_boxes = self.transform['joint'](
                image=data['search_images'], bbox=combined_boxes, new_roll=False)
            data['search_anno'] = combined_boxes[:target_count]
            data['search_anchor'] = combined_boxes[target_count:]

        for s in ['template', 'search']:
            assert self.mode == 'sequence' or len(data[s + '_images']) == 1, \
                "In pair mode, num train/test frames must be 1"

            extract_anno = data[s + '_anno']
            is_recovery = bool(
                s == 'search'
                and torch.as_tensor(data.get('recovery_train', [0.0])).max().item() > 0.5
            )
            is_wrong_lock = bool(
                s == 'search'
                and torch.as_tensor(data.get('wrong_lock_train', [0.0])).max().item() > 0.5
            )
            if s == 'search' and 'search_anchor' in data:
                extract_anno = data['search_anchor']
            if is_recovery or is_wrong_lock:
                jittered_anno = [a.clone() for a in extract_anno]
            else:
                jittered_anno = [self._get_jittered_box(a, s) for a in extract_anno]

            w, h = torch.stack(jittered_anno, dim=0)[:, 2], torch.stack(jittered_anno, dim=0)[:, 3]
            area_factor = self.search_area_factor[s]
            if is_recovery:
                factor_value = data.get('recovery_search_factor', area_factor)
                if torch.is_tensor(factor_value):
                    factor_list = [float(value) for value in factor_value.reshape(-1).tolist()]
                elif isinstance(factor_value, (list, tuple)):
                    factor_list = [float(value) for value in factor_value]
                else:
                    factor_list = [float(factor_value)] * len(jittered_anno)
                if len(factor_list) != len(jittered_anno):
                    data['valid'] = False
                    return data
                factor_tensor = torch.tensor(factor_list, dtype=w.dtype, device=w.device)
                crop_sz = torch.ceil(torch.sqrt(w * h) * factor_tensor)
                area_factor = factor_list
            else:
                crop_sz = torch.ceil(torch.sqrt(w * h) * area_factor)
            if (crop_sz < 1).any():
                data['valid'] = False
                return data

            crops, boxes, _, _ = prutils.jittered_center_crop(data[s + '_images'], jittered_anno,
                                                                  data[s + '_anno'], area_factor,
                                                                  self.output_sz[s])

            if s == 'search':
                crop_boxes = torch.stack(boxes, dim=0)
                centers = crop_boxes[:, :2] + 0.5 * crop_boxes[:, 2:]
                center_inside = ((centers >= 0.0) & (centers <= 1.0)).all(dim=1)
                positive_extent = (crop_boxes[:, 2:] > 1e-5).all(dim=1)
                frame_visible = torch.as_tensor(
                    data.get('search_visible', torch.ones(len(boxes))),
                    dtype=torch.float32,
                ).reshape(-1)
                if frame_visible.numel() == 1:
                    frame_visible = frame_visible.repeat(len(boxes))
                candidate_positive = (
                    center_inside & positive_extent & (frame_visible > 0.5)
                ).to(torch.float32)
                data['search_visible'] = candidate_positive
                data['recovery_candidate_positive'] = (
                    candidate_positive if is_recovery
                    else torch.zeros_like(candidate_positive)
                )

            data[s + '_images'], data[s + '_anno'] = self.transform[s](
                image=crops, bbox=boxes, joint=is_recovery
            )


        data['valid'] = True
        if self.mode == 'sequence':
            data = data.apply(stack_tensors)
        else:
            data = data.apply(lambda x: x[0] if isinstance(x, list) else x)

        return data
