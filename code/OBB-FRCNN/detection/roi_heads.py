from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import torchvision
from torch import nn, Tensor
from torchvision.ops import boxes as box_ops, roi_align

from . import _utils as det_utils


def fastrcnn_loss(class_logits, box_regression, angles, labels, regression_targets, target_angles,
                  angle_loss_type='direct_regression', num_angle_bins=36):
    # type: (Tensor, Tensor, Optional[Tensor], List[Tensor], List[Tensor], Optional[List[Tensor]], str, int) -> Tuple[Tensor, Tensor, Tensor]
    """
    Computes the loss for Faster R-CNN with angle prediction.

    Args:
        class_logits (Tensor): Classification logits [N, num_classes]
        box_regression (Tensor): Box regression predictions [N, num_classes * 4]
        angles (Tensor): Predicted angles [N, num_classes] or [N, num_classes * num_angle_bins]
        labels (list[Tensor]): Ground truth labels
        regression_targets (list[Tensor]): Box regression targets
        target_angles (list[Tensor]): Ground truth angles in degrees
        angle_loss_type (str): 'direct_regression' or 'multibin'
        num_angle_bins (int): number of angle bins (only used for multibin)

    Returns:
        classification_loss (Tensor)
        box_loss (Tensor)
        angle_loss (Tensor)
    """

    labels = torch.cat(labels, dim=0)
    regression_targets = torch.cat(regression_targets, dim=0)
    has_angle_targets = target_angles is not None
    if has_angle_targets:
        target_angles = torch.cat(target_angles, dim=0)

    classification_loss = F.cross_entropy(class_logits, labels)

    # get indices that correspond to the regression targets for
    # the corresponding ground truth labels, to be used with
    # advanced indexing
    sampled_pos_inds_subset = torch.where(labels > 0)[0]
    labels_pos = labels[sampled_pos_inds_subset]
    N, num_classes = class_logits.shape
    box_regression = box_regression.reshape(N, box_regression.size(-1) // 4, 4)

    box_loss = F.smooth_l1_loss(
        box_regression[sampled_pos_inds_subset, labels_pos],
        regression_targets[sampled_pos_inds_subset],
        beta=1 / 9,
        reduction="sum",
    )
    box_loss = box_loss / labels.numel()

    # Angle loss — only compute when targets and predictions are available.
    if angles is None or not has_angle_targets:
        angle_loss = class_logits.sum() * 0.0
    elif sampled_pos_inds_subset.numel() == 0:
        angle_loss = torch.tensor(0.0, device=angles.device, dtype=angles.dtype)
    elif angle_loss_type == 'multibin':
        # ── Multi-bin classification ────────────────────────────────────
        bin_size = 180.0 / num_angle_bins
        # Reshape angle predictions to [N, num_classes, num_angle_bins]
        angles = angles.reshape(N, num_classes, num_angle_bins)
        # Select logits for positive samples at the GT class -> [P, num_angle_bins]
        angle_logits_pos = angles[sampled_pos_inds_subset, labels_pos]

        # Convert target angles (degrees) to bin indices
        angle_targets_pos = target_angles[sampled_pos_inds_subset]
        # Normalize to [0, 180)
        angle_targets_norm = angle_targets_pos % 180.0
        # Bin index
        target_bins = (angle_targets_norm / bin_size).long().clamp(0, num_angle_bins - 1)

        angle_loss = F.cross_entropy(angle_logits_pos, target_bins, reduction="sum")
        # angle_loss = angle_loss / labels.numel()
        angle_loss = angle_loss / sampled_pos_inds_subset.numel()  # Normalize by number of positive samples
    else:
        # ── Direct regression (original) ────────────────────────────────
        # Reshape angles to [N, num_classes]
        angles = angles.reshape(N, num_classes)

        # Get predicted angles for the correct class
        angle_pred_pos = angles[sampled_pos_inds_subset, labels_pos]
        angle_targets_pos = target_angles[sampled_pos_inds_subset]

        # Normalize angles to [0,180] range for both prediction and target
        angle_pred_pos = angle_pred_pos % 180
        angle_targets_pos = angle_targets_pos % 180

        # Compute the circular difference with 180 periodicity
        angle_diff = angle_pred_pos - angle_targets_pos
        #wrapping upto [-90,90] shortest arc for 180
        angle_diff = (angle_diff + 90) % 180 - 90

        # Smooth L1 loss on the angle difference
        angle_loss = F.smooth_l1_loss(
            angle_diff,
            torch.zeros_like(angle_diff),
            beta=1.0,
            reduction="sum"
        )
        # angle_loss = angle_loss / labels.numel()
        angle_loss = angle_loss / max(sampled_pos_inds_subset.numel(), 1)

    return classification_loss, box_loss, angle_loss

class RoIHeads(nn.Module):
    __annotations__ = {
        "box_coder": det_utils.BoxCoder,
        "proposal_matcher": det_utils.Matcher,
        "fg_bg_sampler": det_utils.BalancedPositiveNegativeSampler,
    }

    def __init__(
        self,
        box_roi_pool,
        box_head,
        box_predictor,
        # Faster R-CNN training
        fg_iou_thresh,
        bg_iou_thresh,
        batch_size_per_image,
        positive_fraction,
        bbox_reg_weights,
        # Faster R-CNN inference
        score_thresh,
        nms_thresh,
        detections_per_img,
    ):
        super().__init__()

        self.box_similarity = box_ops.box_iou
        # assign ground-truth boxes for each proposal
        self.proposal_matcher = det_utils.Matcher(fg_iou_thresh, bg_iou_thresh, allow_low_quality_matches=False)

        self.fg_bg_sampler = det_utils.BalancedPositiveNegativeSampler(batch_size_per_image, positive_fraction)

        if bbox_reg_weights is None:
            bbox_reg_weights = (10.0, 10.0, 5.0, 5.0)
        self.box_coder = det_utils.BoxCoder(bbox_reg_weights)

        self.box_roi_pool = box_roi_pool
        self.box_head = box_head
        self.box_predictor = box_predictor

        self.score_thresh = score_thresh
        self.nms_thresh = nms_thresh
        self.detections_per_img = detections_per_img

    def assign_targets_to_proposals(self, proposals, gt_boxes, gt_labels):
        # type: (List[Tensor], List[Tensor], List[Tensor]) -> Tuple[List[Tensor], List[Tensor]]
        matched_idxs = []
        labels = []
        for proposals_in_image, gt_boxes_in_image, gt_labels_in_image in zip(proposals, gt_boxes, gt_labels):

            if gt_boxes_in_image.numel() == 0:
                # Background image
                device = proposals_in_image.device
                clamped_matched_idxs_in_image = torch.zeros(
                    (proposals_in_image.shape[0],), dtype=torch.int64, device=device
                )
                labels_in_image = torch.zeros((proposals_in_image.shape[0],), dtype=torch.int64, device=device)
            else:
                #  set to self.box_similarity when https://github.com/pytorch/pytorch/issues/27495 lands
                match_quality_matrix = box_ops.box_iou(gt_boxes_in_image, proposals_in_image)
                matched_idxs_in_image = self.proposal_matcher(match_quality_matrix)

                clamped_matched_idxs_in_image = matched_idxs_in_image.clamp(min=0)

                labels_in_image = gt_labels_in_image[clamped_matched_idxs_in_image]
                labels_in_image = labels_in_image.to(dtype=torch.int64)

                # Label background (below the low threshold)
                bg_inds = matched_idxs_in_image == self.proposal_matcher.BELOW_LOW_THRESHOLD
                labels_in_image[bg_inds] = 0

                # Label ignore proposals (between low and high thresholds)
                ignore_inds = matched_idxs_in_image == self.proposal_matcher.BETWEEN_THRESHOLDS
                labels_in_image[ignore_inds] = -1  # -1 is ignored by sampler

            matched_idxs.append(clamped_matched_idxs_in_image)
            labels.append(labels_in_image)
        return matched_idxs, labels

    def subsample(self, labels):
        # type: (List[Tensor]) -> List[Tensor]
        sampled_pos_inds, sampled_neg_inds = self.fg_bg_sampler(labels)
        sampled_inds = []
        for img_idx, (pos_inds_img, neg_inds_img) in enumerate(zip(sampled_pos_inds, sampled_neg_inds)):
            img_sampled_inds = torch.where(pos_inds_img | neg_inds_img)[0]
            sampled_inds.append(img_sampled_inds)
        return sampled_inds

    def add_gt_proposals(self, proposals, gt_boxes):
        # type: (List[Tensor], List[Tensor]) -> List[Tensor]
        proposals = [torch.cat((proposal, gt_box)) for proposal, gt_box in zip(proposals, gt_boxes)]

        return proposals

    def check_targets(self, targets):
        # type: (Optional[List[Dict[str, Tensor]]]) -> None
        if targets is None:
            raise ValueError("targets should not be None")
        if not all(["boxes" in t for t in targets]):
            raise ValueError("Every element of targets should have a boxes key")
        if not all(["labels" in t for t in targets]):
            raise ValueError("Every element of targets should have a labels key")

    def select_training_samples(
        self,
        proposals,  # type: List[Tensor]
        targets,  # type: Optional[List[Dict[str, Tensor]]]
    ):
        # type: (...) -> Tuple[List[Tensor], List[Tensor], List[Tensor], List[Tensor], List[Tensor]]
        self.check_targets(targets)
        if targets is None:
            raise ValueError("targets should not be None")
        dtype = proposals[0].dtype
        device = proposals[0].device

        gt_boxes = [t["boxes"].to(device=device, dtype=dtype) for t in targets]
        gt_labels = [t["labels"].to(device=device) for t in targets]
        gt_angles = None
        if all(("angles" in t and t["angles"] is not None) for t in targets):
            gt_angles = [t["angles"].to(device=device, dtype=dtype) for t in targets]

        # append ground-truth bboxes to proposals
        proposals = self.add_gt_proposals(proposals, gt_boxes)

        # get matching gt indices for each proposal
        matched_idxs, labels = self.assign_targets_to_proposals(proposals, gt_boxes, gt_labels)
        # sample a fixed proportion of positive-negative proposals
        sampled_inds = self.subsample(labels)
        matched_gt_boxes = []
        matched_gt_angles = []  # Store matched angles when available
        num_images = len(proposals)
        for img_id in range(num_images):
            img_sampled_inds = sampled_inds[img_id]
            proposals[img_id] = proposals[img_id][img_sampled_inds]
            labels[img_id] = labels[img_id][img_sampled_inds]
            matched_idxs[img_id] = matched_idxs[img_id][img_sampled_inds]

            gt_boxes_in_image = gt_boxes[img_id]
            gt_angles_in_image = gt_angles[img_id] if gt_angles is not None else None

            if gt_boxes_in_image.numel() == 0:
                gt_boxes_in_image = torch.zeros((1, 4), dtype=dtype, device=device)
                if gt_angles_in_image is not None:
                    gt_angles_in_image = torch.zeros((1,), dtype=dtype, device=device)

            matched_gt_boxes.append(gt_boxes_in_image[matched_idxs[img_id]])
            if gt_angles_in_image is not None:
                matched_gt_angles.append(gt_angles_in_image[matched_idxs[img_id]])

        regression_targets = self.box_coder.encode(matched_gt_boxes, proposals)
        if gt_angles is None:
            matched_gt_angles = None
        return proposals, matched_idxs, labels, regression_targets, matched_gt_angles

    def postprocess_detections(
        self,
        class_logits,  # type: Tensor
        box_regression,  # type: Tensor
        angle_pred,  # type: Optional[Tensor]
        proposals,  # type: List[Tensor]
        image_shapes,  # type: List[Tuple[int, int]]
    ):
        # type: (...) -> Tuple[List[Tensor], List[Tensor], List[Tensor], List[Tensor]]
        device = class_logits.device
        num_classes = class_logits.shape[-1]

        boxes_per_image = [boxes_in_image.shape[0] for boxes_in_image in proposals]
        pred_boxes = self.box_coder.decode(box_regression, proposals)

        pred_scores = F.softmax(class_logits, -1)

        pred_boxes_list = pred_boxes.split(boxes_per_image, 0)
        pred_scores_list = pred_scores.split(boxes_per_image, 0)

        # Decode angle predictions depending on mode
        angle_loss_type = getattr(self.box_predictor, 'angle_loss_type', 'direct_regression')
        num_angle_bins = getattr(self.box_predictor, 'num_angle_bins', 36)

        if angle_pred is not None:
            if angle_loss_type == 'multibin':
                # angle_pred shape: [N_total, num_classes * num_angle_bins]
                N_total = angle_pred.shape[0]
                angle_pred = angle_pred.reshape(N_total, num_classes, num_angle_bins)
                # Take argmax bin per class, convert to degrees in [0, 180) range
                bin_size = 180.0 / num_angle_bins
                bin_indices = angle_pred.argmax(dim=2)  # [N_total, num_classes]
                # Convert bin index to angle: bin center in [0, 180) range
                decoded_angles = bin_indices.float() * bin_size + bin_size / 2.0  # [0, 180)
                pred_angles_list = decoded_angles.split(boxes_per_image, 0)
            else:
                # Direct regression: angle_pred shape [N_total, num_classes]
                if angle_pred.dim() == 2 and angle_pred.shape[-1] == num_classes:
                    pred_angles_list = angle_pred.split(boxes_per_image, 0)
                else:
                    pred_angles_list = [None] * len(boxes_per_image)
        else:
            pred_angles_list = [None] * len(boxes_per_image)

        all_boxes = []
        all_scores = []
        all_labels = []
        all_angles = []

        for boxes, scores, angles, image_shape in zip(pred_boxes_list, pred_scores_list, pred_angles_list, image_shapes):
            boxes = box_ops.clip_boxes_to_image(boxes, image_shape)

            # create labels for each prediction
            labels = torch.arange(num_classes, device=device)
            labels = labels.view(1, -1).expand_as(scores)

            # remove predictions with the background label
            boxes = boxes[:, 1:]
            scores = scores[:, 1:]
            labels = labels[:, 1:]
            if angles is not None:
                angles = angles[:, 1:]  # Remove background class

                # normalize angles to [0, 180) range
                if angle_loss_type == "direct_regression":
                    angles = angles % 180.0

            # batch everything, by making every class prediction be a separate instance
            boxes = boxes.reshape(-1, 4)
            scores = scores.reshape(-1)
            labels = labels.reshape(-1)
            if angles is not None:
                angles = angles.reshape(-1)

            # remove low scoring boxes
            inds = torch.where(scores > self.score_thresh)[0]
            boxes, scores, labels = boxes[inds], scores[inds], labels[inds]
            if angles is not None:
                angles = angles[inds]

            # remove empty boxes
            keep = box_ops.remove_small_boxes(boxes, min_size=1e-2)
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            if angles is not None:
                angles = angles[keep]

            # non-maximum suppression, independently done per class
            keep = box_ops.batched_nms(boxes, scores, labels, self.nms_thresh)
            # keep only topk scoring predictions
            keep = keep[: self.detections_per_img]
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            if angles is not None:
                angles = angles[keep]

            all_boxes.append(boxes)
            all_scores.append(scores)
            all_labels.append(labels)
            all_angles.append(angles if angles is not None else torch.tensor([], device=device))

        return all_boxes, all_scores, all_labels, all_angles

    def forward(
        self,
        features,  # type: Dict[str, Tensor]
        proposals,  # type: List[Tensor]
        image_shapes,  # type: List[Tuple[int, int]]
        targets=None,  # type: Optional[List[Dict[str, Tensor]]]
    ):
        # type: (...) -> Tuple[List[Dict[str, Tensor]], Dict[str, Tensor]]
        """
        Args:
            features (List[Tensor])
            proposals (List[Tensor[N, 4]])
            image_shapes (List[Tuple[H, W]])
            targets (List[Dict])
        """
        if targets is not None:
            for t in targets:
                # TODO: https://github.com/pytorch/pytorch/issues/27495
                floating_point_types = (torch.float, torch.double, torch.half)
                if not t["boxes"].dtype in floating_point_types:
                    raise TypeError(f"target boxes must of float type, instead got {t['boxes'].dtype}")
                if not t["labels"].dtype == torch.int64:
                    raise TypeError(f"target labels must of int64 type, instead got {t['labels'].dtype}")
                if "angles" in t and t["angles"] is not None and not t["angles"].dtype in floating_point_types:
                    raise TypeError(f"target angles must of float type, instead got {t['angles'].dtype}")

        if self.training:
            proposals, matched_idxs, labels, regression_targets, angle_targets = self.select_training_samples(proposals, targets)
        else:
            labels = None
            regression_targets = None
            angle_targets = None
            matched_idxs = None

        box_features = self.box_roi_pool(features, proposals, image_shapes)
        box_features = self.box_head(box_features)
        box_predictor_outputs = self.box_predictor(box_features)
        if isinstance(box_predictor_outputs, (tuple, list)) and len(box_predictor_outputs) == 3:
            class_logits, box_regression, angle_pred = box_predictor_outputs
        else:
            class_logits, box_regression = box_predictor_outputs
            angle_pred = None

        result: List[Dict[str, torch.Tensor]] = []
        losses = {}
        if self.training:
            if labels is None:
                raise ValueError("labels cannot be None")
            if regression_targets is None:
                raise ValueError("regression_targets cannot be None")
            angle_loss_type = getattr(self.box_predictor, 'angle_loss_type', 'direct_regression')
            num_angle_bins = getattr(self.box_predictor, 'num_angle_bins', 36)

            loss_classifier, loss_box_reg, loss_angle = fastrcnn_loss(
                class_logits, box_regression, angle_pred,
                labels, regression_targets, angle_targets,
                angle_loss_type=angle_loss_type,
                num_angle_bins=num_angle_bins,
            )
            losses = {
                "loss_classifier": loss_classifier,
                "loss_box_reg": loss_box_reg,
                "loss_angle": loss_angle
            }
        else:
            boxes, scores, labels, angles = self.postprocess_detections(
                class_logits, box_regression, angle_pred, proposals, image_shapes
            )
            num_images = len(boxes)
            for i in range(num_images):
                result.append(
                    {
                        "boxes": boxes[i],
                        "labels": labels[i],
                        "scores": scores[i],
                        "angles": angles[i],
                    }
                )

        return result, losses