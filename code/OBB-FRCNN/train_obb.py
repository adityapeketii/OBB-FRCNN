import torch
import argparse
import os
import sys
import numpy as np
import yaml
import random
from tqdm import tqdm
import torchvision
from dataset.st import SceneTextDataset
from torch.utils.data.dataloader import DataLoader
import cv2
import json
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime

import detection
from detection.faster_rcnn import FastRCNNPredictor
from detection.anchor_utils import AnchorGenerator

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ------------------------------------------------------------------ #
# Data
# ------------------------------------------------------------------ #

def collate_function(data):
    return tuple(zip(*data))


def prepare_targets(targets, device):
    for target in targets:
        target['boxes']  = target['bboxes'].float().to(device)
        target['labels'] = target['labels'].long().to(device)
        target['angles'] = target['angles'].float().to(device)
        del target['bboxes']
    return targets


# ------------------------------------------------------------------ #
# Geometry helpers
# ------------------------------------------------------------------ #

def rotated_box_to_polygon(box):
    """box = (cx, cy, w, h, angle) → 4 corner points."""
    rect = ((box[0], box[1]), (box[2], box[3]), box[4])
    return cv2.boxPoints(rect)


def rotated_iou(box1, box2):
    poly1 = rotated_box_to_polygon(box1).astype(np.float32)
    poly2 = rotated_box_to_polygon(box2).astype(np.float32)

    area1 = cv2.contourArea(poly1)
    area2 = cv2.contourArea(poly2)

    inter_pts = cv2.intersectConvexConvex(poly1, poly2)[1]
    if inter_pts is None:
        return 0.0

    inter_area = cv2.contourArea(inter_pts)
    union      = area1 + area2 - inter_area
    return inter_area / union if union > 0 else 0.0


def rotated_iou_matrix(pred_boxes, gt_boxes):
    iou_matrix = np.zeros((len(pred_boxes), len(gt_boxes)))
    for i, pb in enumerate(pred_boxes):
        for j, gb in enumerate(gt_boxes):
            iou_matrix[i, j] = rotated_iou(pb, gb)
    return iou_matrix


def convert_to_rotated(boxes, angles):
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    w  =  boxes[:, 2] - boxes[:, 0]
    h  =  boxes[:, 3] - boxes[:, 1]
    return torch.stack([cx, cy, w, h, angles], dim=1)


# ------------------------------------------------------------------ #
# Evaluation
# ------------------------------------------------------------------ #

def compute_map(pred_scores, pred_matches, total_gt):
    indices       = np.argsort(-np.array(pred_scores))
    pred_matches  = np.array(pred_matches)[indices]

    tp = np.cumsum(pred_matches)
    fp = np.cumsum(1 - pred_matches)

    recalls    = tp / (total_gt + 1e-6)
    precisions = tp / (tp + fp + 1e-6)

    recalls    = np.concatenate(([0.], recalls,    [1.]))
    precisions = np.concatenate(([1.], precisions, [0.]))

    for i in range(len(precisions) - 1, 0, -1):
        precisions[i - 1] = max(precisions[i - 1], precisions[i])

    idx = np.where(recalls[1:] != recalls[:-1])[0]
    return np.sum((recalls[idx + 1] - recalls[idx]) * precisions[idx + 1])


def _match_predictions(pred_rot, pred_scores_np, gt_rot, iou_thresh):
    """Greedy matching; returns (matches, scores) lists."""
    iou_mat     = rotated_iou_matrix(pred_rot, gt_rot)
    order       = np.argsort(-pred_scores_np)
    matched_gt  = set()
    matches, scores = [], []

    for idx in order:
        iou_row  = iou_mat[idx]
        best_gt  = np.argmax(iou_row)
        best_iou = iou_row[best_gt]
        hit = best_iou >= iou_thresh and best_gt not in matched_gt
        if hit:
            matched_gt.add(best_gt)
        matches.append(int(hit))
        scores.append(pred_scores_np[idx])

    return matches, scores


def evaluate_rotated(model, dataloader, device,
                     iou_thresh=0.5,
                     map_score_thresh=0.01,
                     scalar_score_thresh=0.5):
    was_training = model.training
    model.eval()

    all_scores, all_matches = [], []
    total_gt = total_tp = total_fp = total_fn = 0
    all_iou_values = []

    with torch.no_grad():
        for ims, targets, _ in dataloader:
            images  = [im.float().to(device) for im in ims]
            outputs = model(images)

            for pred, target in zip(outputs, targets):
                gt_rot   = convert_to_rotated(
                    target['bboxes'].float().to(device),
                    target['angles'].float().to(device)
                ).cpu().numpy()
                total_gt += len(gt_rot)

                pred_boxes  = pred['boxes'].to(device)
                pred_scores = pred['scores'].to(device)
                pred_angles = pred['angles'].to(device)

                # ── mAP pass ─────────────────────────────────────────
                keep_map = pred_scores > map_score_thresh
                if keep_map.any():
                    map_rot    = convert_to_rotated(pred_boxes[keep_map],
                                                    pred_angles[keep_map]).cpu().numpy()
                    map_scores = pred_scores[keep_map].cpu().numpy()
                    m, s       = _match_predictions(map_rot, map_scores, gt_rot, iou_thresh)
                    all_matches.extend(m)
                    all_scores.extend(s)

                # ── Scalar pass ───────────────────────────────────────
                keep_scalar = pred_scores > scalar_score_thresh
                if not keep_scalar.any():
                    total_fn += len(gt_rot)
                    continue

                scalar_rot    = convert_to_rotated(pred_boxes[keep_scalar],
                                                   pred_angles[keep_scalar]).cpu().numpy()
                scalar_scores = pred_scores[keep_scalar].cpu().numpy()
                iou_mat       = rotated_iou_matrix(scalar_rot, gt_rot)
                order         = np.argsort(-scalar_scores)
                matched_gt    = set()

                for idx in order:
                    iou_row  = iou_mat[idx]
                    best_gt  = np.argmax(iou_row)
                    best_iou = iou_row[best_gt]
                    all_iou_values.append(best_iou)
                    if best_iou >= iou_thresh and best_gt not in matched_gt:
                        total_tp += 1
                        matched_gt.add(best_gt)
                    else:
                        total_fp += 1

                total_fn += len(gt_rot) - len(matched_gt)

    ap        = compute_map(all_scores, all_matches, total_gt)
    precision = total_tp / (total_tp + total_fp + 1e-6)
    recall    = total_tp / (total_tp + total_fn + 1e-6)
    mean_iou  = np.mean(all_iou_values) if all_iou_values else 0.0

    model.train() if was_training else model.eval()
    return precision, recall, ap, mean_iou


# ------------------------------------------------------------------ #
# Local plotting / tracking
# ------------------------------------------------------------------ #

class TrainingTracker:
    """Tracks all metrics per epoch and saves plots + a JSON summary."""

    def __init__(self, run_name, save_dir):
        self.run_name = run_name
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # History buffers
        self.epochs        = []
        self.train_losses  = {'rpn_cls': [], 'rpn_loc': [], 'cls': [], 'loc': [], 'angle': [], 'total': []}
        self.val_losses    = {'rpn_cls': [], 'rpn_loc': [], 'cls': [], 'loc': [], 'angle': [], 'total': []}
        self.val_precision = []
        self.val_recall    = []
        self.val_map       = []
        self.val_iou       = []

        # Best-epoch bookkeeping
        self.best_val_loss = float('inf')
        self.best_map      = 0.0
        self.best_epoch    = -1

    # ----------------------------------------------------------------
    def update(self, epoch, train_loss_dict, val_loss_dict, val_metrics):
        self.epochs.append(epoch)

        for k in ['rpn_cls', 'rpn_loc', 'cls', 'loc', 'angle']:
            self.train_losses[k].append(_mean(train_loss_dict[k]))
            self.val_losses[k].append(_mean(val_loss_dict[k]))

        t_total = sum(_mean(v) for v in train_loss_dict.values())
        v_total = sum(_mean(v) for v in val_loss_dict.values())
        self.train_losses['total'].append(t_total)
        self.val_losses['total'].append(v_total)

        self.val_precision.append(val_metrics['precision'])
        self.val_recall.append(val_metrics['recall'])
        self.val_map.append(val_metrics['map'])
        self.val_iou.append(val_metrics['iou'])

        if val_metrics['map'] > self.best_map:
            self.best_map   = val_metrics['map']
            self.best_epoch = epoch

    # ----------------------------------------------------------------
    def save_plots(self):
        """Generate individual plots for different metric categories."""
        epochs = self.epochs

        # Plot 1: RPN Losses
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(epochs, self.train_losses['rpn_cls'], color='#4C72B0', marker='o', markersize=4, label='RPN Cls (Train)')
        ax.plot(epochs, self.val_losses['rpn_cls'], color='#DD8452', marker='s', markersize=4, label='RPN Cls (Val)', linestyle='--')
        ax.plot(epochs, self.train_losses['rpn_loc'], color='#55A868', marker='o', markersize=4, label='RPN Loc (Train)')
        ax.plot(epochs, self.val_losses['rpn_loc'], color='#C44E52', marker='s', markersize=4, label='RPN Loc (Val)', linestyle='--')
        ax.set_title('RPN Losses', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plot_path = os.path.join(self.save_dir, f"{self.run_name}_01_rpn_losses.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  [Tracker] Plot saved → {plot_path}")

        # Plot 2: FRCNN Losses
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(epochs, self.train_losses['cls'], color='#8172B2', marker='o', markersize=4, label='FRCNN Cls (Train)')
        ax.plot(epochs, self.val_losses['cls'], color='#937860', marker='s', markersize=4, label='FRCNN Cls (Val)', linestyle='--')
        ax.plot(epochs, self.train_losses['loc'], color='#DA8BC3', marker='o', markersize=4, label='FRCNN Loc (Train)')
        ax.plot(epochs, self.val_losses['loc'], color='#8C8C8C', marker='s', markersize=4, label='FRCNN Loc (Val)', linestyle='--')
        ax.set_title('FRCNN Losses', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plot_path = os.path.join(self.save_dir, f"{self.run_name}_02_frcnn_losses.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  [Tracker] Plot saved → {plot_path}")

        # Plot 3: Angle Loss
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(epochs, self.train_losses['angle'], color='#CCB974', marker='o', markersize=4, label='Angle Loss (Train)')
        ax.plot(epochs, self.val_losses['angle'], color='#64B5CD', marker='s', markersize=4, label='Angle Loss (Val)', linestyle='--')
        ax.set_title('Angle Prediction Loss', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plot_path = os.path.join(self.save_dir, f"{self.run_name}_03_angle_loss.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  [Tracker] Plot saved → {plot_path}")

        # Plot 4: Validation Metrics (mAP, Precision, Recall)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(epochs, self.val_map, color='#3498db', marker='o', markersize=5, label='mAP', linewidth=2)
        ax.plot(epochs, self.val_precision, color='#e74c3c', marker='s', markersize=5, label='Precision', linestyle='--', linewidth=2)
        ax.plot(epochs, self.val_recall, color='#2ecc71', marker='^', markersize=5, label='Recall', linestyle=':', linewidth=2)
        ax.plot(epochs, self.val_iou, color='#f39c12', marker='D', markersize=5, label='Mean IoU', linestyle='-.', linewidth=2)
        best_idx = self.epochs.index(self.best_epoch) if self.best_epoch in self.epochs else -1
        if best_idx >= 0:
            ax.axvline(x=self.best_epoch, color='purple', linestyle=':', alpha=0.6, linewidth=2, label=f'Best mAP (epoch {self.best_epoch})')
        ax.set_title('Validation Metrics', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Score')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
        plot_path = os.path.join(self.save_dir, f"{self.run_name}_04_metrics.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  [Tracker] Plot saved → {plot_path}")

        # Plot 5: Total Loss
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(epochs, self.train_losses['total'], color='#2ecc71', marker='o', markersize=4, label='Total Loss (Train)', linewidth=2)
        ax.plot(epochs, self.val_losses['total'], color='#e74c3c', marker='s', markersize=4, label='Total Loss (Val)', linestyle='--', linewidth=2)
        ax.set_title('Total Loss', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plot_path = os.path.join(self.save_dir, f"{self.run_name}_05_total_loss.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  [Tracker] Plot saved → {plot_path}")

    # ----------------------------------------------------------------
    def save_json(self):
        summary = {
            "run_name":   self.run_name,
            "timestamp":  datetime.now().isoformat(),
            "best_map":   self.best_map,
            "best_epoch": self.best_epoch,
            "final": {
                "map":       self.val_map[-1]       if self.val_map       else None,
                "precision": self.val_precision[-1] if self.val_precision else None,
                "recall":    self.val_recall[-1]    if self.val_recall    else None,
                "val_loss":  self.val_losses['total'][-1] if self.val_losses['total'] else None,
            },
            "history": {
                "epochs":        self.epochs,
                "train_losses":  self.train_losses,
                "val_losses":    self.val_losses,
                "val_map":       self.val_map,
                "val_precision": self.val_precision,
                "val_recall":    self.val_recall,
                "val_iou":       self.val_iou,
            }
        }
        json_path = os.path.join(self.save_dir, f"{self.run_name}_metrics.json")
        with open(json_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"  [Tracker] Metrics saved → {json_path}")

    # ----------------------------------------------------------------
    def print_final_summary(self):
        print("\n" + "="*50)
        print(f"  FINAL TRAINING SUMMARY — {self.run_name}")
        print("="*50)
        print(f"  Best mAP       : {self.best_map:.4f}  (epoch {self.best_epoch})")
        print(f"  Final mAP      : {self.val_map[-1]:.4f}")
        print(f"  Final Precision: {self.val_precision[-1]:.4f}")
        print(f"  Final Recall   : {self.val_recall[-1]:.4f}")
        print(f"  Final Mean IoU : {self.val_iou[-1]:.4f}")
        best_loss_epoch = self.epochs[self.val_losses['total'].index(min(self.val_losses['total']))]
        print(f"  Best Val Loss  : {min(self.val_losses['total']):.4f}  (epoch {best_loss_epoch})")
        print(f"  Final Val Loss : {self.val_losses['total'][-1]:.4f}")
        print("="*50 + "\n")


# ------------------------------------------------------------------ #
# Logging helpers
# ------------------------------------------------------------------ #

def _mean(lst):
    return np.mean(lst) if lst else 0.0


def log_epoch(i, train_losses, val_losses, val_metrics):
    print(
        f"[Epoch {i+1}] Train => "
        f"RPN Cls: {_mean(train_losses['rpn_cls']):.4f} | "
        f"RPN Loc: {_mean(train_losses['rpn_loc']):.4f} | "
        f"FRCNN Cls: {_mean(train_losses['cls']):.4f} | "
        f"FRCNN Loc: {_mean(train_losses['loc']):.4f} | "
        f"Angle: {_mean(train_losses['angle']):.4f}"
    )
    print(
        f"[Epoch {i+1}] Val   => "
        f"RPN Cls: {_mean(val_losses['rpn_cls']):.4f} | "
        f"RPN Loc: {_mean(val_losses['rpn_loc']):.4f} | "
        f"FRCNN Cls: {_mean(val_losses['cls']):.4f} | "
        f"FRCNN Loc: {_mean(val_losses['loc']):.4f} | "
        f"Angle: {_mean(val_losses['angle']):.4f} | "
        f"Total: {sum(_mean(v) for v in val_losses.values()):.4f} | "
        f"Precision: {val_metrics['precision']:.4f} | "
        f"Recall: {val_metrics['recall']:.4f} | "
        f"mAP: {val_metrics['map']:.4f} | "
        f"Mean IoU: {val_metrics['iou']:.4f}"
    )


def _empty_loss_dict():
    return {'rpn_cls': [], 'rpn_loc': [], 'cls': [], 'loc': [], 'angle': []}


def _append_losses(d, batch_losses):
    d['rpn_cls'].append(batch_losses['loss_objectness'].item())
    d['rpn_loc'].append(batch_losses['loss_rpn_box_reg'].item())
    d['cls'].append(batch_losses['loss_classifier'].item())
    d['loc'].append(batch_losses['loss_box_reg'].item())
    d['angle'].append(batch_losses['loss_angle'].item())


def _total_val_loss(val_losses):
    return sum(_mean(v) for v in val_losses.values())


# ------------------------------------------------------------------ #
# Model
# ------------------------------------------------------------------ #

def build_model(dataset_config, angle_loss_type, num_angle_bins):
    model = detection.fasterrcnn_resnet50_fpn(
        pretrained=True, min_size=600, max_size=1000
    )
    model.roi_heads.box_predictor = FastRCNNPredictor(
        model.roi_heads.box_predictor.cls_score.in_features,
        num_classes=dataset_config['num_classes'],
        predict_angle=True,
        angle_loss_type=angle_loss_type,
        num_angle_bins=num_angle_bins,
    )
    return model


# ------------------------------------------------------------------ #
# Train
# ------------------------------------------------------------------ #

def train(args):
    with open(args.config_path, 'r') as f:
        config = yaml.safe_load(f)
    print(config)

    angle_loss_type   = args.angle_loss_type
    num_angle_bins    = args.num_angle_bins
    angle_loss_weight = args.angle_loss_weight

    temp_name = angle_loss_type
    if angle_loss_type == 'multibin':
        temp_name += f"_{num_angle_bins}bins"

    run_name = f"fasterrcnn_obb_{temp_name}"

    dataset_config = config['dataset_params']
    train_config   = config['train_params']

    # Seeding
    seed = train_config['seed']
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device == 'cuda':
        torch.cuda.manual_seed_all(seed)

    # Datasets
    train_loader = DataLoader(
        SceneTextDataset('train', root_dir=dataset_config['root_dir'], obb2aabb=False),
        batch_size=4, shuffle=True, num_workers=4, collate_fn=collate_function
    )
    val_loader = DataLoader(
        SceneTextDataset('val', root_dir=dataset_config['root_dir'], obb2aabb=False),
        batch_size=4, shuffle=False, num_workers=4, collate_fn=collate_function
    )

    # Model & optimizer
    model = build_model(dataset_config, angle_loss_type, num_angle_bins)
    model.train().to(device)

    task_dir  = train_config['task_name']
    plots_dir = os.path.join(task_dir, 'plots', run_name)
    os.makedirs(task_dir,  exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    optimizer = torch.optim.SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4, weight_decay=5e-5, momentum=0.9
    )

    best_val_loss = float('inf')
    ckpt_path     = os.path.join(task_dir, f"{temp_name}_{train_config['ckpt_name']}")

    tracker = TrainingTracker(run_name, plots_dir)

    for epoch in range(train_config['num_epochs']):

        # ── Training ──────────────────────────────────────────────────
        train_losses = _empty_loss_dict()
        for ims, targets, _ in tqdm(train_loader, desc=f"epoch {epoch+1}/{train_config['num_epochs']}"):
            targets = prepare_targets(targets, device)
            images  = [im.float().to(device) for im in ims]

            optimizer.zero_grad()
            batch_losses = model(images, targets)

            loss = (batch_losses['loss_classifier']
                  + batch_losses['loss_box_reg']
                  + batch_losses['loss_rpn_box_reg']
                  + batch_losses['loss_objectness']
                  + angle_loss_weight * batch_losses['loss_angle'])
            loss.backward()
            optimizer.step()

            _append_losses(train_losses, batch_losses)

        # ── Validation ────────────────────────────────────────────────
        val_losses = _empty_loss_dict()
        with torch.no_grad():
            for ims, targets, _ in tqdm(val_loader, desc=f"  val {epoch+1}/{train_config['num_epochs']}"):
                targets = prepare_targets(targets, device)
                images  = [im.float().to(device) for im in ims]
                _append_losses(val_losses, model(images, targets))

        val_total = _total_val_loss(val_losses)

        # ── Metrics ───────────────────────────────────────────────────
        precision, recall, map_score, mean_iou = evaluate_rotated(model, val_loader, device)
        val_metrics = {'precision': precision, 'recall': recall, 'map': map_score, 'iou': mean_iou}

        # ── Checkpoint ────────────────────────────────────────────────
        if val_total < best_val_loss:
            print(f"Val loss improved {best_val_loss:.4f} → {val_total:.4f}. Saving...")
            best_val_loss = val_total
            torch.save(model.state_dict(), ckpt_path)
        else:
            print(f"Val loss did not improve from {best_val_loss:.4f}")

        log_epoch(epoch, train_losses, val_losses, val_metrics)

        # ── Track ─────────────────────────────────────────────────────
        tracker.update(epoch + 1, train_losses, val_losses, val_metrics)
        tracker.save_plots()   # update all plots during training
        tracker.save_json()

    tracker.print_final_summary()
    print('Done Training...')


# ------------------------------------------------------------------ #
# Entry point
# ------------------------------------------------------------------ #

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Faster R-CNN OBB training')
    parser.add_argument('--config',            dest='config_path',      default='config/st.yaml', type=str)
    parser.add_argument('--angle_loss_type',   type=str,                default='direct_regression',
                        choices=['direct_regression', 'multibin'])
    parser.add_argument('--num_angle_bins',    type=int,                default=36)
    parser.add_argument('--angle_loss_weight', type=float,              default=1.0)
    args = parser.parse_args()

    train(args)