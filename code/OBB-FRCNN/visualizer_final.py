"""
Visualization script for OBB predictions overlaid with ground truth.
Saves visualizations to outputs folder.
"""

import torch
import argparse
import os
import yaml
import cv2
import numpy as np
from tqdm import tqdm
from torch.utils.data.dataloader import DataLoader

from dataset.st import SceneTextDataset
import detection
from detection.faster_rcnn import FastRCNNPredictor


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def collate_function(data):
    return tuple(zip(*data))


def prepare_targets(targets, device):
    for target in targets:
        target['boxes']  = target['bboxes'].float().to(device)
        target['labels'] = target['labels'].long().to(device)
        target['angles'] = target['angles'].float().to(device)
        del target['bboxes']
    return targets


def rotated_box_to_polygon(box):
    """box = (cx, cy, w, h, angle) → 4 corner points."""
    rect = ((box[0], box[1]), (box[2], box[3]), box[4])
    return cv2.boxPoints(rect)


def convert_to_rotated(boxes, angles):
    """Convert axis-aligned boxes to rotated format."""
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    w  =  boxes[:, 2] - boxes[:, 0]
    h  =  boxes[:, 3] - boxes[:, 1]
    return torch.stack([cx, cy, w, h, angles], dim=1)


def draw_rotated_box(img, box, color, thickness=2, label=None):
    """
    Draw a rotated bounding box on the image.
    box: (cx, cy, w, h, angle)
    color: (B, G, R)
    """
    points = rotated_box_to_polygon(box)
    points = np.int32(points)
    
    # Draw box
    cv2.polylines(img, [points], True, color, thickness)
    
    # Draw label if provided
    if label is not None:
        center = (int(box[0]), int(box[1]))
        cv2.putText(img, label, (center[0], center[1] - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def visualize_batch(images, predictions, targets, output_dir, batch_idx, 
                   score_threshold=0.5):
    """
    Visualize predictions and ground truth for a batch.
    
    Args:
        images: list of image tensors
        predictions: list of prediction dicts (from model)
        targets: list of ground truth dicts
        output_dir: directory to save visualizations
        batch_idx: batch index for naming
        score_threshold: only visualize predictions above this score
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for img_idx, (img, pred, target) in enumerate(zip(images, predictions, targets)):
        # Convert image tensor to numpy and denormalize
        img_np = img.cpu().numpy()
        if img_np.max() <= 1.0:
            img_np = (img_np * 255).astype(np.uint8)
        else:
            img_np = img_np.astype(np.uint8)
        
        # Convert from CHW to HWC if needed
        if img_np.shape[0] == 3:
            img_np = np.transpose(img_np, (1, 2, 0))
        
        # Convert RGB to BGR for OpenCV
        if img_np.shape[2] == 3:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        
        img_vis = img_np.copy()
        
        # Get predictions
        pred_boxes = pred['boxes'].cpu().numpy()
        pred_scores = pred['scores'].cpu().numpy()
        pred_angles = pred['angles'].cpu().numpy()
        
        # Get ground truth (note: after prepare_targets, 'bboxes' becomes 'boxes')
        gt_boxes = target['boxes'].cpu().numpy()
        gt_angles = target['angles'].cpu().numpy()
        
        # Draw ground truth in green
        gt_rotated = convert_to_rotated(
            torch.from_numpy(gt_boxes).float(),
            torch.from_numpy(gt_angles).float()
        ).numpy()
        
        for gt_box in gt_rotated:
            draw_rotated_box(img_vis, gt_box, color=(0, 255, 0), thickness=2, 
                           label="GT")
        
        # Draw predictions in red (only above score threshold)
        for pred_box, score, angle in zip(pred_boxes, pred_scores, pred_angles):
            if score < score_threshold:
                continue
            
            rotated_pred = convert_to_rotated(
                torch.from_numpy(np.array([pred_box])).float(),
                torch.from_numpy(np.array([angle])).float()
            ).numpy()[0]
            
            label = f"Pred: {score:.2f}"
            draw_rotated_box(img_vis, rotated_pred, color=(255, 0, 0), thickness=2, 
                           label=label)
        
        # Add legend
        h, w = img_vis.shape[:2]
        cv2.putText(img_vis, "Green=Ground Truth, Blue=Predictions (score > {})".format(score_threshold), 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(img_vis, f"Batch {batch_idx}, Image {img_idx}", 
                   (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        # Save visualization
        output_path = os.path.join(output_dir, 
                                  f"batch_{batch_idx:03d}_img_{img_idx:03d}.jpg")
        cv2.imwrite(output_path, img_vis)
        print(f"  Saved: {output_path}")


def visualize(model_checkpoint, config_path, output_dir, num_samples=None, 
             score_threshold=0.5, angle_loss_type='direct_regression', 
             num_angle_bins=36):
    """
    Main visualization function.
    
    Args:
        model_checkpoint: path to trained model checkpoint
        config_path: path to config YAML
        output_dir: directory to save visualizations
        num_samples: number of validation samples to visualize (None = all)
        score_threshold: only show predictions above this score
        angle_loss_type: 'direct_regression' or 'multibin'
        num_angle_bins: number of angle bins for multibin classification
    """
    print(f"\n{'='*60}")
    print("  VISUALIZATION: Predictions vs Ground Truth")
    print(f"{'='*60}\n")
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    dataset_config = config['dataset_params']
    
    # Build model
    print("[*] Building model...")
    print(f"    angle_loss_type: {angle_loss_type}")
    print(f"    num_angle_bins: {num_angle_bins}")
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
    
    # Load checkpoint
    print(f"[*] Loading checkpoint: {model_checkpoint}")
    if os.path.exists(model_checkpoint):
        model.load_state_dict(torch.load(model_checkpoint, map_location=device))
        print("    ✓ Checkpoint loaded successfully")
    else:
        print(f"    ✗ Checkpoint not found: {model_checkpoint}")
        return
    
    model.to(device)
    model.eval()
    
    # Load validation dataset
    print("[*] Loading validation dataset...")
    val_dataset = SceneTextDataset('val', root_dir=dataset_config['root_dir'], 
                                   obb2aabb=False)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, 
                           num_workers=4, collate_fn=collate_function)
    print(f"    ✓ Loaded {len(val_dataset)} validation samples")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    print(f"[*] Output directory: {output_dir}\n")
    
    # Visualize
    num_batches = len(val_loader) if num_samples is None else \
                  (num_samples + 3) // 4  # 4 images per batch
    
    with torch.no_grad():
        for batch_idx, (images, targets, _) in enumerate(tqdm(val_loader, 
                                                               total=num_batches)):
            if num_samples is not None and batch_idx * 4 >= num_samples:
                break
            
            targets = prepare_targets(targets, device)
            images_tensor = [im.float().to(device) for im in images]
            
            # Forward pass
            outputs = model(images_tensor)
            
            # Visualize batch
            visualize_batch(images, outputs, targets, output_dir, batch_idx,
                          score_threshold=score_threshold)
    
    print(f"\n{'='*60}")
    print(f"  Visualization complete! Outputs saved to:")
    print(f"  {output_dir}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Visualize OBB predictions overlaid with ground truth'
    )
    parser.add_argument('--checkpoint', type=str, required=False,
                       default='outputs/direct_regression_best.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='config/st.yaml',
                       help='Path to config YAML')
    parser.add_argument('--output', type=str, default='outputs/visualizations',
                       help='Output directory for visualizations')
    parser.add_argument('--num_samples', type=int, default=None,
                       help='Number of samples to visualize (default: all)')
    parser.add_argument('--score_threshold', type=float, default=0.6,
                       help='Score threshold for visualizing predictions')
    parser.add_argument('--angle_loss_type', type=str, default='direct_regression',
                       choices=['direct_regression', 'multibin'],
                       help='Angle loss type used during training')
    parser.add_argument('--num_angle_bins', type=int, default=36,
                       help='Number of angle bins for multibin classification')
    
    args = parser.parse_args()
    
    visualize(args.checkpoint, args.config, args.output, 
             args.num_samples, args.score_threshold,
             args.angle_loss_type, args.num_angle_bins)
