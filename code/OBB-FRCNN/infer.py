"""
Inference script for Oriented Bounding Box predictions with Fast R-CNN.
Loads a trained model and visualizes predictions on test images.
"""

import torch
import argparse
import os
import yaml
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches

import detection
from detection.faster_rcnn import FastRCNNOBBPredictor
from viz import FasterRCNNVisualizer

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_image(image_path):
    """Load image and convert to tensor."""
    image = Image.open(image_path).convert('RGB')
    image_tensor = torch.from_numpy(np.array(image)).float() / 255.0  # Normalize to [0, 1]
    image_tensor = image_tensor.permute(2, 0, 1)  # CHW format
    return image_tensor, image


def draw_predictions(image_np, boxes, angles, scores, class_names=None, score_thresh=0.0, save_path=None):
    """
    Draw oriented bounding boxes on image.
    
    Args:
        image_np (np.ndarray): Image in RGB format [H, W, 3]
        boxes (list or Tensor): Bounding boxes [N, 4] in xyxy format
        angles (list or Tensor): Angles [N] in degrees
        scores (list or Tensor): Confidence scores [N]
        class_names (dict): Class ID to name mapping
        score_thresh (float): Minimum confidence score to display
        save_path (str): Path to save the visualization
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.imshow(image_np)
    
    if isinstance(boxes, torch.Tensor):
        boxes = boxes.cpu().numpy()
    if isinstance(angles, torch.Tensor):
        angles = angles.cpu().numpy()
    if isinstance(scores, torch.Tensor):
        scores = scores.cpu().numpy()
    
    num_boxes = len(boxes)
    colors = plt.cm.rainbow(np.linspace(0, 1, max(num_boxes, 1)))
    
    for box_idx in range(num_boxes):
        if scores[box_idx] < score_thresh:
            continue
        
        x1, y1, x2, y2 = boxes[box_idx]
        angle = angles[box_idx]
        score = scores[box_idx]
        
        # Draw rotated bounding box
        width = x2 - x1
        height = y2 - y1
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        
        # Create rotated rectangle (for now just draw the axis-aligned box with angle annotation)
        rect = patches.Rectangle(
            (x1, y1), width, height,
            linewidth=2.5, edgecolor=colors[box_idx], facecolor='none', alpha=0.9
        )
        ax.add_patch(rect)
        
        # Add score and angle annotations
        label_text = f'θ={angle:.1f}°\nconf={score:.3f}'
        ax.text(x1, y1 - 15, label_text, color=colors[box_idx], fontsize=9, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Draw rotation indicator (small line from center)
        rad = np.radians(angle)
        line_length = max(width, height) / 4
        end_x = center_x + line_length * np.cos(rad)
        end_y = center_y + line_length * np.sin(rad)
        ax.plot([center_x, end_x], [center_y, end_y], color=colors[box_idx], linewidth=2, linestyle='--', alpha=0.7)
    
    ax.set_title(f'Oriented Bounding Box Predictions\n({num_boxes} detections)', fontsize=14, fontweight='bold')
    ax.axis('off')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to: {save_path}")
    
    plt.tight_layout()
    return fig


def inference(args):
    """Run inference on test images."""
    
    # Load config
    with open(args.config_path, 'r') as file:
        config = yaml.safe_load(file)
    
    dataset_config = config['dataset_params']
    train_config = config['train_params']
    angle_loss_type = train_config.get('angle_loss_type', 'direct_regression')
    num_angle_bins = train_config.get('num_angle_bins', 36)
    
    print(f"Loading model with angle_loss_type='{angle_loss_type}', num_angle_bins={num_angle_bins}")
    
    # Create model
    faster_rcnn_model = detection.fasterrcnn_resnet50_fpn(
        pretrained=False,
        num_classes=dataset_config['num_classes'],
        min_size=600,
        max_size=1000
    )
    
    # Replace box predictor
    faster_rcnn_model.roi_heads.box_predictor = FastRCNNOBBPredictor(
        faster_rcnn_model.roi_heads.box_predictor.cls_score.in_features,
        num_classes=dataset_config['num_classes'],
        angle_loss_type=angle_loss_type,
        num_angle_bins=num_angle_bins
    )
    
    # Load checkpoint
    checkpoint_path = args.checkpoint
    if not os.path.exists(checkpoint_path):
        checkpoint_path = os.path.join(train_config['task_name'], 'tv_frcnn_r50fpn_' + train_config['ckpt_name'])
    
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return
    
    print(f"Loading checkpoint from: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location=device)
    faster_rcnn_model.load_state_dict(state_dict)
    
    faster_rcnn_model.eval()
    faster_rcnn_model.to(device)
    
    # Process images
    image_paths = []
    if args.image:
        image_paths = [args.image]
    elif args.image_dir:
        image_dir = args.image_dir
        for img_file in os.listdir(image_dir):
            if img_file.endswith(('.jpg', '.jpeg', '.png')):
                image_paths.append(os.path.join(image_dir, img_file))
    
    os.makedirs(args.output_dir, exist_ok=True)
    visualizer = FasterRCNNVisualizer(output_dir=args.output_dir)
    
    print(f"Processing {len(image_paths)} images...")
    
    with torch.no_grad():
        for img_idx, image_path in enumerate(image_paths):
            print(f"  [{img_idx + 1}/{len(image_paths)}] Processing: {image_path}")
            
            # Load image
            try:
                image_tensor, image_pil = load_image(image_path)
            except Exception as e:
                print(f"    Error loading image: {e}")
                continue
            
            # Inference
            image_tensor = image_tensor.unsqueeze(0).to(device)
            predictions = faster_rcnn_model([image_tensor.squeeze(0)])
            
            pred = predictions[0]
            boxes = pred['boxes']
            angles = pred['angles']
            scores = pred['scores']
            labels = pred['labels']
            
            # Draw predictions
            image_np = np.array(image_pil)
            output_filename = os.path.basename(image_path).split('.')[0] + '_predictions.png'
            output_path = os.path.join(args.output_dir, output_filename)
            
            draw_predictions(
                image_np, boxes, angles, scores,
                score_thresh=args.score_thresh,
                save_path=output_path
            )
            plt.close()
            
            # Print detection results
            print(f"    Detections: {len(boxes)}")
            for det_idx in range(len(boxes)):
                if scores[det_idx] >= args.score_thresh:
                    x1, y1, x2, y2 = boxes[det_idx]
                    angle = angles[det_idx].item() if torch.is_tensor(angles[det_idx]) else angles[det_idx]
                    score = scores[det_idx].item()
                    print(f"      [{det_idx}] Box: ({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}), " + \
                          f"Angle: {angle:.2f}°, Score: {score:.4f}")
    
    print(f"\nInference completed! Results saved to: {args.output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Inference with Oriented Bounding Boxes')
    parser.add_argument('--config', dest='config_path', default='config/st.yaml', type=str,
                        help='Path to config file')
    parser.add_argument('--checkpoint', default='', type=str,
                        help='Path to model checkpoint (if not provided, uses config path)')
    parser.add_argument('--image', default='', type=str,
                        help='Path to single image file for inference')
    parser.add_argument('--image-dir', default='', type=str,
                        help='Path to directory containing images for batch inference')
    parser.add_argument('--output-dir', default='inference_results', type=str,
                        help='Path to save inference results')
    parser.add_argument('--score-thresh', default=0.5, type=float,
                        help='Confidence threshold for displaying detections')
    
    args = parser.parse_args()
    
    if not args.image and not args.image_dir:
        print("Error: Provide either --image or --image-dir")
        parser.print_help()
        exit(1)
    
    inference(args)

    #   {
    #       'person' : [[x1, y1, x2, y2], ...],
    #       'car' : [[x1, y1, x2, y2], ...]
    #   },
    #   {gt_boxes_img_2},
    #   ...
    #   {gt_boxes_img_N},
    # ]

    gt_labels = {cls_key for im_gt in gt_boxes for cls_key in im_gt.keys()}
    gt_labels = sorted(gt_labels)
    all_aps = {}
    # average precisions for ALL classes
    aps = []
    for idx, label in enumerate(gt_labels):
        # Get detection predictions of this class
        cls_dets = [
            [im_idx, im_dets_label] for im_idx, im_dets in enumerate(det_boxes)
            if label in im_dets for im_dets_label in im_dets[label]
        ]

        # cls_dets = [
        #   (0, [x1_0, y1_0, x2_0, y2_0, score_0]),
        #   ...
        #   (0, [x1_M, y1_M, x2_M, y2_M, score_M]),
        #   (1, [x1_0, y1_0, x2_0, y2_0, score_0]),
        #   ...
        #   (1, [x1_N, y1_N, x2_N, y2_N, score_N]),
        #   ...
        # ]

        # Sort them by confidence score
        cls_dets = sorted(cls_dets, key=lambda k: -k[1][-1])

        # For tracking which gt boxes of this class have already been matched
        gt_matched = [[False for _ in im_gts[label]] for im_gts in gt_boxes]
        # Number of gt boxes for this class for recall calculation
        num_gts = sum([len(im_gts[label]) for im_gts in gt_boxes])
        tp = [0] * len(cls_dets)
        fp = [0] * len(cls_dets)

        # For each prediction
        for det_idx, (im_idx, det_pred) in enumerate(cls_dets):
            # Get gt boxes for this image and this label
            im_gts = gt_boxes[im_idx][label]
            max_iou_found = -1
            max_iou_gt_idx = -1

            # Get best matching gt box
            for gt_box_idx, gt_box in enumerate(im_gts):
                gt_box_iou = get_iou(det_pred[:-1], gt_box)
                if gt_box_iou > max_iou_found:
                    max_iou_found = gt_box_iou
                    max_iou_gt_idx = gt_box_idx
            # TP only if iou >= threshold and this gt has not yet been matched
            if max_iou_found < iou_threshold or gt_matched[im_idx][max_iou_gt_idx]:
                fp[det_idx] = 1
            else:
                tp[det_idx] = 1
                # If tp then we set this gt box as matched
                gt_matched[im_idx][max_iou_gt_idx] = True
        # Cumulative tp and fp
        tp = np.cumsum(tp)
        fp = np.cumsum(fp)

        eps = np.finfo(np.float32).eps
        recalls = tp / np.maximum(num_gts, eps)
        precisions = tp / np.maximum((tp + fp), eps)

        if method == 'area':
            recalls = np.concatenate(([0.0], recalls, [1.0]))
            precisions = np.concatenate(([0.0], precisions, [0.0]))

            # Replace precision values with recall r with maximum precision value
            # of any recall value >= r
            # This computes the precision envelope
            for i in range(precisions.size - 1, 0, -1):
                precisions[i - 1] = np.maximum(precisions[i - 1], precisions[i])
            # For computing area, get points where recall changes value
            i = np.where(recalls[1:] != recalls[:-1])[0]
            # Add the rectangular areas to get ap
            ap = np.sum((recalls[i + 1] - recalls[i]) * precisions[i + 1])
        elif method == 'interp':
            ap = 0.0
            for interp_pt in np.arange(0, 1 + 1E-3, 0.1):
                # Get precision values for recall values >= interp_pt
                prec_interp_pt = precisions[recalls >= interp_pt]

                # Get max of those precision values
                prec_interp_pt = prec_interp_pt.max() if prec_interp_pt.size > 0.0 else 0.0
                ap += prec_interp_pt
            ap = ap / 11.0
        else:
            raise ValueError('Method can only be area or interp')
        if num_gts > 0:
            aps.append(ap)
            all_aps[label] = ap
        else:
            all_aps[label] = np.nan
    # compute mAP at provided iou threshold
    mean_ap = sum(aps) / len(aps)
    return mean_ap, all_aps


def load_model_and_dataset(args):
    # Read the config file #
    with open(args.config_path, 'r') as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            print(exc)
    print(config)
    ########################

    dataset_config = config['dataset_params']
    model_config = config['model_params']
    train_config = config['train_params']

    seed = train_config['seed']
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device == 'cuda':
        torch.cuda.manual_seed_all(seed)

    st = SceneTextDataset('test', root_dir=dataset_config['root_dir'])
    test_dataset = DataLoader(st, batch_size=1, shuffle=False)

    faster_rcnn_model = detection.fasterrcnn_resnet50_fpn(pretrained=True,
                                                            min_size=600,
                                                            max_size=1000,
                                                            box_score_thresh=0.7,
    )
    faster_rcnn_model.roi_heads.box_predictor = FastRCNNPredictor(
        faster_rcnn_model.roi_heads.box_predictor.cls_score.in_features,
        num_classes=dataset_config['num_classes'])

    faster_rcnn_model.eval()
    faster_rcnn_model.to(device)
    faster_rcnn_model.load_state_dict(torch.load(os.path.join(train_config['task_name'],
                                                                'tv_frcnn_r50fpn_' + train_config['ckpt_name']),
                                                    map_location=device))

    return faster_rcnn_model, st, test_dataset


def infer(args):
    output_dir = 'samples_tv_r50fpn'
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)
    faster_rcnn_model, voc, test_dataset = load_model_and_dataset(args)

    for sample_count in tqdm(range(10)):
        random_idx = random.randint(0, len(voc))
        im, target, fname = voc[random_idx]
        im = im.unsqueeze(0).float().to(device)

        gt_im = cv2.imread(fname)
        gt_im_copy = gt_im.copy()

        # Saving images with ground truth boxes
        for idx, box in enumerate(target['bboxes']):
            x1, y1, x2, y2 = box.detach().cpu().numpy()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            cv2.rectangle(gt_im, (x1, y1), (x2, y2), thickness=2, color=[0, 255, 0])
            cv2.rectangle(gt_im_copy, (x1, y1), (x2, y2), thickness=2, color=[0, 255, 0])
            text = voc.idx2label[target['labels'][idx].detach().cpu().item()]
            text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, 1, 1)
            text_w, text_h = text_size
            cv2.rectangle(gt_im_copy, (x1, y1), (x1 + 10 + text_w, y1 + 10 + text_h), [255, 255, 255], -1)
            cv2.putText(gt_im, text=voc.idx2label[target['labels'][idx].detach().cpu().item()],
                        org=(x1 + 5, y1 + 15),
                        thickness=1,
                        fontScale=1,
                        color=[0, 0, 0],
                        fontFace=cv2.FONT_HERSHEY_PLAIN)
            cv2.putText(gt_im_copy, text=text,
                        org=(x1 + 5, y1 + 15),
                        thickness=1,
                        fontScale=1,
                        color=[0, 0, 0],
                        fontFace=cv2.FONT_HERSHEY_PLAIN)
        cv2.addWeighted(gt_im_copy, 0.7, gt_im, 0.3, 0, gt_im)
        cv2.imwrite('{}/output_frcnn_gt_{}.png'.format(output_dir, sample_count), gt_im)

        # Getting predictions from trained model
        frcnn_output = faster_rcnn_model(im, None)[0]
        boxes = frcnn_output['boxes']
        labels = frcnn_output['labels']
        scores = frcnn_output['scores']
        im = cv2.imread(fname)
        im_copy = im.copy()

        # Saving images with predicted boxes
        for idx, box in enumerate(boxes):
            x1, y1, x2, y2 = box.detach().cpu().numpy()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cv2.rectangle(im, (x1, y1), (x2, y2), thickness=2, color=[0, 0, 255])
            cv2.rectangle(im_copy, (x1, y1), (x2, y2), thickness=2, color=[0, 0, 255])
            text = '{} : {:.2f}'.format(voc.idx2label[labels[idx].detach().cpu().item()],
                                        scores[idx].detach().cpu().item())
            text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, 1, 1)
            text_w, text_h = text_size
            cv2.rectangle(im_copy, (x1, y1), (x1 + 10 + text_w, y1 + 10 + text_h), [255, 255, 255], -1)
            cv2.putText(im, text=text,
                        org=(x1 + 5, y1 + 15),
                        thickness=1,
                        fontScale=1,
                        color=[0, 0, 0],
                        fontFace=cv2.FONT_HERSHEY_PLAIN)
            cv2.putText(im_copy, text=text,
                        org=(x1 + 5, y1 + 15),
                        thickness=1,
                        fontScale=1,
                        color=[0, 0, 0],
                        fontFace=cv2.FONT_HERSHEY_PLAIN)
        cv2.addWeighted(im_copy, 0.7, im, 0.3, 0, im)
        cv2.imwrite('{}/output_frcnn_{}.jpg'.format(output_dir, sample_count), im)


def evaluate_map(args):
    faster_rcnn_model, voc, test_dataset = load_model_and_dataset(args)
    gts = []
    preds = []
    for im, target, fname in tqdm(test_dataset):
        im_name = fname
        im = im.float().to(device)
        target_boxes = target['bboxes'].float().to(device)[0]
        target_labels = target['labels'].long().to(device)[0]
        frcnn_output = faster_rcnn_model(im, None)[0]

        boxes = frcnn_output['boxes']
        labels = frcnn_output['labels']
        scores = frcnn_output['scores']

        pred_boxes = {}
        gt_boxes = {}
        for label_name in voc.label2idx:
            pred_boxes[label_name] = []
            gt_boxes[label_name] = []

        for idx, box in enumerate(boxes):
            x1, y1, x2, y2 = box.detach().cpu().numpy()
            label = labels[idx].detach().cpu().item()
            score = scores[idx].detach().cpu().item()
            label_name = voc.idx2label[label]
            pred_boxes[label_name].append([x1, y1, x2, y2, score])
        for idx, box in enumerate(target_boxes):
            x1, y1, x2, y2 = box.detach().cpu().numpy()
            label = target_labels[idx].detach().cpu().item()
            label_name = voc.idx2label[label]
            gt_boxes[label_name].append([x1, y1, x2, y2])

        gts.append(gt_boxes)
        preds.append(pred_boxes)

    mean_ap, all_aps = compute_map(preds, gts, method='interp')
    print('Class Wise Average Precisions')
    for idx in range(len(voc.idx2label)):
        print('AP for class {} = {:.4f}'.format(voc.idx2label[idx], all_aps[voc.idx2label[idx]]))
    print('Mean Average Precision : {:.4f}'.format(mean_ap))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Arguments for inference using torchvision code faster rcnn')
    parser.add_argument('--config', dest='config_path',
                        default='config/st.yaml', type=str)
    parser.add_argument('--evaluate', dest='evaluate',
                        default=False, type=bool)
    parser.add_argument('--infer_samples', dest='infer_samples',
                        default=True, type=bool)
    args = parser.parse_args()
    
    if args.infer_samples:
        infer(args)
    else:
        print('Not Inferring for samples as `infer_samples` argument is False')

    if args.evaluate:
        evaluate_map(args)
    else:
        print('Not Evaluating as `evaluate` argument is False')