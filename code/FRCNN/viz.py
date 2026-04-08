import numpy as np
import matplotlib.pyplot as plt
import os
import cv2
import imageio.v2 as imageio

# ---------------- CONFIG ----------------
EPOCHS = 20
NUM_FEATURES = 5
NUM_IMAGES = 4
IMAGES_PATH = "outputs/images/"
HYPERPARAM_RANGE = range(1, 3)


# ---------------- UTILS ----------------
def load_arrays(filename):
    """Load multiple appended numpy arrays from file."""
    arrays = []
    with open(filename, "rb") as f:
        while True:
            try:
                arrays.append(np.load(f, allow_pickle=False))
            except EOFError:
                break
    return arrays


def normalize(img):
    denom = img.max() - img.min()
    if denom == 0:
        return img
    return (img - img.min()) / denom


def scale_box(box, width, height):
    box = box.copy()
    box[0] *= width
    box[1] *= height
    box[2] *= width
    box[3] *= height
    return [int(x) for x in box]


def safe_sample(boxes, max_samples=10):
    if len(boxes) == 0:
        return boxes
    step = max(1, len(boxes) // max_samples)
    return boxes[::step]


def create_gif(image_folder, gif_path, num_epochs, img_idx, duration=0.5):
    with imageio.get_writer(gif_path, mode='I', duration=duration) as writer:
        for epoch in range(num_epochs):
            path = f"{image_folder}/epoch_{epoch}_img_{img_idx}.png"
            writer.append_data(imageio.imread(path))


def cleanup_images(folder):
    for file in os.listdir(folder):
        os.remove(os.path.join(folder, file))
    os.rmdir(folder)


# ---------------- OBJECTNESS ----------------
def process_objectness(hyperparam_idx):
    output_folder = f"outputs/{hyperparam_idx}/objectness"
    img_folder = f"{output_folder}/images"
    gif_folder = f"{output_folder}/gifs"

    os.makedirs(img_folder, exist_ok=True)
    os.makedirs(gif_folder, exist_ok=True)

    features = [
        load_arrays(f"{output_folder}/feature_{i}.npy")
        for i in range(NUM_FEATURES)
    ]

    for img_idx in range(NUM_IMAGES):
        base_img = plt.imread(f"{IMAGES_PATH}image_{img_idx}.jpg")
        h, w = base_img.shape[:2]

        for epoch in range(EPOCHS):
            fig, axs = plt.subplots(1, NUM_FEATURES, figsize=(15, 3))

            for i in range(NUM_FEATURES):
                raw = features[i][epoch * NUM_IMAGES + img_idx]
                score_map = normalize(raw)   # float32 in [0, 1]

                # Resize heatmap to match base image
                heatmap_resized = cv2.resize(score_map, (w, h),
                                             interpolation=cv2.INTER_LINEAR)

                # Apply jet colormap → (H, W, 3) uint8
                heatmap_colored = cv2.applyColorMap(
                    (heatmap_resized * 255).astype(np.uint8),
                    cv2.COLORMAP_JET
                )
                heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

                # Blend with original image
                base_uint8 = (base_img * 255).astype(np.uint8) \
                             if base_img.max() <= 1.0 else base_img.astype(np.uint8)
                overlay = cv2.addWeighted(base_uint8, 0.25,
                                          heatmap_colored, 0.75, 0)

                axs[i].imshow(overlay)
                axs[i].axis("off")
                axs[i].set_title(f"Feature {i}", fontsize=9)

            plt.suptitle(f"HP {hyperparam_idx} | Img {img_idx+1} | Epoch {epoch+1}")
            plt.savefig(f"{img_folder}/epoch_{epoch}_img_{img_idx}.png",
                        dpi=120, bbox_inches='tight')
            plt.close()

        create_gif(img_folder,
                   f"{gif_folder}/img_{img_idx}.gif",
                   EPOCHS, img_idx)

        for epoch in range(EPOCHS):
            os.remove(f"{img_folder}/epoch_{epoch}_img_{img_idx}.png")


# ---------------- OBJECT PROPOSALS ----------------
def process_object_proposals(hyperparam_idx):
    output_folder = f"outputs/{hyperparam_idx}/object_proposals"
    img_folder = f"{output_folder}/images"
    gif_folder = f"{output_folder}/gifs"

    os.makedirs(img_folder, exist_ok=True)
    os.makedirs(gif_folder, exist_ok=True)

    boxes = load_arrays(f"{output_folder}/boxes.npy")

    for img_idx in range(NUM_IMAGES):
        base_img = plt.imread(f"{IMAGES_PATH}image_{img_idx}.jpg")
        h, w = base_img.shape[:2]

        for epoch in range(EPOCHS):
            img_bgr = cv2.cvtColor(base_img.copy(), cv2.COLOR_RGB2BGR)

            for box in boxes[epoch * NUM_IMAGES + img_idx][::5]:
                box_scaled = scale_box(box, w, h)
                cv2.rectangle(img_bgr, tuple(box_scaled[:2]),
                              tuple(box_scaled[2:]), (0, 255, 0), 2)

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            plt.imshow(img_rgb)
            plt.axis("off")
            plt.title(f"HP {hyperparam_idx} | Img {img_idx+1} | Epoch {epoch+1}")
            plt.savefig(f"{img_folder}/epoch_{epoch}_img_{img_idx}.png")
            plt.close()

        create_gif(img_folder,
                   f"{gif_folder}/img_{img_idx}.gif",
                   EPOCHS, img_idx)

    cleanup_images(img_folder)


# ---------------- BB ASSIGNMENTS ----------------
def process_bb_assignments(hyperparam_idx):
    output_folder = f"outputs/{hyperparam_idx}/bb_assignments"
    img_folder = f"{output_folder}/images"

    os.makedirs(img_folder, exist_ok=True)

    bg = load_arrays(f"{output_folder}/background_boxes.npy")
    fg = load_arrays(f"{output_folder}/foreground_boxes.npy")
    ig = load_arrays(f"{output_folder}/ignore_boxes.npy")

    for img_idx in range(NUM_IMAGES):
        base_img = plt.imread(f"{IMAGES_PATH}image_{img_idx}.jpg")
        h, w = base_img.shape[:2]

        fig, axs = plt.subplots(1, 3, figsize=(15, 5))

        for boxes, color, ax, title in zip(
            [bg[img_idx], fg[img_idx], ig[img_idx]],
            [(0, 0, 255), (0, 255, 0), (255, 0, 0)],
            axs,
            ["Background", "Foreground", "Ignore"]
        ):
            img_bgr = cv2.cvtColor(base_img.copy(), cv2.COLOR_RGB2BGR)

            for box in safe_sample(boxes):
                box_scaled = scale_box(box, w, h)
                cv2.rectangle(img_bgr, tuple(box_scaled[:2]),
                              tuple(box_scaled[2:]), color, 2)

            ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            ax.set_title(title)
            ax.axis("off")

        plt.suptitle(f"HP {hyperparam_idx} | Img {img_idx+1}")
        plt.savefig(f"{img_folder}/img_{img_idx}.png")
        plt.close()


# ---------------- ROI HEAD ----------------
def compute_iou(box1, box2):
    """Compute IoU between two [x1,y1,x2,y2] boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def process_roi_head(hyperparam_idx):
    output_folder = f"outputs/{hyperparam_idx}/roi_head_outputs"
    img_folder = f"{output_folder}/images"
    gif_folder = f"{output_folder}/gifs"

    os.makedirs(img_folder, exist_ok=True)
    os.makedirs(gif_folder, exist_ok=True)

    preds  = load_arrays(f"{output_folder}/predictions.npy")
    props  = load_arrays(f"{output_folder}/proposals.npy")
    scores = load_arrays(f"{output_folder}/scores.npy")

    for img_idx in range(NUM_IMAGES):
        base_img = plt.imread(f"{IMAGES_PATH}image_{img_idx}.jpg")
        h, w = base_img.shape[:2]

        for epoch in range(EPOCHS):
            img_bgr = cv2.cvtColor(base_img.copy(), cv2.COLOR_RGB2BGR)

            idx = epoch * NUM_IMAGES + img_idx
            n   = min(10, len(props[0]))

            for i in range(n):
                box  = scale_box(props[idx][i], w, h)
                pred = scale_box(preds[idx][i], w, h)
                iou  = compute_iou(box, pred)
                score = scores[idx][i][0]

                cv2.rectangle(img_bgr, tuple(box[:2]), tuple(box[2:]),
                              (255, 80, 0), thickness=3)

                cv2.rectangle(img_bgr, tuple(pred[:2]), tuple(pred[2:]),
                              (0, 220, 50), thickness=4)

                label_score = f"s:{score:.2f}"
                cv2.putText(img_bgr, label_score,
                            (box[0], max(box[1] - 18, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (255, 255, 255), 2, cv2.LINE_AA)

                label_iou = f"IoU:{iou:.2f}"
                cv2.putText(img_bgr, label_iou,
                            (box[0], max(box[1] - 2, 26)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (0, 255, 255), 1, cv2.LINE_AA)

            legend_y = h - 10
            cv2.putText(img_bgr, "Proposal", (5, legend_y - 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 80, 0), 2, cv2.LINE_AA)
            cv2.putText(img_bgr, "Predicted", (5, legend_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 50), 2, cv2.LINE_AA)

            plt.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            plt.axis("off")
            plt.title(f"HP {hyperparam_idx} | Img {img_idx+1} | Epoch {epoch+1}")
            plt.savefig(f"{img_folder}/epoch_{epoch}_img_{img_idx}.png",
                        dpi=120, bbox_inches='tight')
            plt.close()

        create_gif(img_folder,
                   f"{gif_folder}/img_{img_idx}.gif",
                   EPOCHS, img_idx)

    cleanup_images(img_folder)


# ---------------- MAIN ----------------
def main():
    for hp in HYPERPARAM_RANGE:
        print(f"Processing Hyperparam Set {hp}...")

        process_objectness(hp)
        process_object_proposals(hp)
        process_bb_assignments(hp)
        process_roi_head(hp)

    print("All processing completed!")


if __name__ == "__main__":
    main()
