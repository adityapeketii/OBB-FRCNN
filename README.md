# Oriented Bounding Box Detection with Faster R-CNN

This project involves extending a standard Faster R-CNN architecture to predict Oriented Bounding Boxes (OBB) instead of standard axis-aligned boxes. The implementation includes deep visualizations of the Region Proposal Network (RPN) and a comparison between direct angle regression and multi-bin classification for orientation.

## Setup and Installation

This project uses uv for fast, reliable Python package management.

### Install uv:

If you don't have uv installed, run:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Install Dependencies:

Once uv is set up, navigate to the project root and synchronize the environment:

```bash
uv sync
```


### 1. Faster R-CNN Visualizations

- **Objectness Maps**: Visualized how the RPN identifies "object-ness" across different feature map levels as a heatmap video.
- **Proposal Evolution**: Created animations showing how RPN bounding box proposals refine over successive iterations.
- **Anchor Assignments**: Visualized the selection of positive (green) and negative (red) anchors based on IoU overlap with ground truth.
- **ROI Head Refinement**: Plotted the "delta" between RPN proposals and the final ROI Head predictions to see the regression in action.

### 2. Oriented Bounding Box (OBB) Extension

To support oriented boxes, the following architectural changes were made:

- **Head Extension**: Modified the ROI Head to output an additional angle parameter.
- **Angle Prediction Strategies**:
  - Direct Regression: Continuous values for θ.
  - Multi-bin Classification: Discretized angles into fixed step sizes (e.g., 10 or 36 bins).
- **Loss Function**: Integrated an additional angle loss term with a tunable weight factor.
- **Metrics**: Modified the Mean Average Precision (mAP) calculation to account for oriented IoU.

## Results and Insights

### Performance Analysis (Angle Regression)

At higher IoU thresholds, the model's performance drops significantly, highlighting the difficulty of precise orientation alignment.

| IoU threshold | mAP  | Mean Precision | Mean Recall |
|---------------|------|----------------|-------------|
| 0.5           | 0.52 | 0.40           | 0.67        |
| 0.7           | 0.38 | 0.31           | 0.52        |
| 0.9           | 0.11 | 0.09           | 0.18        |

### Regression vs. Discretization

Comparison of angle prediction methods at IoU = 0.5:

| Approach      | Setup    | mAP   |
|---------------|----------|-------|
| Direct Regression | Continuous | 0.520 |
| Multi-bin     | 10 Bins  | 0.517 |
| Multi-bin     | 36 Bins  | 0.531 |

### Key Insights

- **Finer Discretization Wins**: Moving from 10 to 36 bins improved the mAP from 0.517 to 0.531.
- **Classification vs. Regression**: Discretized angle prediction (36 bins) slightly outperformed direct regression, suggesting that treating orientation as a classification task can help the model converge more effectively.
- **Hyperparameter Sensitivity**: The choice of `rpn_post_nms_top_n_train` and `rpn_positive_fraction` significantly impacts the quality of proposals sent to the ROI Head.

## Output Structure

All generated visual results are stored in the following directories:

- **visualize_outputs/**: RPN and ROI Head animations/images.
- **oriented_bbox_results/**: Qualitative OBB results and training curves.
