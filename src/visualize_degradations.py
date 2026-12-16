import os
import torch
from torchvision.utils import save_image
from dataset import EgocentricVerbDataset
from degradations import apply_temporal_dropout, apply_spatial_degradation

def to_batch(t):
    """(C, T, H, W) -> (T, C, H, W) so save_image sees frames as a batch of RGB images."""
    return t.permute(1, 0, 2, 3)

def visualize_single_clip():
    csv_path = "data/epic100_top10verbs_train.csv"
    video_dir = "data/videos/EPIC-KITCHENS"
    output_dir = "visual_checks"
    os.makedirs(output_dir, exist_ok=True)

    dataset = EgocentricVerbDataset(csv_path, video_dir, num_frames=8, target_size=(112, 112))
    frames, label, video_id = dataset[0]

    print(f"Loaded {video_id} | shape={tuple(frames.shape)} | label={label.item()}")
    print(f"pixels: min={frames.min():.3f} max={frames.max():.3f} mean={frames.mean():.3f}")

    frames_temporal = apply_temporal_dropout(frames, dropout_rate=0.3)
    frames_spatial = apply_spatial_degradation(frames, severity=2)

    n = 4
    save_image(to_batch(frames)[:n], os.path.join(output_dir, f"{video_id}_clean.png"), nrow=n)
    save_image(to_batch(frames_temporal)[:n], os.path.join(output_dir, f"{video_id}_temporal_dropout.png"), nrow=n)
    save_image(to_batch(frames_spatial)[:n], os.path.join(output_dir, f"{video_id}_spatial_sev2.png"), nrow=n)

    print(f"Saved corrected grids to {output_dir}/")

if __name__ == "__main__":
    visualize_single_clip()
