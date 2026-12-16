import os
import torch
from torchvision.utils import save_image
from dataset import EgocentricVerbDataset
from degradations import apply_temporal_dropout, apply_spatial_degradation

def visualize_single_clip():
    # 1. Setup paths
    csv_path = "data/epic100_top10verbs_train.csv"
    video_dir = "data/videos/EPIC-KITCHENS" # Adjust if your downloader put it elsewhere
    output_dir = "visual_checks"
    os.makedirs(output_dir, exist_ok=True)

    # 2. Load Dataset (just the first item for testing)
    dataset = EgocentricVerbDataset(csv_path, video_dir, num_frames=8, target_size=(112, 112))
    frames, label, video_id = dataset[0]
    
    print(f"✅ Loaded clip from {video_id}.MP4")
    print(f"   Tensor shape: {frames.shape} (Expected: [3, 8, 112, 112])")
    print(f"   Label: {label.item()}")

    # 3. Apply Degradations
    # Temporal dropout (30% of frames turned to black)
    frames_temporal = apply_temporal_dropout(frames, dropout_rate=0.3)
    
    # Spatial degradation (Severity 2: 20% crop + medium noise)
    frames_spatial = apply_spatial_degradation(frames, severity=2)

    # 4. Save as image grids for visual inspection
    # We save the first 4 frames of the 8-frame clip to keep the image manageable
    num_frames_to_show = 4
    
    save_image(frames[:, :num_frames_to_show], os.path.join(output_dir, f"{video_id}_clean.png"), nrow=num_frames_to_show, normalize=False)
    save_image(frames_temporal[:, :num_frames_to_show], os.path.join(output_dir, f"{video_id}_temporal_dropout.png"), nrow=num_frames_to_show, normalize=False)
    save_image(frames_spatial[:, :num_frames_to_show], os.path.join(output_dir, f"{video_id}_spatial_sev2.png"), nrow=num_frames_to_show, normalize=False)

    print(f"✅ Saved visual checks to {output_dir}/")
    print("   Please open these PNG files to verify the degradations are visible!")

if __name__ == "__main__":
    visualize_single_clip()

