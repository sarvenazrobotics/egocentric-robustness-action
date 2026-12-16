import os
import pandas as pd
import torch
from torch.utils.data import Dataset
import decord
from torchvision import transforms

decord.bridge.set_bridge('torch')

def parse_epic_timestamp(ts_str):
    """
    Converts EPIC-KITCHENS timestamp string (HH:MM:SS.ss or MM:SS.ss) to float seconds.
    """
    if isinstance(ts_str, (int, float)):
        return float(ts_str)
    
    parts = ts_str.split(':')
    if len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + float(s)
    elif len(parts) == 2:
        m, s = parts
        return int(m) * 60 + float(s)
    else:
        raise ValueError(f"Cannot parse timestamp: {ts_str}")

class EgocentricVerbDataset(Dataset):
    def __init__(self, csv_path, video_dir, num_frames=8, target_size=(112, 112)):
        self.df = pd.read_csv(csv_path)
        self.video_dir = video_dir
        self.num_frames = num_frames
        self.target_size = target_size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        video_id = row['video_id']
        video_path = self._find_video(video_id)
        
        vr = decord.VideoReader(video_path)
        fps = vr.get_avg_fps()
        
        # Parse the timestamp strings into float seconds
        start_sec = parse_epic_timestamp(row['start_timestamp'])
        stop_sec = parse_epic_timestamp(row['stop_timestamp'])
        
        start_frame = int(start_sec * fps)
        end_frame = int(stop_sec * fps)
        
        max_frame = len(vr) - 1
        start_frame = max(0, min(start_frame, max_frame))
        end_frame = max(start_frame + 1, min(end_frame, max_frame))
        
        frame_indices = torch.linspace(start_frame, end_frame, self.num_frames).long()
        frames = vr.get_batch(frame_indices).float()
        
        frames = frames.permute(3, 0, 1, 2) / 255.0
        frames = transforms.functional.resize(frames, self.target_size)
        
        label = torch.tensor(row['verb_class'], dtype=torch.long)
        return frames, label, video_id

    def _find_video(self, video_id):
        target_filename = f"{video_id}.MP4"
        for root, _, files in os.walk(self.video_dir):
            if target_filename in files:
                return os.path.join(root, target_filename)
        raise FileNotFoundError(f"Video {target_filename} not found in {self.video_dir}")
