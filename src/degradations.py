import torch
import torchvision.transforms.functional as TF

def apply_temporal_dropout(frames_tensor, dropout_rate=0.3):
    """
    Drops frames by replacing them with black frames (zeros) to maintain 
    the (C, T, H, W) shape required by 3D CNNs.
    """
    T = frames_tensor.shape[1]
    num_to_drop = int(T * dropout_rate)
    if num_to_drop == 0:
        return frames_tensor
    
    drop_indices = torch.randperm(T)[:num_to_drop]
    degraded = frames_tensor.clone()
    degraded[:, drop_indices, :, :] = 0.0
    return degraded

def apply_spatial_degradation(frames_tensor, severity=1):
    """
    Applies center crop and additive Gaussian noise.
    severity 1: 10% border crop + light noise (std=0.01)
    severity 2: 20% border crop + medium noise (std=0.03)
    severity 3: 30% border crop + heavy noise (std=0.05)
    frames_tensor: (C, T, H, W), values in [0, 1]
    """
    C, T, H, W = frames_tensor.shape
    crop_params = {1: 0.1, 2: 0.2, 3: 0.3}
    noise_params = {1: 0.01, 2: 0.03, 3: 0.05}
    
    crop_frac = crop_params[severity]
    noise_std = noise_params[severity]
    
    # 1. Center crop
    new_H, new_W = int(H * (1 - crop_frac)), int(W * (1 - crop_frac))
    degraded = TF.center_crop(frames_tensor, [new_H, new_W])
    
    # 2. Resize back to original H, W to keep model input consistent
    degraded = TF.resize(degraded, [H, W])
    
    # 3. Add Gaussian noise and clamp to valid image range
    noise = torch.randn_like(degraded) * noise_std
    degraded = torch.clamp(degraded + noise, 0.0, 1.0)
    
    return degraded
