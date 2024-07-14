import torch
import sys
import os

# Add the YOLOv7 directory to the Python path
yolov7_path = '/home/spyne-4090/members/cma/projects/Yolo/yolov7'
sys.path.append(yolov7_path)

from models.yolo import Model

def intersect_dicts(da, db, exclude=()):
    return {k: v for k, v in da.items() if k in db and not any(x in k for x in exclude) and v.shape == db[k].shape}

def transfer_matching_weights(old_weights_path, new_weights_path, output_path, old_cfg, new_cfg):
    # Load the old model
    old_model = Model(cfg=old_cfg)
    old_ckpt = torch.load(old_weights_path, map_location='cpu')
    old_state_dict = old_ckpt['model'].float().state_dict()

    # Load the new model
    new_model = Model(cfg=new_cfg)
    new_ckpt = torch.load(new_weights_path, map_location='cpu')
    new_state_dict = new_ckpt['model'].float().state_dict()

    # Get the intersection of the two state dicts (matching layers)
    transferred_state_dict = intersect_dicts(old_state_dict, new_state_dict)

    # Load the transferred weights into the new model
    new_model.load_state_dict(transferred_state_dict, strict=False)

    # Prepare the checkpoint for saving
    ckpt = {
        'epoch': -1,
        'best_fitness': 0,
        'model': new_model,
        'optimizer': None,
        'wandb_id': None,
        'opt': None,
        'date': None,
    }

    # Save the new model
    torch.save(ckpt, output_path)
    
    print(f"Transferred weights saved to {output_path}")

# Usage
old_weights_path = '/home/spyne-4090/members/cma/projects/Yolo/yolov7/runs/train/exp19/weights/best.pt'
new_weights_path = '/home/spyne-4090/members/cma/projects/Yolo/yolov7/runs/train/exp33/weights/last.pt'
output_path = 'v7x_lastrun.pt'
old_cfg = '/home/spyne-4090/members/cma/projects/Yolo/yolov7/cfg/training/yolov7.yaml'
new_cfg = '/home/spyne-4090/members/cma/projects/Yolo/yolov7/cfg/deploy/yolov7x.yaml'

transfer_matching_weights(old_weights_path, new_weights_path, output_path, old_cfg, new_cfg)