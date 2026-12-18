import argparse
import os
import pickle
import sys
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from tqdm import tqdm

def predict_on_frames(frames_folder, model_file, input_layer, output_layer, batch_size):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}")

    # Load classes/labels if model checkpoint exists
    classes = None
    if os.path.exists(model_file):
        try:
            checkpoint = torch.load(model_file, map_location=device, weights_only=False)
            if isinstance(checkpoint, dict) and 'classes' in checkpoint:
                classes = checkpoint['classes']
                print(f"Loaded {len(classes)} classes from model: {classes}")
        except Exception as e:
            print(f"Notice loading model checkpoint: {e}")

    # Fallback class discovery if needed
    if not classes:
        classes = sorted([d for d in os.listdir(frames_folder) if os.path.isdir(os.path.join(frames_folder, d))])
        print(f"Discovered classes from folder: {classes}")

    weights = models.Inception_V3_Weights.DEFAULT
    model = models.inception_v3(weights=weights)
    model.aux_logits = False

    # Check output layer mode
    is_global_pool = "GlobalPool" in output_layer or "pool" in output_layer.lower()
    
    if not is_global_pool:
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, len(classes))
        if os.path.exists(model_file):
            try:
                checkpoint = torch.load(model_file, map_location=device, weights_only=False)
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
            except Exception as e:
                print(f"Running pretrained Inception weights: {e}")
        # Append softmax for final_result
        model = nn.Sequential(model, nn.Softmax(dim=1))
    else:
        # Extract 2048-dim feature pooling layer
        model.fc = nn.Identity()

    model = model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    labels_in_dir = sorted([d for d in os.listdir(frames_folder) if os.path.isdir(os.path.join(frames_folder, d))])
    predictions = []

    with torch.no_grad():
        for label_name in labels_in_dir:
            label_path = os.path.join(frames_folder, label_name)
            frame_files = sorted([f for f in os.listdir(label_path) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
            print(f"Predicting on {len(frame_files)} frames of class: {label_name}")

            for i in tqdm(range(0, len(frame_files), batch_size), ascii=True):
                batch_files = frame_files[i:i + batch_size]
                batch_tensors = []
                for fname in batch_files:
                    fpath = os.path.join(label_path, fname)
                    img = Image.open(fpath).convert('RGB')
                    batch_tensors.append(transform(img))

                if not batch_tensors:
                    continue

                batch_t = torch.stack(batch_tensors).to(device)
                outputs = model(batch_t)
                feats = outputs.cpu().numpy()

                for feat in feats:
                    predictions.append([feat.tolist(), label_name])

    return predictions

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("graph", help="graph/model to be executed")
    parser.add_argument("frames_folder", help="Path to folder containing folders of frames of different gestures.")
    parser.add_argument("--input_layer", help="name of input layer", default='Placeholder')
    parser.add_argument("--output_layer", help="name of output layer", default='final_result')
    parser.add_argument('--test', action='store_true', help='passed if frames_folder belongs to test_data')
    parser.add_argument("--batch_size", help="batch Size", default=100)
    args = parser.parse_args()

    model_file = args.graph
    frames_folder = args.frames_folder
    input_layer = args.input_layer
    output_layer = args.output_layer
    batch_size = int(args.batch_size)

    train_or_test = "test" if args.test else "train"
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

    predictions = predict_on_frames(frames_folder, model_file, input_layer, output_layer, batch_size)

    out_layer_name = output_layer.split("/")[-1]
    out_file = f'predicted-frames-{out_layer_name}-{train_or_test}.pkl'
    print(f"Dumping {len(predictions)} predictions to: {out_file}")
    with open(out_file, 'wb') as fout:
        pickle.dump(predictions, fout)

    print("Done.")
