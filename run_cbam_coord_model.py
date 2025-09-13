#!/usr/bin/env python3
"""
Demo script to run YOLO11 with CBAM in neck and CoordAttention in backbone.

This script demonstrates:
1. Model loading with custom configuration
2. Training on a sample dataset
3. Inference/prediction
4. Model validation
"""

import sys
import os
from pathlib import Path

# Add the ultralytics path
sys.path.insert(0, '/Users/hemasurya/Desktop/cadsssss/se_layer/ultralytics')

from ultralytics import YOLO
import torch

def main():
    print("🚀 YOLO11 with CBAM + CoordAttention Demo")
    print("=" * 50)
    
    # Path to our custom model configuration
    model_config = '/Users/hemasurya/Desktop/cadsssss/se_layer/ultralytics/ultralytics/cfg/models/11/yolo11-cbam-coord.yaml'
    
    print(f"📁 Loading model from: {model_config}")
    
    try:
        # Create model with our custom configuration
        model = YOLO(model_config)
        print("✅ Model loaded successfully!")
        
        # Print model info
        print("\n📊 Model Information:")
        model.info()
        
        # Option 1: Quick test with random data
        print("\n🧪 Testing with random input...")
        test_inference(model)
        
        # Option 2: Train on COCO8 (small dataset for quick testing)
        print("\n🎯 Training options:")
        print("1. Quick test training (COCO8 - 8 images)")
        print("2. Full COCO training")
        print("3. Custom dataset training")
        print("4. Skip training")
        
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == "1":
            train_coco8(model)
        elif choice == "2":
            train_full_coco(model)
        elif choice == "3":
            train_custom_dataset(model)
        else:
            print("⏭️ Skipping training")
        
        print("\n✨ Demo completed successfully!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

def test_inference(model):
    """Test model inference with random data."""
    print("Creating random test image (640x640)...")
    
    # Create a random image tensor
    test_image = torch.randn(1, 3, 640, 640)
    
    # Run inference
    model.eval()
    with torch.no_grad():
        results = model.predict(test_image, verbose=False)
    
    print(f"✅ Inference successful! Output type: {type(results)}")
    if hasattr(results[0], 'boxes') and results[0].boxes is not None:
        print(f"📦 Detected {len(results[0].boxes)} objects")
    else:
        print("📦 No objects detected (expected with random input)")

def train_coco8(model):
    """Train on COCO8 dataset (quick test)."""
    print("\n🚀 Starting COCO8 training (quick test)...")
    
    try:
        # Train for just a few epochs for testing
        results = model.train(
            data='coco8.yaml',  # Small 8-image dataset
            epochs=3,           # Just 3 epochs for quick test
            imgsz=640,
            batch=2,
            device='cpu',       # Use CPU for compatibility
            verbose=True
        )
        print("✅ Training completed!")
        return results
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        print("💡 Try installing required dependencies or use a different dataset")

def train_full_coco(model):
    """Train on full COCO dataset."""
    print("\n🚀 Starting full COCO training...")
    print("⚠️  This will take a long time and requires COCO dataset!")
    
    confirm = input("Continue? (y/N): ").strip().lower()
    if confirm != 'y':
        print("❌ Training cancelled")
        return
    
    try:
        results = model.train(
            data='coco.yaml',
            epochs=100,
            imgsz=640,
            batch=16,
            device='auto',  # Auto-detect GPU/CPU
            verbose=True
        )
        print("✅ Training completed!")
        return results
        
    except Exception as e:
        print(f"❌ Training failed: {e}")

def train_custom_dataset(model):
    """Train on custom dataset."""
    print("\n📁 Custom dataset training")
    print("Please provide the path to your dataset YAML file")
    print("Example format:")
    print("  path: /path/to/dataset")
    print("  train: images/train")
    print("  val: images/val")
    print("  nc: 80")
    print("  names: ['class1', 'class2', ...]")
    
    data_path = input("\nEnter dataset YAML path: ").strip()
    
    if not data_path or not os.path.exists(data_path):
        print("❌ Invalid dataset path")
        return
    
    epochs = input("Enter number of epochs (default 50): ").strip()
    epochs = int(epochs) if epochs.isdigit() else 50
    
    try:
        results = model.train(
            data=data_path,
            epochs=epochs,
            imgsz=640,
            batch=16,
            device='auto',
            verbose=True
        )
        print("✅ Training completed!")
        return results
        
    except Exception as e:
        print(f"❌ Training failed: {e}")

def predict_on_image():
    """Predict on a single image."""
    print("\n🖼️ Image prediction")
    image_path = input("Enter image path: ").strip()
    
    if not os.path.exists(image_path):
        print("❌ Image not found")
        return
    
    model_config = '/Users/hemasurya/Desktop/cadsssss/se_layer/ultralytics/ultralytics/cfg/models/11/yolo11-cbam-coord.yaml'
    model = YOLO(model_config)
    
    results = model.predict(image_path, save=True, verbose=True)
    print("✅ Prediction completed! Results saved to runs/predict/")

if __name__ == "__main__":
    main()
