#!/usr/bin/env python3
"""
Simple test script for YOLO11 with CBAM + CoordAttention.
Bypasses torchvision compatibility issues by testing core functionality directly.
"""

import sys
import torch
import torch.nn as nn

# Add the ultralytics path
sys.path.insert(0, '/Users/hemasurya/Desktop/cadsssss/se_layer/ultralytics')

from ultralytics.nn.tasks import DetectionModel

def test_model_creation():
    """Test model creation and basic forward pass."""
    print("🚀 Testing YOLO11 with CBAM + CoordAttention")
    print("=" * 50)
    
    # Path to our custom model configuration
    model_config = '/Users/hemasurya/Desktop/cadsssss/se_layer/ultralytics/ultralytics/cfg/models/11/yolo11-cbam-coord.yaml'
    
    print(f"📁 Loading model configuration: {model_config}")
    
    try:
        # Create model directly using DetectionModel
        model = DetectionModel(cfg=model_config, ch=3, nc=80, verbose=True)
        print("✅ Model created successfully!")
        
        # Test forward pass
        print("\n🧪 Testing forward pass...")
        model.eval()
        
        # Create test input
        batch_size = 2
        input_tensor = torch.randn(batch_size, 3, 640, 640)
        print(f"Input shape: {input_tensor.shape}")
        
        # Forward pass
        with torch.no_grad():
            outputs = model(input_tensor)
        
        print(f"✅ Forward pass successful!")
        if isinstance(outputs, (list, tuple)):
            print(f"Number of outputs: {len(outputs)}")
            for i, output in enumerate(outputs):
                if hasattr(output, 'shape'):
                    print(f"Output {i} shape: {output.shape}")
                elif isinstance(output, (list, tuple)):
                    print(f"Output {i} is a list/tuple with {len(output)} elements")
                else:
                    print(f"Output {i} type: {type(output)}")
        else:
            print(f"Single output shape: {outputs.shape}")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"\n📊 Model Statistics:")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        
        return model
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_attention_modules():
    """Test individual attention modules."""
    print("\n🔍 Testing Attention Modules:")
    
    try:
        from ultralytics.nn.modules.attention import CBAM, CoordAttention
        
        # Test tensor
        x = torch.randn(2, 256, 32, 32)
        print(f"Test input shape: {x.shape}")
        
        # Test CBAM
        cbam = CBAM()
        cbam_out = cbam(x)
        print(f"✅ CBAM output shape: {cbam_out.shape}")
        
        # Test CoordAttention
        coord_attn = CoordAttention()
        coord_out = coord_attn(x)
        print(f"✅ CoordAttention output shape: {coord_out.shape}")
        
        print("✅ All attention modules working correctly!")
        
    except Exception as e:
        print(f"❌ Attention module test failed: {e}")

def main():
    """Main test function."""
    # Test attention modules first
    test_attention_modules()
    
    # Test full model
    model = test_model_creation()
    
    if model:
        print("\n🎉 SUCCESS! Your model is ready to use.")
        print("\n📝 Next Steps:")
        print("1. Install compatible torchvision: pip install torchvision==0.16")
        print("2. Or update both: pip install -U torch torchvision")
        print("3. Then you can use:")
        print("   from ultralytics import YOLO")
        print("   model = YOLO('yolo11-cbam-coord.yaml')")
        print("   model.train(data='coco8.yaml', epochs=10)")
    else:
        print("\n❌ Model creation failed. Check the error messages above.")

if __name__ == "__main__":
    main()
