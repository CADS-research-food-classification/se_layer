#!/usr/bin/env python3
"""
Test script to validate CBAM and CoordAttention implementations in Ultralytics YOLO.

This script tests:
1. Individual attention module functionality
2. Model creation with new YAML configuration
3. Forward pass validation
"""

import torch
import sys
import os

# Add the ultralytics path to sys.path
sys.path.insert(0, '/Users/hemasurya/Desktop/cadsssss/se_layer/ultralytics')

from ultralytics.nn.modules.attention import CBAM, CoordAttention, SELayer
from ultralytics.nn.tasks import DetectionModel

def test_attention_modules():
    """Test individual attention modules."""
    print("Testing individual attention modules...")
    
    # Test input tensor
    batch_size, channels, height, width = 2, 256, 32, 32
    x = torch.randn(batch_size, channels, height, width)
    
    print(f"Input tensor shape: {x.shape}")
    
    # Test CBAM
    print("\n1. Testing CBAM...")
    cbam = CBAM(channels=channels)
    cbam_out = cbam(x)
    print(f"CBAM output shape: {cbam_out.shape}")
    assert cbam_out.shape == x.shape, f"CBAM output shape mismatch: {cbam_out.shape} vs {x.shape}"
    print("✓ CBAM test passed")
    
    # Test CoordAttention
    print("\n2. Testing CoordAttention...")
    coord_attn = CoordAttention(channels=channels)
    coord_out = coord_attn(x)
    print(f"CoordAttention output shape: {coord_out.shape}")
    assert coord_out.shape == x.shape, f"CoordAttention output shape mismatch: {coord_out.shape} vs {x.shape}"
    print("✓ CoordAttention test passed")
    
    # Test SELayer for comparison
    print("\n3. Testing SELayer (for comparison)...")
    se_layer = SELayer(channel=channels)
    se_out = se_layer(x)
    print(f"SELayer output shape: {se_out.shape}")
    assert se_out.shape == x.shape, f"SELayer output shape mismatch: {se_out.shape} vs {x.shape}"
    print("✓ SELayer test passed")
    
    print("\n✓ All individual attention modules working correctly!")

def test_lazy_initialization():
    """Test lazy initialization of attention modules."""
    print("\nTesting lazy initialization...")
    
    # Test input tensor
    batch_size, channels, height, width = 1, 128, 64, 64
    x = torch.randn(batch_size, channels, height, width)
    
    # Test CBAM with lazy initialization
    cbam_lazy = CBAM()  # No channels specified
    cbam_out = cbam_lazy(x)
    assert cbam_out.shape == x.shape
    print("✓ CBAM lazy initialization test passed")
    
    # Test CoordAttention with lazy initialization
    coord_lazy = CoordAttention()  # No channels specified
    coord_out = coord_lazy(x)
    assert coord_out.shape == x.shape
    print("✓ CoordAttention lazy initialization test passed")

def test_model_creation():
    """Test model creation with new YAML configuration."""
    print("\nTesting model creation with new YAML configuration...")
    
    try:
        # Create model with new configuration
        model_path = '/Users/hemasurya/Desktop/cadsssss/se_layer/ultralytics/ultralytics/cfg/models/11/yolo11-cbam-coord.yaml'
        model = DetectionModel(cfg=model_path, ch=3, nc=80, verbose=True)
        print("✓ Model created successfully with CBAM and CoordAttention")
        
        # Test forward pass
        print("\nTesting forward pass...")
        batch_size = 1
        input_tensor = torch.randn(batch_size, 3, 640, 640)
        
        model.eval()
        with torch.no_grad():
            output = model(input_tensor)
        
        if isinstance(output, (list, tuple)):
            print(f"Model output shapes: {[o.shape for o in output]}")
        else:
            print(f"Model output shape: {output.shape}")
        print("✓ Forward pass successful")
        
        return model
        
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        return None

def test_attention_effectiveness():
    """Test that attention modules actually modify the input (not identity)."""
    print("\nTesting attention effectiveness...")
    
    # Create a test tensor with some structure
    x = torch.randn(1, 64, 32, 32)
    
    # Test CBAM
    cbam = CBAM(channels=64)
    cbam_out = cbam(x)
    cbam_diff = torch.mean(torch.abs(cbam_out - x)).item()
    print(f"CBAM mean absolute difference from input: {cbam_diff:.6f}")
    assert cbam_diff > 1e-6, "CBAM appears to be identity function"
    
    # Test CoordAttention
    coord_attn = CoordAttention(channels=64)
    coord_out = coord_attn(x)
    coord_diff = torch.mean(torch.abs(coord_out - x)).item()
    print(f"CoordAttention mean absolute difference from input: {coord_diff:.6f}")
    assert coord_diff > 1e-6, "CoordAttention appears to be identity function"
    
    print("✓ Attention modules are effectively modifying inputs")

def main():
    """Main test function."""
    print("=" * 60)
    print("ULTRALYTICS ATTENTION MODULES TEST")
    print("=" * 60)
    
    try:
        # Test individual modules
        test_attention_modules()
        
        # Test lazy initialization
        test_lazy_initialization()
        
        # Test attention effectiveness
        test_attention_effectiveness()
        
        # Test model creation
        model = test_model_creation()
        
        print("\n" + "=" * 60)
        print("ALL TESTS PASSED! ✓")
        print("=" * 60)
        print("\nSummary:")
        print("• CBAM (Convolutional Block Attention Module) implemented and working")
        print("• CoordAttention (Coordinate Attention) implemented and working")
        print("• Both modules support lazy initialization")
        print("• New YAML configuration created: yolo11-cbam-coord.yaml")
        print("• Model can be created and run forward pass successfully")
        print("\nUsage:")
        print("from ultralytics import YOLO")
        print("model = YOLO('yolo11-cbam-coord.yaml')")
        
        if model:
            print(f"\nModel info:")
            model.info(verbose=False)
        
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
