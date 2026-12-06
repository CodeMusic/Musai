#!/usr/bin/env python3
"""
Test script for loop detection functionality.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.flow.loop_detector import LoopDetector, LoopDetected

def test_loop_detection():
    """Test the loop detection functionality."""
    print("🧪 Testing Loop Detection")
    print("=" * 40)
    
    detector = LoopDetector(max_retries=2, history_size=3)
    
    # Test 1: Normal step execution
    print("\n1. Testing normal step execution...")
    try:
        detector.check_step("step_1", {"action": "test", "data": "unique1"})
        detector.record_step_completion("step_1")
        print("✅ Normal step passed")
    except LoopDetected as e:
        print(f"❌ Unexpected loop detection: {e}")
    
    # Test 2: Retry count limit
    print("\n2. Testing retry count limit...")
    try:
        detector.check_step("step_2", {"action": "test", "data": "unique2"})
        detector.check_step("step_2", {"action": "test", "data": "unique3"})
        detector.check_step("step_2", {"action": "test", "data": "unique4"})
        print("❌ Should have detected retry limit")
    except LoopDetected as e:
        print(f"✅ Retry limit detected: {e}")
    
    # Test 3: Hash-based loop detection
    print("\n3. Testing hash-based loop detection...")
    detector = LoopDetector()  # Reset
    try:
        detector.check_step("step_3", {"action": "test", "data": "same"})
        detector.check_step("step_4", {"action": "test", "data": "same"})
        detector.check_step("step_5", {"action": "test", "data": "same"})
        print("❌ Should have detected hash loop")
    except LoopDetected as e:
        print(f"✅ Hash loop detected: {e}")
    
    # Test 4: Circuit breaker
    print("\n4. Testing circuit breaker...")
    detector = LoopDetector()
    detector.trip_circuit_breaker()
    try:
        detector.check_step("step_6", {"action": "test", "data": "unique5"})
        print("❌ Should have been blocked by circuit breaker")
    except LoopDetected as e:
        print(f"✅ Circuit breaker working: {e}")
    
    print("\n🎉 All tests completed!")

if __name__ == "__main__":
    test_loop_detection()
