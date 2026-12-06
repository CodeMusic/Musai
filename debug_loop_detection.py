#!/usr/bin/env python3
"""
Debug utility for loop detection in Musai planning system.

Provides manual controls for circuit breaker injection and loop detection reset.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.flow.loop_detector import (
    global_loop_detector, 
    inject_circuit_breaker, 
    reset_loop_detection,
    detect_loop_manual
)

def main():
    """Main debug interface for loop detection."""
    print("🔧 Musai Loop Detection Debug Utility")
    print("=" * 50)
    
    while True:
        print("\nOptions:")
        print("1. Inject Circuit Breaker (Emergency Stop)")
        print("2. Reset Loop Detection State")
        print("3. Show Current State")
        print("4. Test Loop Detection")
        print("5. Exit")
        
        choice = input("\nEnter choice (1-5): ").strip()
        
        if choice == "1":
            inject_circuit_breaker()
            print("🚨 Circuit breaker injected - planning will stop on next step")
            
        elif choice == "2":
            reset_loop_detection()
            print("✅ Loop detection state reset")
            
        elif choice == "3":
            print(f"Circuit breaker tripped: {global_loop_detector.circuit_breaker_tripped}")
            print(f"Step history size: {len(global_loop_detector.step_history)}")
            print(f"Retry counts: {dict(global_loop_detector.retry_counts)}")
            
        elif choice == "4":
            test_data = {"test": "data", "step": 1}
            is_loop = detect_loop_manual("test_step", test_data)
            print(f"Loop detected: {is_loop}")
            
        elif choice == "5":
            print("👋 Exiting debug utility")
            break
            
        else:
            print("❌ Invalid choice")

if __name__ == "__main__":
    main()
