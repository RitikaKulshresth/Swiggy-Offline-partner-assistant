import onnxruntime as ort
import numpy as np
import json
import os
import time
import torch
from src.tokenizer import HinglishTokenizer
from src.model import HinglishParser

import os
import sys

# Ensure we can import from src regardless of CWD
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

class UniversalInference:
    def __init__(self):
        self.device = torch.device('cpu')
        self.models = {}
        self.tokenizers = {}
        self.configs = {}
        self.reply_map = {}
        
        # Load Reply Map for Task B
        reply_map_path = os.path.join(BASE_DIR, "data", "reply_mapping.json")
        if os.path.exists(reply_map_path):
            with open(reply_map_path, "r") as f:
                self.reply_map = json.load(f)

    def load_model(self, task_name, model_path, vocab_path, intent_map_path, slot_map_path=None):
        if not os.path.exists(model_path):
            print(f"Warning: Model for {task_name} not found at {model_path}")
            return False
            
        # Load Tokenizer
        tokenizer = HinglishTokenizer()
        tokenizer.load(vocab_path)
        self.tokenizers[task_name] = tokenizer
        
        # Load Maps
        with open(intent_map_path, 'r') as f:
            intent_map = json.load(f)
            rev_intent_map = {v: k for k, v in intent_map.items()}
            
        rev_slot_map = {}
        if slot_map_path and os.path.exists(slot_map_path):
            with open(slot_map_path, 'r') as f:
                slot_map = json.load(f)
                rev_slot_map = {v: k for k, v in slot_map.items()}
        
        # Load PyTorch Model (since we might not have exported all to ONNX yet)
        # Check if ONNX exists, else use PyTorch
        # For consistency in this demo, let's use PyTorch directly as training just finished
        # and ONNX export for B/C wasn't explicitly done yet.
        
        model = HinglishParser(
            vocab_size=tokenizer.vocab_size(),
            num_intents=len(intent_map),
            num_slots=len(rev_slot_map) if rev_slot_map else 1,
            embed_dim=64,
            hidden_dim=64
        ).to(self.device)
        
        try:
            model.load_state_dict(torch.load(model_path, map_location=self.device))
        except:
             print(f"Error loading {task_name} weights.")
             return False
             
        model.eval()
        self.models[task_name] = model
        self.configs[task_name] = {
            "rev_intent_map": rev_intent_map,
            "rev_slot_map": rev_slot_map
        }
        return True

    def predict(self, task_name, text):
        if task_name not in self.models:
            return {"error": "Model not loaded"}
            
        model = self.models[task_name]
        tokenizer = self.tokenizers[task_name]
        config = self.configs[task_name]
        
        start_time = time.time()
        
        # Preprocess
        input_ids = tokenizer.encode(text, max_len=20)
        input_tensor = torch.tensor([input_ids], dtype=torch.long).to(self.device)
        
        # Inference
        with torch.no_grad():
            intent_logits, slot_logits = model(input_tensor)
            
        # Postprocess Intent
        intent_idx = torch.argmax(intent_logits, dim=1).item()
        intent = config["rev_intent_map"].get(intent_idx, "unknown")
        
        result = {
            "intent": intent,
            "latency_ms": (time.time() - start_time) * 1000
        }
        
        # Task Specific Logic
        if task_name == "B": # Smart Reply
            result["replies"] = self.reply_map.get(intent, [])
            result["slots"] = {}
        else: # Task A and C (Slot Filling)
            slot_indices = torch.argmax(slot_logits, dim=2)[0].tolist()
            slots = {}
            tokens = tokenizer._tokenize(text)
            valid_len = min(len(tokens), 20)
            
            current_slot_type = None
            current_slot_val = []
            
            for i in range(valid_len):
                tag_idx = slot_indices[i]
                tag = config["rev_slot_map"].get(tag_idx, "O")
                token = tokens[i]
                
                if tag.startswith("B-"):
                    if current_slot_type:
                        slots[current_slot_type] = " ".join(current_slot_val)
                    current_slot_type = tag[2:]
                    current_slot_val = [token]
                elif tag.startswith("I-"):
                    if current_slot_type and tag[2:] == current_slot_type:
                        current_slot_val.append(token)
                    else:
                        if current_slot_type:
                             slots[current_slot_type] = " ".join(current_slot_val)
                             current_slot_type = tag[2:]
                             current_slot_val = [token]
                        else:
                            current_slot_type = tag[2:]
                            current_slot_val = [token]
                else:
                    if current_slot_type:
                        slots[current_slot_type] = " ".join(current_slot_val)
                        current_slot_type = None
                        current_slot_val = []
            
            if current_slot_type:
                slots[current_slot_type] = " ".join(current_slot_val)
            
            result["slots"] = slots
            
        return result

if __name__ == "__main__":
    engine = UniversalInference()
    
    # Load Models
    print("Loading Models...")
    loaded_a = engine.load_model("A", os.path.join(BASE_DIR, "models/best_model.pth"), os.path.join(BASE_DIR, "models/vocab.json"), os.path.join(BASE_DIR, "models/intent_map.json"), os.path.join(BASE_DIR, "models/slot_map.json"))
    loaded_b = engine.load_model("B", os.path.join(BASE_DIR, "models/reply_model.pth"), os.path.join(BASE_DIR, "models/reply_vocab.json"), os.path.join(BASE_DIR, "models/reply_intent_map.json"))
    loaded_c = engine.load_model("C", os.path.join(BASE_DIR, "models/address_model.pth"), os.path.join(BASE_DIR, "models/address_vocab.json"), os.path.join(BASE_DIR, "models/address_intent_map.json"), os.path.join(BASE_DIR, "models/address_slot_map.json"))
    
    print("\n" + "="*50)
    print("Offline Partner Assistant - Unified Demo")
    print("="*50)
    print("Modes:")
    print("  A: Hinglish Command Parser")
    print("  B: Smart Reply Generator")
    print("  C: Indian Address Parser")
    print("\nType 'A', 'B', or 'C' to switch modes. Type 'q' to quit.")
    
    current_mode = "A" if loaded_a else "B" if loaded_b else "C"
    
    while True:
        try:
            prompt_text = f"[{current_mode}] User: "
            text = input(prompt_text).strip()
            
            if text.lower() in ['q', 'exit', 'quit']:
                break
                
            if text.upper() in ['A', 'B', 'C']:
                target = text.upper()
                if (target == 'A' and loaded_a) or (target == 'B' and loaded_b) or (target == 'C' and loaded_c):
                    current_mode = target
                    print(f"Switched to Mode {current_mode}")
                    continue
                else:
                    print(f"Model {target} not available.")
                    continue
            
            if not text:
                continue
                
            result = engine.predict(current_mode, text)
            
            print(f"Assistant:")
            print(f"  Intent : {result['intent']}")
            if "replies" in result:
                print(f"  Replies: {result['replies']}")
            if "slots" in result and result['slots']:
                print(f"  Slots  : {result['slots']}")
            print(f"  Latency: {result['latency_ms']:.2f} ms")
            print("-" * 30)
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")
