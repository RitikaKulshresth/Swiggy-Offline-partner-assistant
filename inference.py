import onnxruntime as ort
import numpy as np
import json
import time
import psutil
import os
from src.tokenizer import HinglishTokenizer

class HinglishInference:
    def __init__(self, model_path="models/model.onnx", vocab_path="models/vocab.json", intent_map_path="models/intent_map.json", slot_map_path="models/slot_map.json"):
        self.session = ort.InferenceSession(model_path)
        
        self.tokenizer = HinglishTokenizer()
        self.tokenizer.load(vocab_path)
        
        with open(intent_map_path, 'r') as f:
            self.intent_map = json.load(f)
            self.rev_intent_map = {v: k for k, v in self.intent_map.items()}
            
        with open(slot_map_path, 'r') as f:
            self.slot_map = json.load(f)
            self.rev_slot_map = {v: k for k, v in self.slot_map.items()}
            
    def predict(self, text):
        start_time = time.time()
        
        # Preprocess
        input_ids = self.tokenizer.encode(text, max_len=20)
        input_ids = np.array([input_ids], dtype=np.int64)
        
        # Run inference
        ort_inputs = {self.session.get_inputs()[0].name: input_ids}
        intent_logits, slot_logits = self.session.run(None, ort_inputs)
        
        # Postprocess
        intent_idx = np.argmax(intent_logits, axis=1)[0]
        intent = self.rev_intent_map.get(intent_idx, "unknown")
        
        slot_indices = np.argmax(slot_logits, axis=2)[0]
        slots = {}
        
        tokens = self.tokenizer._tokenize(text)
        # Reconstruct slots from tags
        current_slot_type = None
        current_slot_val = []
        
        # We need to map tokens to slots carefully. 
        # The input_ids might be padded.
        # And we need to align with original tokens.
        
        # Note: tokenizer.encode adds padding. The `tokens` variable has original tokens.
        # `slot_indices` corresponds to the encoded input ids.
        
        # Let's iterate through the valid length of tokens
        valid_len = min(len(tokens), 20)
        
        for i in range(valid_len):
            tag_idx = slot_indices[i]
            tag = self.rev_slot_map.get(tag_idx, "O")
            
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
                    # Mismatched I-tag or starting with I-. Treat as B- if strictly following logic, 
                    # or start new slot?
                    # Simple approach: if mismatch, close previous and start new if reasonable, or ignore.
                    # Let's just append if we are in a slot, else ignore or start new.
                    # Standard BIO: I- without B- is invalid, usually treat as O or B-.
                    if current_slot_type:
                         # Check if tag type matches
                         if tag[2:] == current_slot_type:
                             current_slot_val.append(token)
                         else:
                             # Finish previous and start new?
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
            
        latency = (time.time() - start_time) * 1000 # ms
        
        return {
            "intent": intent,
            "slots": slots,
            "latency_ms": latency
        }

if __name__ == "__main__":
    inference = HinglishInference()
    
    test_sentences = [
        "Bhai next order ka address batao",
        "Kahan jana hai next?",
        "Customer ko call karo",
        "Order delivered mark karo",
        "Bhai 5 min late ho jayega",
        "Rasta nahi mil raha",
        "Order spill ho gaya",
        "Customer call nahi utha raha"
    ]
    
    print("-" * 50)
    total_latency = 0
    for text in test_sentences:
        result = inference.predict(text)
        print(f"Input: {text}")
        print(f"Intent: {result['intent']}")
        print(f"Slots: {result['slots']}")
        print(f"Latency: {result['latency_ms']:.2f} ms")
        print("-" * 50)
        total_latency += result['latency_ms']
        
    print(f"Average Latency: {total_latency / len(test_sentences):.2f} ms")
    
    # Memory usage
    process = psutil.Process(os.getpid())
    print(f"Memory Usage: {process.memory_info().rss / 1024 / 1024:.2f} MB")
