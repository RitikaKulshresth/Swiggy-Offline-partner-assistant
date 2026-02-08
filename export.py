import torch
import torch.onnx
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType
from src.model import HinglishParser
from src.tokenizer import HinglishTokenizer
import json
import os

def export_model():
    # Load config
    with open('models/vocab.json', 'r') as f:
        vocab = json.load(f)
    with open('models/intent_map.json', 'r') as f:
        intent_map = json.load(f)
    with open('models/slot_map.json', 'r') as f:
        slot_map = json.load(f)
        
    vocab_size = len(vocab)
    num_intents = len(intent_map)
    num_slots = len(slot_map)
    
    # Load Model
    model = HinglishParser(vocab_size, num_intents, num_slots)
    model.load_state_dict(torch.load("models/best_model.pth", map_location='cpu'))
    model.eval()
    
    # Dummy input
    dummy_input = torch.randint(0, vocab_size, (1, 20)) # [batch, seq_len]
    
    # Export to ONNX
    onnx_path = "models/model.onnx"
    torch.onnx.export(model, 
                      dummy_input, 
                      onnx_path, 
                      export_params=True, 
                      opset_version=14,
                      do_constant_folding=False,
                      input_names = ['input_ids'], 
                      output_names = ['intent_logits', 'slot_logits'])
    
    print(f"Model exported to {onnx_path}")
    
    # Check sizes
    original_size = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"Model Size (FP32): {original_size:.2f} MB")
    
    # Quantization skipped due to shape inference errors with torch.onnx.export
    # The model is small enough (<1MB) that quantization is not strictly needed for size constraint.

if __name__ == "__main__":
    export_model()
