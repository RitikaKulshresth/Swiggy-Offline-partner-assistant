import torch
from torch.utils.data import Dataset
import json
import re

class HinglishDataset(Dataset):
    def __init__(self, data_path, tokenizer, intent_map=None, slot_map=None, max_len=20, is_train=True):
        with open(data_path, 'r') as f:
            self.data = json.load(f)
            
        self.tokenizer = tokenizer
        self.max_len = max_len
        
        # Build mappings if training
        if is_train:
            self.intent_map = self._build_intent_map()
            self.slot_map = self._build_slot_map()
        else:
            self.intent_map = intent_map
            self.slot_map = slot_map
            
        self.rev_intent_map = {v: k for k, v in self.intent_map.items()} if self.intent_map else {}
        self.rev_slot_map = {v: k for k, v in self.slot_map.items()} if self.slot_map else {}
            
    def _build_intent_map(self):
        intents = set()
        for item in self.data:
            intents.add(item['intent'])
        return {intent: i for i, intent in enumerate(sorted(intents))}
        
    def _build_slot_map(self):
        # BIO tagging slot map
        slot_names = set()
        for item in self.data:
            for slot_key in item['slots']:
                slot_names.add(slot_key)
        
        # <PAD> + O + B-<slot> + I-<slot> for each slot
        mapping = {"<PAD>": 0, "O": 1}
        idx = 2
        for name in sorted(slot_names):
            mapping[f"B-{name}"] = idx
            idx += 1
            mapping[f"I-{name}"] = idx
            idx += 1
            
        return mapping

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        text = item['text']
        intent = item['intent']
        slots = item.get('slots', {})
        
        # Helper to generate tags
        # Tokenize first
        tokens = self.tokenizer._tokenize(text)
        
        # Initialize tags as 'O'
        tags = ["O"] * len(tokens)
        
        # A simplified greedy matching for slots in tokens
        # Note: This might fail if a slot value appears twice and we pick the wrong one.
        # But for synthetic data where we know the structure, it's reasonably safe.
        # We start searching from the beginning.
        
        used_indices = set()
        
        for slot_name, slot_value in slots.items():
            slot_tokens = self.tokenizer._tokenize(slot_value)
            len_slot = len(slot_tokens)
            
            # Find slot_tokens sub-sequence in tokens
            for i in range(len(tokens) - len_slot + 1):
                if tokens[i:i+len_slot] == slot_tokens:
                    # Check overlap
                    if not any(j in used_indices for j in range(i, i+len_slot)):
                        tags[i] = f"B-{slot_name}"
                        for j in range(i+1, i+len_slot):
                            tags[j] = f"I-{slot_name}"
                        
                        for j in range(i, i+len_slot):
                            used_indices.add(j)
                        break
        
        # Convert to IDs
        input_ids = [self.tokenizer.vocab.get(t, self.tokenizer.vocab["<UNK>"]) for t in tokens]
        intent_id = self.intent_map.get(intent, -1) # valid intents are >= 0
        tag_ids = [self.slot_map.get(t, 0) for t in tags] # Default to 'O' (0) if unknown
        
        # Padding
        curr_len = len(input_ids)
        if curr_len < self.max_len:
            input_ids += [self.tokenizer.vocab["<PAD>"]] * (self.max_len - curr_len)
            tag_ids += [self.slot_map["<PAD>"]] * (self.max_len - curr_len)
            mask = [1] * curr_len + [0] * (self.max_len - curr_len)
        else:
            input_ids = input_ids[:self.max_len]
            tag_ids = tag_ids[:self.max_len]
            mask = [1] * self.max_len
            
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "intent": torch.tensor(intent_id, dtype=torch.long),
            "slots": torch.tensor(tag_ids, dtype=torch.long),
            "mask": torch.tensor(mask, dtype=torch.float),
            "text": text # useful for debug
        }
