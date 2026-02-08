import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.dataset import HinglishDataset
from src.tokenizer import HinglishTokenizer
from src.model import HinglishParser
import json
import os
import numpy as np

def train_replies():
    # Parameters
    BATCH_SIZE = 16
    EMBED_DIM = 64
    HIDDEN_DIM = 64
    EPOCHS = 10
    LR = 0.001
    
    # 1. Load Data
    with open('data/reply_train.json', 'r') as f:
        raw_train_data = json.load(f)
    
    texts = [item['text'] for item in raw_train_data]
    
    # 2. Tokenizer
    tokenizer = HinglishTokenizer()
    tokenizer.fit(texts)
    tokenizer.save('models/reply_vocab.json')
    
    # 3. Dataset
    # Notes: reply dataset has empty slots, so slot loss will be minimal (all O)
    train_dataset = HinglishDataset('data/reply_train.json', tokenizer, is_train=True)
    val_dataset = HinglishDataset('data/reply_val.json', tokenizer, 
                                  intent_map=train_dataset.intent_map, 
                                  slot_map=train_dataset.slot_map,
                                  is_train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    
    # Save mappings
    with open('models/reply_intent_map.json', 'w') as f:
        json.dump(train_dataset.intent_map, f, indent=2)
        
    print(f"Num Intents: {len(train_dataset.intent_map)}")

    # 4. Model
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Training on {device}")
    
    model = HinglishParser(
        vocab_size=tokenizer.vocab_size(),
        num_intents=len(train_dataset.intent_map),
        num_slots=1, # We don't care about slots for this task, but model requires >0
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion_intent = nn.CrossEntropyLoss()
    
    # 5. Training Loop
    best_val_loss = float('inf')
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            intent_targets = batch['intent'].to(device)
            
            optimizer.zero_grad()
            
            intent_logits, _ = model(input_ids)
            
            loss = criterion_intent(intent_logits, intent_targets)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        # Validation
        model.eval()
        val_loss = 0
        correct_intent = 0
        total_samples = 0
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                intent_targets = batch['intent'].to(device)
                
                intent_logits, _ = model(input_ids)
                
                loss = criterion_intent(intent_logits, intent_targets)
                val_loss += loss.item()
                
                preds = torch.argmax(intent_logits, dim=1)
                correct_intent += (preds == intent_targets).sum().item()
                total_samples += input_ids.size(0)
                
        avg_train_loss = total_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        val_acc = correct_intent / total_samples
        
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Intent Acc: {val_acc:.4f}")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "models/reply_model.pth")
            
    print("Reply Model Training Complete.")

if __name__ == "__main__":
    train_replies()
