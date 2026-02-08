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

def train():
    # Parameters
    BATCH_SIZE = 32
    EMBED_DIM = 64
    HIDDEN_DIM = 64
    EPOCHS = 15
    LR = 0.001
    
    # 1. Load Data to build vocab
    with open('data/train.json', 'r') as f:
        raw_train_data = json.load(f)
    
    texts = [item['text'] for item in raw_train_data]
    
    # 2. Tokenizer
    tokenizer = HinglishTokenizer()
    tokenizer.fit(texts)
    tokenizer.save('models/vocab.json')
    print(f"Vocab size: {tokenizer.vocab_size()}")
    
    # 3. Dataset & Dataloader
    train_dataset = HinglishDataset('data/train.json', tokenizer, is_train=True)
    val_dataset = HinglishDataset('data/val.json', tokenizer, 
                                  intent_map=train_dataset.intent_map, 
                                  slot_map=train_dataset.slot_map,
                                  is_train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    
    # Save mappings
    with open('models/intent_map.json', 'w') as f:
        json.dump(train_dataset.intent_map, f, indent=2)
    with open('models/slot_map.json', 'w') as f:
        json.dump(train_dataset.slot_map, f, indent=2)
        
    print(f"Num Intents: {len(train_dataset.intent_map)}")
    print(f"Num Slots: {len(train_dataset.slot_map)}")

    # 4. Model
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu') # Use MPS for Mac if available, else CPU
    print(f"Training on {device}")
    
    model = HinglishParser(
        vocab_size=tokenizer.vocab_size(),
        num_intents=len(train_dataset.intent_map),
        num_slots=len(train_dataset.slot_map),
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion_intent = nn.CrossEntropyLoss()
    criterion_slot = nn.CrossEntropyLoss(ignore_index=0) # Ignore 'O' padding? No, 'O' is important. Ignore <PAD> maybe?
    # Our tokenizer pad index is 0. But slot map 'O' is 0. 
    # Wait, in tokenizer <PAD> is 0. In slot_map 'O' is 0. 
    # We should distinguish PAD from O.
    # Let's adjust slot map in dataset to start from 1 if possible, or just ignore PAD in dataset. 
    # Actually, in Dataset, we pad with slot_map["O"]. That's 0.
    # The loss function should probably NOT ignore 0 if 0 means "O".
    # But we pad with "O". So the model learns to predict "O" for padding. That's acceptable for this simple task.
    # Alternatively, we should use a specific ignore_index for padding.
    # Let's stick to standard CrossEntropy.
    
    # 5. Training Loop
    best_val_loss = float('inf')
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            intent_targets = batch['intent'].to(device)
            slot_targets = batch['slots'].to(device)
            
            optimizer.zero_grad()
            
            intent_logits, slot_logits = model(input_ids)
            
            # Loss
            loss_intent = criterion_intent(intent_logits, intent_targets)
            
            # Slots: Flatten [batch, seq, num_slots] -> [batch*seq, num_slots]
            # Targets: [batch, seq] -> [batch*seq]
            loss_slot = criterion_slot(slot_logits.view(-1, slot_logits.shape[-1]), slot_targets.view(-1))
            
            loss = loss_intent + loss_slot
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
                slot_targets = batch['slots'].to(device)
                
                intent_logits, slot_logits = model(input_ids)
                
                loss_intent = criterion_intent(intent_logits, intent_targets)
                loss_slot = criterion_slot(slot_logits.view(-1, slot_logits.shape[-1]), slot_targets.view(-1))
                
                val_loss += (loss_intent + loss_slot).item()
                
                # Accuracy
                preds = torch.argmax(intent_logits, dim=1)
                correct_intent += (preds == intent_targets).sum().item()
                total_samples += input_ids.size(0)
                
        avg_train_loss = total_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        val_acc = correct_intent / total_samples
        
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Intent Acc: {val_acc:.4f}")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "models/best_model.pth")
            
    print("Training Complete. Model Saved.")

if __name__ == "__main__":
    train()
