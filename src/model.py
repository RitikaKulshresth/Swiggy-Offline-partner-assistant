import torch
import torch.nn as nn

class HinglishParser(nn.Module):
    def __init__(self, vocab_size, num_intents, num_slots, embed_dim=64, hidden_dim=64, dropout=0.3):
        super(HinglishParser, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        
        # Intent classification head
        self.intent_head = nn.Linear(hidden_dim * 2, num_intents)
        
        # Slot filling head
        self.slot_head = nn.Linear(hidden_dim * 2, num_slots)
        
    def forward(self, input_ids, mask=None):
        # input_ids: [batch, seq_len]
        embeds = self.embedding(input_ids) # [batch, seq_len, embed_dim]
        
        # Pack padded sequence if we want to be fancy, but simple masking/padding works for small tasks
        # For simplicity and ONNX exportability, we might skip pack_padded_sequence or handle it carefully.
        # Let's stick to standard LSTM processing.
        
        lstm_out, (hn, cn) = self.lstm(embeds) # lstm_out: [batch, seq_len, hidden_dim*2]
        
        # Apply dropout
        lstm_out = self.dropout(lstm_out)
        
        # Intent: Use the final hidden state or max pooling
        # Since it's bidirectional, we concatenate the last hidden states of both directions
        # hn: [2, batch, hidden_dim] -> [batch, hidden_dim*2]
        hidden_cat = torch.cat((hn[-2], hn[-1]), dim=1)
        intent_logits = self.intent_head(hidden_cat)
        
        # Slots: Apply to all time steps
        slot_logits = self.slot_head(lstm_out) # [batch, seq_len, num_slots]
        
        return intent_logits, slot_logits
