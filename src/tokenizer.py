import json
import collections
import re

class HinglishTokenizer:
    def __init__(self, vocab=None):
        self.vocab = vocab if vocab else {"<PAD>": 0, "<UNK>": 1, "<SOS>": 2, "<EOS>": 3}
        self.rev_vocab = {v: k for k, v in self.vocab.items()}
        
    def fit(self, texts):
        counter = collections.Counter()
        for text in texts:
            tokens = self._tokenize(text)
            counter.update(tokens)
        
        # Sort by frequency
        sorted_words = sorted(counter.items(), key=lambda x: x[1], reverse=True)
        
        start_idx = len(self.vocab)
        for word, _ in sorted_words:
            if word not in self.vocab:
                self.vocab[word] = start_idx
                self.rev_vocab[start_idx] = word
                start_idx += 1
                
    def _tokenize(self, text):
        # Basic tokenization: handling basic punctuation
        text = text.lower()
        # Add spaces around punctuation
        text = re.sub(r'([.,!?])', r' \1 ', text)
        return text.split()
    
    def encode(self, text, max_len=None):
        tokens = self._tokenize(text)
        ids = [self.vocab.get(token, self.vocab["<UNK>"]) for token in tokens]
        # Add SOS and EOS? Maybe not strictly necessary for this task but good practice
        # ids = [self.vocab["<SOS>"]] + ids + [self.vocab["<EOS>"]]
        
        if max_len:
            if len(ids) > max_len:
                ids = ids[:max_len]
            else:
                ids = ids + [self.vocab["<PAD>"]] * (max_len - len(ids))
        
        return ids
    
    def decode(self, ids):
        tokens = []
        for i in ids:
            if i == self.vocab["<PAD>"]:
                continue
            tokens.append(self.rev_vocab.get(i, "<UNK>"))
        return " ".join(tokens)
    
    def save(self, path):
        with open(path, 'w') as f:
            json.dump(self.vocab, f, indent=2)
            
    def load(self, path):
        with open(path, 'r') as f:
            self.vocab = json.load(f)
        self.rev_vocab = {v: k for k, v in self.vocab.items()}

    def vocab_size(self):
        return len(self.vocab)
