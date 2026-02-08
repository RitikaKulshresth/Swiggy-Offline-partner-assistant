# Offline Partner Assistant (Hinglish AI)

An efficient, offline-first AI assistant for gig partners, capable of parsing Hinglish commands, suggesting smart replies, and extracting Indian addresses—all under <100ms latency and <50MB size.

## Features

### 1. Hinglish Command Parser (Task A)
- **Input**: "Bhai next order ka address batao"
- **Output**: `Intent: get_address`
- **Tech**: Bi-LSTM on character/word embeddings.

### 2. Smart Reply Generator (Task B)
- **Input**: "Kitna time lagega?"
- **Output**: `['5 mins', '10 mins', 'Traffic hai']`
- **Tech**: Intent Classification + Fixed Reply Mapping.

### 3. Indian Address Parser (Task C)
- **Input**: "opp more megastore, 2nd flr, HSR"
- **Output**: `{'landmark': 'More Megastore', 'floor': '2nd flr', 'area': 'HSR'}`
- **Tech**: NER (Named Entity Recognition) using Bi-LSTM + CRF.

## Installation

```bash
# 1. Clone Repo
git clone <your-repo-url>
cd offline_partner_assistant

# 2. Create Virtual Env
python3 -m venv venv
source venv/bin/activate

# 3. Install Dependencies
pip install -r requirements.txt
```

## Running the Demo

The unified interactive demo lets you test all 3 modes:

```bash
python3 interactive_demo.py
```

- Type **'A'** for Command Parser
- Type **'B'** for Smart Reply
- Type **'C'** for Address Parser

## Training (Optional)

You can regenerate data and retrain models locally:

```bash
# Task A: Command Parser
python3 data/generate_data.py
python3 train.py

# Task B: Smart Reply
python3 data/generate_replies.py
python3 train_replies.py

# Task C: Address Parser
python3 data/generate_address.py
python3 train_address.py
```

## Model Stats
- **Architecture**: Bi-LSTM (Hidden Dim: 64, Embed Dim: 64)
- **Size**: ~300KB per model (FP32)
- **Latency**: ~0.5ms on CPU
