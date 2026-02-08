import json
import random

# Intents for Partner-Customer Interaction
# Input: Customer Message
# Output: Suggested Replies (Fixed list per intent)

INTENTS = {
    "eta_inquiry": [
        "Kitna time lagega?",
        "Kab tak aaoge?",
        "Where are you?",
        "Still waiting",
        "How much longer?",
        "Order late hai kya?",
        "Bhaiya kab pahunchoge?",
        "Time batao",
        "Running late?",
        "Show me location"
    ],
    "location_inquiry": [
        "Address mil gaya?",
        "Kahan pahunche?",
        "Are you near?",
        "Main gate pe aana",
        "Location samajh aaya?",
        "Rasta mil raha hai?",
        "Come to 2nd floor",
        "Near the park",
        "Wrong location",
        "Follow map"
    ],
    "call_request": [
        "Call me",
        "Call when you reach",
        "Number nahi lag raha",
        "Pick up phone",
        "Call karna pahunch ke",
        "Mujhe call karo",
        "Missed call kyu kiya?",
        "Talk to security",
        "Call on arrival",
        "Ring the bell"
    ],
    "instruction": [
        "Leave at gate",
        "Hand over to security",
        "Don't ring bell",
        "Leave at door",
        "Keep on details",
        "Security guard ko dedo",
        "Door pe rakh do",
        "Gate pe chhod do",
        "Come inside",
        "Wait at lobby"
    ],
    "other": [
        "khana thanda hai",
        "cancel order",
        "order cancel krdo",
        "wrong item",
        "missing item",
        "food spilled",
        "taste khrab hai",
        "ja be",
        "tu kaun hai",
        "kuch khaya",
        "kya hal hai",
        "hello",
        "hi",
        "ok",
        "accha",
        "hmm",
        "thik hai",
        "bye",
        "good night",
        "so jao",
        "jaldi karo mat",
        "wait mat karo",
        "paise nahi dunga",
        "refund chahiye",
        "discount milega",
        "coupon hai",
        "bill do",
        "invoice send karo",
        # Complex Cancellation / Complaints
        "bahut time lag raha hai cancel kardo",
        "too late cancel order",
        "cancel it taking too long",
        "delay ho raha hai cancel",
        "order late hai cancel karo",
        "cancel kardo bahut der ho gayi",
        "don't want anymore too late",
        "cancel order delivery late",
        "cancel my order delayed",
        "not moving cancel"
    ]
}

# Fixed Replies (not used in training, but for inference mapping)
REPLIES = {
    "eta_inquiry": ["5 mins", "10 mins", "Traffic hai", "Just reached", "On the way"],
    "location_inquiry": ["Yes, coming", "Near location", "Following map", "Ok found it"],
    "call_request": ["Ok calling", "Will call upon arrival", "Network issue"],
    "instruction": ["Ok noted", "Will do", "Sure sir/ma'am"],
    "other": ["(No smart reply available)"]
}

def generate_replies_dataset(num_samples=1000):
    dataset = []
    intent_keys = list(INTENTS.keys())
    
    for _ in range(num_samples):
        intent = random.choice(intent_keys)
        text = random.choice(INTENTS[intent])
        
        # Add noise
        if random.random() < 0.2:
            text = text.lower()
        
        dataset.append({
            "text": text,
            "intent": intent, 
            "slots": {} # No slots for Smart Reply
        })
    return dataset

if __name__ == "__main__":
    data = generate_replies_dataset(3000)
    
    random.shuffle(data)
    split_idx = int(0.8 * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]
    
    with open("data/reply_train.json", "w", encoding="utf-8") as f:
        json.dump(train_data, f, indent=2)
    with open("data/reply_val.json", "w", encoding="utf-8") as f:
        json.dump(val_data, f, indent=2)
    
    # Save reply mapping for inference
    with open("data/reply_mapping.json", "w", encoding="utf-8") as f:
        json.dump(REPLIES, f, indent=2)
        
    print(f"Generated {len(train_data)} training samples for Smart Reply.")
