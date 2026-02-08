import json
import random

# Address components
LANDMARKS = ["More Megastore", "Shiv Mandir", "Apollo Pharmacy", "SBI Bank", "Metro Station", "Bus Stand", "Park", "School", "Post Office", "Petrol Bunk"]
FLOORS = ["ground floor", "1st flr", "2nd floor", "3rd flr", "top floor", "basement", "no. 402", "flat 101"]
BUILDINGS = ["Prestige Shantiniketan", "Sobha City", "Mantri Square", "DLF Cybercity", "Raheja Towers", "Brigade Metropolis", "Salarpuria Sattva"]
STREETS = ["MG Road", "Brigade Road", "100ft Road", "Church Street", "Main Road", "1st Cross", "2nd Main"]
AREAS = ["HSR Layout", "Koramangala", "Indiranagar", "Whitefield", "Marathahalli", "BTM Layout", "JP Nagar", "Jayanagar"]
CITIES = ["Bangalore", "Mumbai", "Delhi", "Hyderabad", "Chennai", "Pune"]
PINCODES = ["560102", "560001", "400001", "110001", "500001", "600001"]

TEMPLATES = [
    "opp {landmark}, {floor}, {area}",
    "nr {landmark}, {building}, {area}",
    "{floor}, {building}, {street}, {area}, {city}",
    "behind {landmark}, {floor}, {area}",
    "{building}, near {landmark}, {area}",
    "{floor}, {street}, {area} - {pincode}",
    "adj to {landmark}, {building}, {area}",
    "{street}, {area}, {city}",
    "flat {floor}, {building}, {area}",
    "near {landmark}, {area}, {city}",
    # Noisy / Informal Templates
    "{floor} {building} {street} {area}",
    "opp {landmark} {area}",
    "nr {landmark} {area} {city}",
    "{building} {area} {pincode}",
    "come to {landmark}, {area}",
    "delivery at {building}, {floor}",
    "{street} {area} near {landmark}",
    "behind {landmark} {area}",
    # Mixing case
    "{floor}, {building}, {area}".lower(),
    "NEAR {landmark}, {area}".upper()
]

def fill_slots(template):
    slots = {}
    words = template.split()
    new_words = []
    
    for word in words:
        clean_word = word.strip(",.-").strip()
        key = None
        val = None
        
        if "{landmark}" in word:
            key = "landmark"
            val = random.choice(LANDMARKS)
        elif "{floor}" in word:
            key = "floor"
            val = random.choice(FLOORS)
        elif "{building}" in word:
            key = "building"
            val = random.choice(BUILDINGS)
        elif "{street}" in word:
            key = "street"
            val = random.choice(STREETS)
        elif "{area}" in word:
            key = "area"
            val = random.choice(AREAS)
        elif "{city}" in word:
            key = "city"
            val = random.choice(CITIES)
        elif "{pincode}" in word:
            key = "pincode"
            val = random.choice(PINCODES)
            
        if key:
            slots[key] = val
            new_words.append(word.replace(f"{{{key}}}", val))
        else:
            new_words.append(word)
            
    return " ".join(new_words), slots

def generate_dataset(num_samples=1000):
    dataset = []
    for _ in range(num_samples):
        template = random.choice(TEMPLATES)
        text, slots = fill_slots(template)
        
        # Add varied casing
        if random.random() < 0.3:
            text = text.lower()
        elif random.random() < 0.3:
            text = text.upper()
            
        dataset.append({
            "text": text,
            "intent": "parse_address", 
            "slots": slots
        })
    return dataset

if __name__ == "__main__":
    data = generate_dataset(3000)
    
    random.shuffle(data)
    split_idx = int(0.8 * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]
    
    with open("data/address_train.json", "w", encoding="utf-8") as f:
        json.dump(train_data, f, indent=2)
    with open("data/address_val.json", "w", encoding="utf-8") as f:
        json.dump(val_data, f, indent=2)
        
    print(f"Generated {len(train_data)} training samples and {len(val_data)} validation samples.")
