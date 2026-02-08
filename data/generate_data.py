import json
import random

# Constants and Slots
LOCATIONS = ["HSR", "Koramangala", "Indiranagar", "Marathahalli", "Whitefield", "JP Nagar", "BTM", "MG Road", "Bellandur", "Sarjapur", "Electronic City", "Majestic", "Shivaji Nagar", "Hebbal", "Yelahanka"]
LANDMARKS = ["More Megastore", "Shiv Mandir", "Petrol Pump", "Metro Station", "Bus Stop", "Park", "School", "Hospital", "Mall", "Bakery", "Pharmacy"]
NAMES = ["Ramesh", "Suresh", "Rahul", "Priya", "Amit", "Sneha", "Vikram", "Anjali", "Rohit", "Deepa", "Customer", "Madam", "Sir", "Bhaiya"]
TIME_DURATIONS = ["5 min", "10 mins", "15 minute", "adhe ghante", "thodi der", "2 min", "jaldi"]
REASONS = ["traffic hai", "bike kharab ho gayi", "puncture ho gaya", "barish ho rahi hai", "accident ho gaya", "rasta band hai", "police checking hai"]
NUMBERS = ["1st", "2nd", "3rd", "4th", "ground"]
ITEMS = ["pizza", "biryani", "burger", "order", "parcel", "khana", "package"]

# Intents and Templates
# Slots: {location}, {landmark}, {name}, {time}, {reason}, {number}, {item}

TEMPLATES = {
    "get_address": [
        "Bhai next order ka address batao?",
        "Kahan jana hai next?",
        "Customer ka location kya hai?",
        "Delivery address dikhao",
        "Next drop location kidhar hai?",
        "{location} me kahan deliver karna hai?",
        "Order #1234 ka address kya hai?",
        "Iska address send karo",
        "Mujhe {location} jana hai, address confirm karo",
        "Bhaiya address samajh nahi aa raha, batado"
    ],
    "call_customer": [
        "Customer ko call karo",
        "Bhai {name} ko phone lagao",
        "Mujhe customer se baat karni hai",
        "Call customer",
        "Madam ko call connect karo",
        "Number milao customer ka",
        "Customer utha nahi raha, wapas call karo",
        "Link nahi chal raha, call karna padega",
        "Call the customer regarding location",
        "{name} ji ko phone karo"
    ],
    "mark_delivered": [
        "Order delivered mark karo",
        "Khana de diya",
        "Delivered",
        "Mark as delivered",
        "Drop complete ho gaya",
        "Bhai order complete kar diya",
        "Delivery done",
        "Customer ko de diya parcel",
        "Mark order delivered",
        "Trip end karo, delivered"
    ],
    "mark_picked_up": [
        "Order pick kar liya",
        "Khana le liya restaurant se",
        "Mark picked up",
        "Picked up",
        "Restaurant se nikal gaya hoon",
        "Pickup complete",
        "Order received",
        "Parcel le liya hai",
        "Bhaiya khana mil gaya",
        "Mark order as picked up"
    ],
    "report_delay": [
        "Bhai {time} late ho jayega",
        "Yahan bohot {reason}",
        "Traffic hai, time lagega",
        "Delay report karo",
        "Main late hoon kyunki {reason}",
        "Customer ko bolo 5 min late hoga",
        "Order late hai",
        "Restaurant me bheed hai, late hoga",
        "Late hone wala hai sorry",
        "Report delay: {reason}"
    ],
    "navigation_help": [
        "Rasta nahi mil raha",
        "Map galat dikha raha hai",
        "Navigation help chahiye",
        "Location galat hai shayad",
        "Bhai rasta kidhar se hai?",
        "Galat location pe aa gaya",
        "Map work nahi kar raha",
        "Route clear nahi hai",
        "Kaise jana hai {location}?",
        "Help with navigation"
    ],
    "order_issue": [
        "Order spill ho gaya",
        "Packing kharab hai",
        "Item missing hai order me",
        "Customer ne cancel kar diya",
        "Restaurant band hai",
        "Wrong order mil gaya",
        "Khana thanda hai",
        "Payment issue aa raha hai",
        "Order damage ho gaya raste me",
        "Issue with the order"
    ],
    "customer_unavailable": [
        "Customer call nahi utha raha",
        "Darwaza band hai, koi nahi hai",
        "Customer location pe nahi hai",
        "Bell baja raha hoon par koi nahi hai",
        "Ghar pe koi nahi hai",
        "Customer unreachable",
        "Phone switch off aa raha hai",
        "Customer mil nahi raha",
        "Nobody at the address",
        "Wait kar raha hoon, customer nahi aaya"
    ]
}

def fill_slots(text):
    slots = {}
    words = text.split()
    new_words = []
    
    for word in words:
        clean_word = word.strip("?,.!").strip()
        if clean_word == "{location}":
            val = random.choice(LOCATIONS)
            slots["location"] = val
            new_words.append(word.replace("{location}", val))
        elif clean_word == "{landmark}":
            val = random.choice(LANDMARKS)
            slots["landmark"] = val
            new_words.append(word.replace("{landmark}", val))
        elif clean_word == "{name}":
            val = random.choice(NAMES)
            slots["name"] = val
            new_words.append(word.replace("{name}", val))
        elif clean_word == "{time}":
            val = random.choice(TIME_DURATIONS)
            slots["time"] = val
            new_words.append(word.replace("{time}", val))
        elif clean_word == "{reason}":
            val = random.choice(REASONS)
            slots["reason"] = val
            new_words.append(word.replace("{reason}", val))
        elif clean_word == "{number}":
            val = random.choice(NUMBERS)
            slots["number"] = val
            new_words.append(word.replace("{number}", val))
        elif clean_word == "{item}":
            val = random.choice(ITEMS)
            slots["item"] = val
            new_words.append(word.replace("{item}", val))
        else:
            new_words.append(word)
            
    return " ".join(new_words), slots

def generate_dataset(num_samples=1000):
    dataset = []
    intents = list(TEMPLATES.keys())
    
    for _ in range(num_samples):
        intent = random.choice(intents)
        template = random.choice(TEMPLATES[intent])
        text, slots = fill_slots(template)
        
        # Add some noise/typos occasionally
        if random.random() < 0.1:
            text = text.lower() # casual casing
            
        dataset.append({
            "text": text,
            "intent": intent,
            "slots": slots
        })
        
    return dataset

if __name__ == "__main__":
    data = generate_dataset(1500)
    
    # Split into train/val
    random.shuffle(data)
    split_idx = int(0.8 * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]
    
    with open("data/raw_data.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        
    with open("data/train.json", "w", encoding="utf-8") as f:
        json.dump(train_data, f, indent=2, ensure_ascii=False)
        
    with open("data/val.json", "w", encoding="utf-8") as f:
        json.dump(val_data, f, indent=2, ensure_ascii=False)
        
    print(f"Generated {len(data)} samples. Train: {len(train_data)}, Val: {len(val_data)}")
