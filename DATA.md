# Data Strategy & Documentation

## Overview
To train the Offline Partner Assistant (Task A: Hinglish Command Parser), we required a dataset of realistic Hinglish commands covering 8 specific intents. Given the constraint of "no external datasets" and the requirement to "create your own training dataset", we utilized a synthetic data generation strategy.

## Data Generation Strategy
We implemented a Python script (`data/generate_data.py`) to generate synthetic data based on templates and slot filling.

### Sources
- **Templates**: We manually curated ~10 templates per intent, incorporating variations in phrasing, formality (e.g., "Bhai", "Sir", "Madam"), and sentence structure.
- **Slots**: We defined lists of realistic entity values:
    - **Locations**: Popular areas in Indian cities (e.g., HSR, Koramangala).
    - **Landmarks**: Common Indian landmarks (e.g., Shiv Mandir, More Megastore).
    - **Names**: Common Indian names.
    - **Hinglish Vocabulary**: Words like "batao", "karo", "kidhar", "rasta", "khana".

### Generation Process
1.  **Template Selection**: Randomly select a template for a given intent.
2.  **Slot Filling**: Randomly sample values for slots (`{location}`, `{name}`, etc.) from the predefined lists.
3.  **Noise Injection**: Applied basic randomization (e.g., lowercasing) to simulate typing variations.
4.  **Labeling**: Automatically generated Intent labels and BIO tags for slots during the generation process.

### Dataset Statistics
- **Total Samples**: 1500
- **Train Split**: 1200 (80%)
- **Validation Split**: 300 (20%)
- **Intents**: 8 (Balanced distribution)
- **Slots**: location, landmark, name, time, reason, number, item

## Quality Validation
- **coverage**: The templates cover significantly different ways of expressing the same intent (e.g., "Call customer" vs "Bhai number milao").
- **Realism**: Slots are filled with contextually appropriate Indian entities.
- **Label Accuracy**: Since data is generated programmatically, labels are 100% accurate by definition, avoiding human annotation errors.

## Limitations
- **Diversity**: The data is limited to the defined templates. Real-world users might use unforeseen phrasing.
- **Typos**: Currently only simple case variations are included. Real-world text has more severe typos.

## Sample Data
```json
{
  "text": "Bhai next order ka address batao",
  "intent": "get_address",
  "slots": {}
}
```
```json
{
  "text": "bhai 5 min late ho jayega",
  "intent": "report_delay",
  "slots": {"time": "5 min"}
}
```
