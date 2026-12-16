import pandas as pd
import os

def prepare_epic_dataset(data_dir="data"):
    train_csv = os.path.join(data_dir, "EPIC_100_train.csv")
    val_csv = os.path.join(data_dir, "EPIC_100_validation.csv")
    
    print("📥 Loading EPIC-KITCHENS-100 annotations...")
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    
    print(f"   Original Train size: {len(train_df)} clips")
    print(f"   Original Val size:   {len(val_df)} clips")
    
    # 1. Identify the top 10 most frequent verbs IN THE TRAINING SET
    # (We use only train to prevent any data leakage from the validation set)
    top_10_verbs = train_df['verb_class'].value_counts().head(10).index.tolist()
    print(f"\n🎯 Top 10 most frequent verb classes: {top_10_verbs}")
    
    # Optional: Map these integer classes back to their string names for clarity
    # The mapping is usually in the EPIC_100_rulenames.csv, but the integers are fine for modeling.
    
    # 2. Filter both datasets to only include these 10 verbs
    filtered_train_df = train_df[train_df['verb_class'].isin(top_10_verbs)].copy()
    filtered_val_df = val_df[val_df['verb_class'].isin(top_10_verbs)].copy()
    
    # Reset indices for clean numbering
    filtered_train_df = filtered_train_df.reset_index(drop=True)
    filtered_val_df = filtered_val_df.reset_index(drop=True)
    
    # 3. Save the filtered datasets
    out_train = os.path.join(data_dir, "epic100_top10verbs_train.csv")
    out_val = os.path.join(data_dir, "epic100_top10verbs_val.csv")
    
    filtered_train_df.to_csv(out_train, index=False)
    filtered_val_df.to_csv(out_val, index=False)
    
    print(f"\n✅ Successfully saved filtered datasets:")
    print(f"   -> {out_train} ({len(filtered_train_df)} clips)")
    print(f"   -> {out_val} ({len(filtered_val_df)} clips)")
    
    # 4. Print class distribution to verify balance
    print("\n📊 Class distribution in filtered Training set:")
    print(filtered_train_df['verb_class'].value_counts().sort_index())

if __name__ == "__main__":
    prepare_epic_dataset()

