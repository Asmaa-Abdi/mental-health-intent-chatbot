import json
import pandas as pd 
import re

with open("dataset/intents.json", "r",  encoding="utf-8") as f:
    data = json.load(f)

rows = []
for item in data["intents"]:
    intent_name = item["tag"]
    for pattern in item["patterns"]:
        rows.append({
            "text" : pattern,
            "intent": intent_name
        })

df  = pd.DataFrame(rows)

print(df.head())
print(df.shape)
print("missing value: ",df.isnull().sum())



df["text"] = df["text"].astype(str).str.strip()
df["intent"] =  df["intent"].astype(str).str.strip()
df = df[df["text"] != ""].reset_index(drop=True)
print("before: ", df.shape)

print("intent unique:  " ,df["intent"].nunique())
print("intent counts: " , df["intent"].value_counts())

print("duplicat count: ", df.duplicated(subset=["text", "intent"]).sum()) 

df = df.drop_duplicates(subset=["text", "intent"]).reset_index(drop=True)
print("after cleaning: ", df.shape)

output_path = "dataset/cleanin_intent.json"
df.to_json(output_path, index=False , orient="records", indent=2, force_ascii=False)
print("cleaned dataset", output_path)