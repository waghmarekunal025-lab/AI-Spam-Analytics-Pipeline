import os

# Text wrapped in quotes explicitly tells pandas to ignore commas inside sentences
data_content = """label,text
spam,"WINNER! Your mobile profile number has won a $5000 raffle prize. Claim your ticket now."
spam,"URGENT: Your account balance is critical. Click here to verify your details immediately."
ham,"Hey Kunal, let's schedule the project review meeting with our internal guide tomorrow."
ham,"I have pushed the optimized pipeline codebase updates straight to the GitHub branch repository." """

script_dir = os.path.dirname(os.path.abspath(__file__))
target_path = os.path.join(script_dir, "dataset.csv")

with open(target_path, "w", encoding="utf-8") as f:
    f.write(data_content.strip())

print("📊 dataset.csv has been successfully generated with double quotes!")