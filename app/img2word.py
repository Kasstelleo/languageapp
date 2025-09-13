import pandas as pd
import requests
import time
time.sleep(60)
# Replace this with your actual API key
PEXELS_API_KEY = "TUmUWTTiONgEd6UWye9FdCQAHImHQLL7GINM1aQmjgUKb4CP5HBFX94Z"

# Set up headers for authentication
headers = {
    "Authorization": PEXELS_API_KEY
}

# Load your CSV
df = pd.read_csv(r"C:\Users\Zekew\OneDrive\Documents\foodcore\csv2\language.csv")

# Extract search terms from first column
search_terms = df.iloc[:, 0].astype(str).tolist()

# Store results
image_links = []

# Loop through words and query Pexels
for term in search_terms:
    url = f"https://api.pexels.com/v1/search?query={term}&per_page=1"
    response = requests.get(url, headers=headers)
    
    if response.status_code == 200:
        data = response.json()
        if data["photos"]:
            photo_url = data["photos"][0]["src"]["medium"]  # or 'original', 'large', etc.
        else:
            photo_url = "No image found"
    else:
        photo_url = f"Error: {response.status_code}"

    image_links.append((term, photo_url))
    print(f"{term} → {photo_url}")
    time.sleep(7)  # polite delay to avoid rate-limiting

# Save results
output_df = pd.DataFrame(image_links, columns=["word", "image_url"])
output_df.to_csv("pexels_image_links.csv", index=False)
