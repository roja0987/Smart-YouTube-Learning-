from googleapiclient.discovery import build
from config import YOUTUBE_API_KEY

youtube = build(
    "youtube",
    "v3",
    developerKey=YOUTUBE_API_KEY
)

request = youtube.search().list(
    q="python in telugu",
    part="snippet",
    type="video",
    maxResults=5
)

response = request.execute()

for item in response["items"]:
    print(item["snippet"]["title"])
