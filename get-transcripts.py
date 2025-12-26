from pytube import YouTube
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api.formatters import TextFormatter

with open('videoIds.txt', 'r') as f:
    video_ids = [txt.strip() for txt in f.readlines()]

formatter = TextFormatter()
api = YouTubeTranscriptApi()

for i,video_id in enumerate(video_ids):
    # Get the transcript
    transcript = api.fetch(video_id)
    
    # Format it into a clean string without timestamps
    text_only_transcript = formatter.format_transcript(transcript)

    # Get video title
    yt = YouTube(f"https://www.youtube.com/watch?v={video_id}")
    title = yt.title
    
    # Save or process for your RAG pipeline
    with open(f'./transcripts/{title}.txt', 'w', encoding='utf-8') as f:
        f.write(text_only_transcript)