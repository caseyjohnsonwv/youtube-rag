Usage:

0. Extract a playlist JSON response from the Chrome devtools
1. Extract video IDs from the playlist.json with `cat` & `jq`
2. Run `get-transcripts.py` to download transcripts of all videos
3. Run `build-vectorstore.py` to create a FAISS index over the transcripts
4. Run `chat.py` to ask a question about the data
