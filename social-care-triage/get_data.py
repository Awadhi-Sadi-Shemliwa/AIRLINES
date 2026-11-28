"""Download the Twitter US Airline Sentiment data (Figure Eight / CrowdFlower 'Data for Everyone', CC BY-NC-SA 4.0).
The Kaggle copy (crowdflower/twitter-airline-sentiment) is the canonical source; this script pulls a public GitHub mirror."""
import urllib.request, pathlib
URL = "https://raw.githubusercontent.com/likarajo/usairline_sentiment/master/Tweets.csv"
out = pathlib.Path("data/Tweets.csv"); out.parent.mkdir(exist_ok=True)
urllib.request.urlretrieve(URL, out); print("saved", out)
